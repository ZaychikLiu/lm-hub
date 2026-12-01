"""Portable FP32 recurrent and chunk-parallel linear-memory references.

State layout is (batch, heads, key_dim, value_dim). Delta chunks solve the
unit-lower-triangular WY system directly, without inverse cumulative decays;
this avoids overflow for KDA's strongly decaying channels.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..config import LMConfig
from ..norms import RMSNorm
from .modifiers import CausalShortConv1d, DynamicShortConv1d, TiedKVShortConv, OutputGate, ReplaySSMCache, _safe_float
from ..pe import RotaryEmbedding, apply_qkvo_rotary, inverse_rotary


def neumann_triangular_inverse(A: Tensor) -> Tensor:
    """Inverse of I+A for strictly lower-triangular A, by finite doubling.

    The caller supplies a strictly lower-triangular square matrix. Preserve
    float64 for numerical verification; half inputs accumulate in float32.
    """
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError("A must be square")
    with torch.autocast(device_type=A.device.type, enabled=False):
        a = A if A.dtype in (torch.float32, torch.float64) else A.float()
        eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
        result, power = eye.expand_as(a), -a
        for _ in range((max(1, a.shape[-1]) - 1).bit_length()):
            result = result @ (eye + power)
            power = power @ power
        return result


LINEAR_MIXER_TYPES: tuple[str, ...] = (
    "retnet", "gla", "deltanet", "gdn", "kda", "gdn2", "stable_gdn2", "mamba2",
    "mamba3", "rwkv7", "hgrn2", "deltaproduct", "path", "mesanet",
    "log_linear", "elu_linear", "elu_norm", "elu_qknorm", "gsa",
    "ttt_linear", "ttt_mlp", "titans", "lact",
    "mom", "comba", "rodimus", "ham", "cyfa", "gsa2", "kla",
    "eda", "lightning", "deltaformer", "mlstm",
    "abc", "based", "rebased", "simple_gla", "lightnet", "hgrn", "mamba1",
    "rwkv6", "precond_gdn", "precond_kda", "momentum_deltanet", "gka",
    "raven", "gated_oja",
)

_UNSUPPORTED_INITIAL_STATE_MIXERS = frozenset({
    "mom", "rodimus", "ham", "cyfa", "gsa2", "kla", "eda", "deltaformer", "mlstm",
    "deltaproduct", "path", "gsa", "elu_linear", "elu_norm", "elu_qknorm",
    "log_linear", "mesanet", "titans", "mamba3", "rwkv6", "abc", "lightnet",
    "ttt_mlp", "lact",
})


def _apply_conv1d_step(conv_layer: nn.Conv1d, x: Tensor, prev_buf: Tensor | None, ksize: int) -> tuple[Tensor, Tensor]:
    b, t, d = x.shape
    buf_len = max(0, ksize - 1)
    if prev_buf is not None:
        if prev_buf.shape != (b, buf_len, d):
            raise ValueError(f"Expected conv buffer {(b, buf_len, d)}, got {prev_buf.shape}")
        cat = torch.cat((prev_buf.to(device=x.device, dtype=x.dtype), x), dim=1)
    else:
        cat = x
    prev_len = cat.shape[1] - t
    y = F.silu(conv_layer(cat.transpose(1, 2))[..., :cat.shape[1]].transpose(1, 2))[:, prev_len:]
    if buf_len == 0:
        new_buf = cat[:, :0].detach()
    elif cat.shape[1] >= buf_len:
        new_buf = cat[:, -buf_len:].detach()
    else:
        new_buf = F.pad(cat, (0, 0, buf_len - cat.shape[1], 0)).detach()
    return y, new_buf


def _apply_conv_module_step(conv_mod: nn.Module, x: Tensor, prev_buf: Tensor | None, ksize: int) -> tuple[Tensor, Tensor]:
    if isinstance(conv_mod, CausalShortConv1d):
        return _apply_conv1d_step(conv_mod.conv, x, prev_buf, ksize)
    b, t, d = x.shape
    buf_len = max(0, ksize - 1)
    if prev_buf is not None:
        if prev_buf.shape != (b, buf_len, d):
            raise ValueError(f"Expected conv buffer {(b, buf_len, d)}, got {prev_buf.shape}")
        cat = torch.cat((prev_buf.to(device=x.device, dtype=x.dtype), x), dim=1)
    else:
        cat = x
    y = conv_mod(cat)[:, -t:]
    if buf_len == 0:
        new_buf = cat[:, :0].detach()
    elif cat.shape[1] >= buf_len:
        new_buf = cat[:, -buf_len:].detach()
    else:
        new_buf = F.pad(cat, (0, 0, buf_len - cat.shape[1], 0)).detach()
    return y, new_buf


class LinearAttentionMixer(nn.Module):
    TYPES = set(LINEAR_MIXER_TYPES)
    _SPECIAL = TYPES - {"retnet", "gla", "simple_gla", "deltanet", "gdn", "kda", "gdn2",
                        "stable_gdn2", "mamba2", "hgrn2", "ttt_linear", "titans", "lightning"}

    def __init__(self, config: LMConfig, layer_idx: int, mixer_type: str):
        super().__init__()
        if mixer_type not in self.TYPES:
            raise ValueError(f"Unknown linear mixer: {mixer_type}")
        if config.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if not 0 < config.beta_max <= 1.95:
            raise ValueError("beta_max must lie in (0, 1.95]")
        if config.gsa_num_slots < 1 or config.deltaproduct_householder < 1:
            raise ValueError("slot count and Householder degree must be positive")
        if mixer_type == "kda" and config.chunk_size > 32:
            raise ValueError("KDA chunk_size must be <= 32")
        self.config, self.layer_idx, self.mixer_type = config, layer_idx, mixer_type
        self.n_heads, self.head_dim = config.n_heads, config.head_dim
        width = config.n_heads * config.head_dim
        self.q_proj = None if mixer_type in {"hgrn", "mamba1"} else nn.Linear(config.d_model, width, bias=False)
        self.k_proj = None if mixer_type in {"hgrn", "mamba1"} else nn.Linear(config.d_model, width, bias=False)
        self.v_proj = nn.Linear(config.d_model, width, bias=False)
        self.out_proj = nn.Linear(width, config.d_model, bias=False)
        self.out_norm = RMSNorm(config.head_dim, config.norm_eps)
        self.output_gate = OutputGate(config.d_model, self.n_heads, self.head_dim, config.output_gate)
        no_beta = {"mamba1", "mamba2", "abc", "based", "rebased", "simple_gla", "lightnet", "hgrn", "rwkv6", "gka", "raven"}
        self.beta_proj = None if mixer_type in no_beta else nn.Linear(config.d_model, config.n_heads)
        if mixer_type in {"mamba1", "mamba2"}:
            self.mamba_D = nn.Parameter(torch.ones(config.n_heads))
            self.mamba_D._lmhub_role = "gate_1d"
            self.mamba_z_proj = nn.Linear(config.d_model, width, bias=False)
        channels = config.head_dim if mixer_type in {"gla", "kda", "rwkv7", "hgrn2", "hgrn", "mamba1", "precond_kda"} else 1
        self.decay_channels = channels
        no_decay = {"abc", "based", "rebased", "rwkv6", "raven", "retnet", "lightning", "deltanet", "ttt_linear"}
        self.decay_proj = None if mixer_type in no_decay else nn.Linear(config.d_model, config.n_heads * channels)
        no_a_log = no_decay | {"simple_gla", "lightnet", "hgrn", "mamba1", "precond_gdn", "precond_kda", "momentum_deltanet", "gka", "gated_oja"}
        if mixer_type not in no_a_log:
            self.A_log = nn.Parameter(torch.zeros(config.n_heads, channels, dtype=torch.float32))
            self.A_log._lmhub_role = "gate_1d"
        else:
            self.register_parameter("A_log", None)
        self.j_proj = nn.Linear(config.d_model, width, bias=False) if mixer_type in {"gdn2", "stable_gdn2"} else None
        if mixer_type == "rwkv7":
            self.rate_proj = nn.Linear(config.d_model, width)
            self.replace_proj = nn.Linear(config.d_model, width, bias=False)
        if mixer_type == "mamba3":
            self.angle_proj = nn.Linear(config.d_model, config.n_heads * (config.head_dim // 2))
        if mixer_type == "hgrn2":
            self.lower_bound = nn.Parameter(torch.zeros(config.n_heads, config.head_dim))
        if mixer_type == "deltaproduct":
            rank = config.deltaproduct_householder
            self.reflect_proj = nn.Linear(config.d_model, width * rank, bias=False)
            self.reflect_beta_proj = nn.Linear(config.d_model, config.n_heads * rank)
        if mixer_type == "path":
            self.reflect_proj = nn.Linear(config.d_model, width, bias=False)
        if mixer_type in {"gsa", "gsa2"}:
            self.slot_proj = nn.Linear(config.d_model, config.n_heads * config.gsa_num_slots)
        if mixer_type == "elu_qknorm":
            self.log_temperature = nn.Parameter(torch.zeros(config.n_heads, 1, 1))
        if mixer_type == "mesanet":
            self.ridge_log = nn.Parameter(torch.zeros(config.n_heads))
        if mixer_type == "log_linear":
            # Levels share projections, but have independent learned read weights.
            self.scale_logits = nn.Parameter(torch.zeros(config.n_heads, max(1, config.seq_len.bit_length())))
            self.scale_logits._lmhub_role = "gate_1d"
        if mixer_type in {"ttt_mlp", "lact"}:
            self.fast_w1 = nn.Parameter(torch.randn(config.n_heads, config.head_dim, 2 * config.head_dim) * config.init_std)
            self.fast_w2 = nn.Parameter(torch.randn(config.n_heads, config.head_dim, config.head_dim) * config.init_std)
        if mixer_type == "mom":
            self.num_memories = getattr(config, "mom_num_memories", 4)
            self.memory_top_k = getattr(config, "mom_top_k", 2)
            if not 1 <= self.memory_top_k <= self.num_memories:
                raise ValueError("MoM top-k must lie within the memory count")
            self.memory_router = nn.Linear(config.d_model, config.n_heads * self.num_memories)
        if mixer_type == "eda":
            self.write_proj = nn.Linear(config.d_model, width, bias=False)
        if mixer_type == "comba":
            self.feedback_proj = nn.Linear(config.d_model, config.n_heads)
            self.output_feedback = nn.Parameter(torch.full((config.n_heads, 1, 1), 0.02))
        if mixer_type == "gsa2":
            self.slot_keys = nn.Parameter(torch.randn(config.n_heads, config.gsa_num_slots, config.head_dim) * config.init_std)
        if mixer_type in {"rodimus", "mlstm"}:
            self.secondary_gate = nn.Linear(config.d_model, config.n_heads)
        if mixer_type == "cyfa":
            # Odd active dimension avoids the unpaired real Nyquist frequency.
            self.clock_slots = max(1, config.gsa_num_slots - (config.gsa_num_slots % 2 == 0))
            self.clock_readout = nn.Parameter(torch.eye(self.clock_slots).expand(config.n_heads, -1, -1).clone())
            self.clock_proj = nn.Linear(config.d_model, config.n_heads)
        if mixer_type == "kla":
            self.noise_proj = nn.Linear(config.d_model, config.n_heads * 2)
        if mixer_type == "abc":
            self.abc_slots = min(16, max(4, config.gsa_num_slots // 2))
            self.slot_proj = nn.Linear(config.d_model, config.n_heads * self.abc_slots)
        if mixer_type == "based":
            self.based_dim = min(8, config.head_dim)
            self.based_q_proj = nn.Linear(config.head_dim, self.based_dim, bias=False)
            self.based_k_proj = nn.Linear(config.head_dim, self.based_dim, bias=False)
        if mixer_type == "rebased":
            self.rebased_gamma = nn.Parameter(torch.ones(config.n_heads, 1, config.head_dim))
            self.rebased_beta = nn.Parameter(torch.zeros(config.n_heads, 1, config.head_dim))
            self.rebased_gamma._lmhub_role = "gate_1d"
            self.rebased_beta._lmhub_role = "gate_1d"
        if mixer_type in {"lightnet", "hgrn", "raven"}:
            self.gate_proj = nn.Linear(config.d_model, width, bias=False)
            self.gate_proj.weight._lmhub_role = "router"
        if mixer_type == "mamba1":
            self.mamba1_d_state = min(16, config.head_dim)
            a_init = torch.arange(1, self.mamba1_d_state + 1, dtype=torch.float32).log()
            self.mamba1_A_log = nn.Parameter(a_init.view(1, -1).expand(config.n_heads, -1).clone())
            self.mamba1_A_log._lmhub_role = "gate_1d"
            self.mamba1_B_proj = nn.Linear(config.d_model, config.n_heads * self.mamba1_d_state, bias=False)
            self.mamba1_C_proj = nn.Linear(config.d_model, config.n_heads * self.mamba1_d_state, bias=False)
            has_v_conv = config.use_short_conv and config.conv_on_v
            self.mamba1_conv = None if has_v_conv else CausalShortConv1d(width, config.conv_kernel_size)
        if mixer_type == "rwkv6":
            self.rwkv6_mu = nn.Parameter(torch.full((5, config.d_model), 0.5))
            self.rwkv6_mu._lmhub_role = "gate_1d"
            self.rwkv6_w_base = nn.Parameter(torch.full((config.n_heads, config.head_dim), -0.5, dtype=torch.float32))
            self.rwkv6_w_base._lmhub_role = "gate_1d"
            lora_dim = max(8, min(32, config.d_model // 2))
            self.rwkv6_w1 = nn.Linear(config.d_model, lora_dim, bias=False)
            self.rwkv6_w2 = nn.Linear(lora_dim, width)
            self.rwkv6_u = nn.Parameter(torch.zeros(config.n_heads, config.head_dim, dtype=torch.float32))
            self.rwkv6_u._lmhub_role = "gate_1d"
            self.rwkv6_g_proj = nn.Linear(config.d_model, width, bias=False)
            self.rwkv6_g_proj.weight._lmhub_role = "router"
        if mixer_type in {"precond_gdn", "precond_kda"}:
            self.atk_decay_proj = nn.Linear(config.d_model, config.n_heads)
            self.atk_beta_proj = nn.Linear(config.d_model, config.n_heads)
            self.log_atk_scale = nn.Parameter(torch.zeros(config.n_heads, 1, dtype=torch.float32))
            self.log_atk_scale._lmhub_role = "gate_1d"
        if mixer_type == "momentum_deltanet":
            self.momentum_p_proj = nn.Linear(config.d_model, width, bias=False)
            self.momentum_mu_proj = nn.Linear(config.d_model, config.n_heads)
            self.momentum_eta_proj = nn.Linear(config.d_model, config.n_heads)
            for proj in (self.momentum_mu_proj, self.momentum_eta_proj):
                proj.weight._lmhub_role = "router"
                proj.bias._lmhub_role = "router"
        if mixer_type == "gka":
            self.gka_gk_proj = nn.Linear(config.d_model, config.n_heads)
            self.gka_gk_proj.weight._lmhub_role = "router"
            self.gka_gk_proj.bias._lmhub_role = "router"
            ridge_init = math.log(max(config.gka_ridge_ratio, 1e-4))
            self.gka_ridge_logit = nn.Parameter(torch.full((config.n_heads,), ridge_init, dtype=torch.float32))
            self.gka_ridge_logit._lmhub_role = "gate_1d"
        if mixer_type == "raven":
            self.raven_slots = min(16, config.head_dim)
            self.raven_top_k = min(2, self.raven_slots)
            self.slot_proj = nn.Linear(config.d_model, config.n_heads * self.raven_slots)
            self.raven_router = nn.Linear(config.d_model, config.n_heads * self.raven_slots)
        conv_cls = DynamicShortConv1d if getattr(config, "use_dynamic_short_conv", False) else CausalShortConv1d
        tied = config.use_short_conv and getattr(config, "conv_tie_kv", False) and self.k_proj is not None and self.v_proj is not None
        self.tied_kv_conv = TiedKVShortConv(width, config.conv_kernel_size) if tied else None
        self.qkvo_rope = RotaryEmbedding(config.head_dim, base=config.rope_base) if getattr(config, "use_qkvo_rope", False) else None
        has_proj = {"q": self.q_proj is not None, "k": self.k_proj is not None, "v": self.v_proj is not None}
        self.convs = nn.ModuleDict({
            name: conv_cls(width, config.conv_kernel_size)
            for name, enabled in (("q", config.conv_on_q), ("k", config.conv_on_k), ("v", config.conv_on_v))
            if config.use_short_conv and enabled and has_proj[name] and not (tied and name in {"k", "v"})
        })
        self.replay_cache = (
            ReplaySSMCache(checkpoint_interval=max(1, config.chunk_size))
            if getattr(config, "replay_ssm", False)
            else None
        )
        self.last_telemetry: dict[str, float] = {}

    def set_step(self, step: int) -> None:
        if self.qkvo_rope is not None and callable(getattr(self.qkvo_rope, "set_step", None)):
            self.qkvo_rope.set_step(step)

    def _apply(self, fn, recurse=True):
        # Module.bfloat16()/half() must not quantize the decay parameter island.
        decay_data = self.A_log.data if self.A_log is not None else None
        decay_grad = self.A_log.grad if self.A_log is not None else None
        m1_param = getattr(self, "mamba1_A_log", None)
        m1_data = m1_param.data if m1_param is not None else None
        m1_grad = m1_param.grad if m1_param is not None else None
        super()._apply(fn, recurse=recurse)
        if self.A_log is not None and decay_data is not None:
            self.A_log.data = decay_data.to(device=self.A_log.device, dtype=torch.float32)
            if decay_grad is not None:
                self.A_log.grad.data = decay_grad.to(device=self.A_log.device, dtype=torch.float32)
        if m1_param is not None and m1_data is not None:
            m1_param.data = m1_data.to(device=m1_param.device, dtype=torch.float32)
            if m1_grad is not None:
                m1_param.grad.data = m1_grad.to(device=m1_param.device, dtype=torch.float32)
        return self

    @staticmethod
    def _param_dtype(layer):
        param = next(layer.parameters(), None)
        return param.dtype if param is not None else torch.float32

    @classmethod
    def _project(cls, layer, x):
        return layer(x.to(cls._param_dtype(layer)))

    def _rms(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.config.norm_eps)

    @staticmethod
    def _rotate_state(state, angle):
        """Real representation of complex rotations on pairs of key channels."""
        pairs = angle.shape[-1]
        paired = state[..., :2 * pairs, :].reshape(*state.shape[:-2], pairs, 2, state.shape[-1])
        a, b = paired.unbind(-2)
        c, s = angle.cos().unsqueeze(-1), angle.sin().unsqueeze(-1)
        rotated = torch.stack((c * a - s * b, s * a + c * b), -2).flatten(-3, -2)
        return torch.cat((rotated, state[..., 2 * pairs:, :]), -2)

    def _affine_scan(self, q, keys, rates, values, mode, *, append=None):
        """Apply rank-one affine transitions in O(T * rank * D * V).

        Both execution modes carry the same exact state across chunk boundaries.
        Keys have shape B,H,T,rank,D; values have shape B,H,T,V.
        """
        b, h, t, d = q.shape
        state = q.new_zeros(b, h, d, values.shape[-1])
        outputs = []
        chunk = self.config.chunk_size if mode == 'chunkwise' else 1
        for start in range(0, t, chunk):
            for i in range(start, min(t, start + chunk)):
                for r in range(keys.shape[-2]):
                    u = keys[:, :, i, r]
                    read = (u.unsqueeze(-2) @ state).squeeze(-2)
                    error = values[:, :, i] - read if append is None else -read
                    state = state + rates[:, :, i, r, None, None] * u.unsqueeze(-1) * error.unsqueeze(-2)
                if append is not None:
                    state = state + append[:, :, i]
                outputs.append((q[:, :, i, None, :] @ state).squeeze(-2))
        return (torch.stack(outputs, 2) if outputs else values.new_empty(b, h, 0, values.shape[-1])), state

    @staticmethod
    def _orthogonalize(update):
        """Five Newton-Schulz polar iterations, in FP32 including normalization."""
        z = update / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        # Use the smaller Gram matrix for the rectangular first layer.
        transposed = z.shape[-2] > z.shape[-1]
        if transposed:
            z = z.transpose(-1, -2)
        for _ in range(5):
            z = 1.5 * z - 0.5 * (z @ z.transpose(-1, -2)) @ z
        return z.transpose(-1, -2) if transposed else z

    @staticmethod
    def _mlp_read(key, w1, w2):
        pre = (key.unsqueeze(-2) @ w1).squeeze(-2)
        gate, up = pre.chunk(2, -1)
        hidden = F.silu(gate) * up
        return (hidden.unsqueeze(-2) @ w2).squeeze(-2), (gate, up, hidden)

    def _mlp_gradient(self, key, value, w1, w2, negative_dot=False):
        prediction, (gate, up, hidden) = self._mlp_read(key, w1, w2)
        error = -value if negative_dot else prediction - value
        grad2 = hidden.unsqueeze(-1) * error.unsqueeze(-2)
        dh = (error.unsqueeze(-2) @ w2.transpose(-1, -2)).squeeze(-2)
        sig = gate.sigmoid()
        dgate = dh * up * sig * (1.0 + gate * (1.0 - sig))
        dup = dh * F.silu(gate)
        grad1 = key.unsqueeze(-1) * torch.cat((dgate, dup), -1).unsqueeze(-2)
        return grad1, grad2

    @staticmethod
    def _pack_state(state):
        if isinstance(state, Tensor):
            return state.float()
        if all(s.shape == state[0].shape for s in state):
            return torch.stack([s.float() for s in state], dim=2)
        b, h = state[0].shape[:2]
        return torch.cat([s.float().reshape(b, h, -1) for s in state], dim=-1)

    @staticmethod
    def _unpack_state(initial_state, shapes, device):
        if initial_state is None:
            return tuple(torch.zeros(shape, device=device, dtype=torch.float32) for shape in shapes)
        if isinstance(initial_state, (tuple, list)):
            if len(initial_state) != len(shapes):
                raise ValueError(f"Expected {len(shapes)} state tensors, got {len(initial_state)}")
            return tuple(s.to(device=device, dtype=torch.float32).reshape(shape)
                         for s, shape in zip(initial_state, shapes))
        packed = initial_state.to(device=device, dtype=torch.float32)
        if len(shapes) == 1:
            return (packed.reshape(shapes[0]),)
        if all(s == shapes[0] for s in shapes):
            return tuple(packed.unbind(dim=2))
        b, h = shapes[0][:2]
        flat = packed.reshape(b, h, -1)
        sizes = [math.prod(shape[2:]) for shape in shapes]
        return tuple(chunk.reshape(shape) for chunk, shape in zip(flat.split(sizes, dim=-1), shapes))

    @staticmethod
    def _state_norm(state):
        if isinstance(state, Tensor):
            return state.float().norm()
        return sum((s.float().square().sum() for s in state), state[0].new_zeros((), dtype=torch.float32)).sqrt()

    @staticmethod
    def _solve_chebyshev(gram: Tensor, lamb: Tensor, rhs: Tensor, n_iters: int) -> Tensor:
        """Solve (gram + lamb * I) x = rhs via Chebyshev semi-iterative steps in FP32."""
        fro = gram.square().sum(dim=(-2, -1)).sqrt()
        c = 0.5 * fro.unsqueeze(-1)
        d = (lamb + 0.5 * fro).unsqueeze(-1).clamp_min(1e-6)
        c_over_d_sq = (c / d).square()
        x_prev = torch.zeros_like(rhs)
        x_curr = rhs / d
        nu = torch.ones_like(d)
        for step in range(1, max(1, n_iters)):
            ax = torch.einsum("bhij,bhj->bhi", gram, x_curr) + lamb.unsqueeze(-1) * x_curr
            residual = rhs - ax
            nu = (2.0 - c_over_d_sq / nu).clamp_min(1e-6)
            gamma = 2.0 / nu
            x_next = gamma * (x_curr + residual / d) + (1.0 - gamma) * x_prev
            x_prev, x_curr = x_curr, x_next
        return x_curr

    def _slot_gsa(self, x, mode, q, k, v, initial_state=None):
        """Two-pass bounded-slot recurrence for ABC and Raven."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        kind = self.mixer_type
        m = self.abc_slots if kind == "abc" else self.raven_slots
        (h_k, h_v) = self._unpack_state(initial_state, ((b, h, d, m), (b, h, m, v_dim)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (h_k, h_v)
        s_logits = self._project(self.slot_proj, x).float().reshape(b, t, h, m).transpose(1, 2)
        if kind == "abc":
            z = s_logits.logcumsumexp(dim=2)
            z_prev = torch.cat((z[:, :, :1], z[:, :, :-1]), dim=2)
            decay = (z_prev - z).exp()
            s_write = (s_logits - z).exp()
        else:
            # Raven slot recurrence with top-k gated forgetting.
            f = -F.softplus(s_logits)
            router = self._project(self.raven_router, x).float().reshape(b, t, h, m).transpose(1, 2).sigmoid()
            topk_idx = router.topk(self.raven_top_k, dim=-1).indices
            mask = torch.zeros_like(router).scatter(-1, topk_idx, 1.0)
            s_multihot = router * mask
            f_gated = f * s_multihot
            decay = f_gated.exp()
            s_write = 1.0 - decay
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        inv_sqrt_d = d ** -0.5
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                dec_i = decay[:, :, i]
                sw_i = s_write[:, :, i]
                qi, ki, vi = q[:, :, i], k[:, :, i], v[:, :, i]
                h_k = dec_i.unsqueeze(-2) * h_k + ki.unsqueeze(-1) * sw_i.unsqueeze(-2)
                if kind == "abc":
                    o_k = torch.einsum("bhd,bhdm->bhm", qi, h_k)
                    q_v = o_k.softmax(dim=-1)
                    h_v = dec_i.unsqueeze(-1) * h_v + sw_i.unsqueeze(-1) * vi.unsqueeze(-2)
                    o_v = torch.einsum("bhm,bhmv->bhv", q_v, h_v)
                else:
                    h_v = dec_i.unsqueeze(-1) * h_v + sw_i.unsqueeze(-1) * vi.unsqueeze(-2)
                    o_k = torch.einsum("bhd,bhdm->bhm", qi, h_k) * inv_sqrt_d
                    q_v = o_k.softmax(dim=-1)
                    o_v = torch.einsum("bhm,bhmv->bhv", q_v, h_v)
                outputs.append(o_v)
        return torch.stack(outputs, dim=2), (h_k, h_v)

    def _poly_linear_attn(self, q, k, v, mode, initial_state=None):
        """Causal normalized linear attention for Based and ReBased."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        if self.mixer_type == "based":
            qf = self._rms(F.linear(q, self.based_q_proj.weight.float()))
            kf = self._rms(F.linear(k, self.based_k_proj.weight.float()))
            f_dim = self.based_dim
            s1 = f_dim ** -0.5
            s2 = (2.0 ** -0.5) / f_dim
            def phi(z):
                ones = z.new_ones(*z.shape[:-1], 1)
                quad = (z.unsqueeze(-1) * z.unsqueeze(-2)).flatten(-2)
                return torch.cat((ones, z * s1, quad * s2), dim=-1)
            phi_q, phi_k = phi(qf), phi(kf)
        else:
            gamma = self.rebased_gamma.float()[None]
            beta_p = self.rebased_beta.float()[None]
            phi_q = (gamma * self._rms(q) + beta_p).square()
            phi_k = (gamma * self._rms(k) + beta_p).square()
        p = phi_q.shape[-1]
        (state, z_vec) = self._unpack_state(initial_state, ((b, h, p, v_dim), (b, h, p)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (state, z_vec)
        outputs = []
        if mode == "chunkwise":
            chunk = self.config.chunk_size
            for start in range(0, t, chunk):
                stop = min(start + chunk, t)
                pqc = phi_q[:, :, start:stop]
                pkc = phi_k[:, :, start:stop]
                vc = v[:, :, start:stop]
                n = stop - start
                causal = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
                attn = torch.einsum("bhip,bhjp->bhij", pqc, pkc).masked_fill(~causal, 0.0)
                num = attn @ vc + torch.einsum("bhip,bhpv->bhiv", pqc, state)
                den = (attn.sum(dim=-1, keepdim=True) + torch.einsum("bhip,bhp->bhi", pqc, z_vec).unsqueeze(-1)).clamp_min(1e-6)
                outputs.append(num / den)
                state = state + torch.einsum("bhjp,bhjv->bhpv", pkc, vc)
                z_vec = z_vec + pkc.sum(dim=2)
            return torch.cat(outputs, dim=2), (state, z_vec)
        for i in range(t):
            pqi, pki, vi = phi_q[:, :, i], phi_k[:, :, i], v[:, :, i]
            state = state + pki.unsqueeze(-1) * vi.unsqueeze(-2)
            z_vec = z_vec + pki
            num = torch.einsum("bhp,bhpv->bhv", pqi, state)
            den = (pqi * z_vec).sum(dim=-1, keepdim=True).clamp_min(1e-6)
            outputs.append(num / den)
        return torch.stack(outputs, dim=2), (state, z_vec)

    def _lightnet(self, x, mode, q, k, v, initial_state=None):
        """Multiplicative logcumsumexp decay recurrence."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (state,) = self._unpack_state(initial_state, ((b, h, d, v_dim),), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), state
        s = self._project(self.decay_proj, x).float().reshape(b, t, h, 1).transpose(1, 2)
        z = s.logcumsumexp(dim=2)
        z_prev = torch.cat((z[:, :, :1], z[:, :, :-1]), dim=2)
        decay = (z_prev - z).exp()
        u_weight = (s - z).exp()
        outer = k.unsqueeze(-1) * v.unsqueeze(-2)
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                state = decay[:, :, i].unsqueeze(-1) * state + u_weight[:, :, i].unsqueeze(-1) * outer[:, :, i]
                outputs.append(torch.einsum("bhd,bhdv->bhv", q[:, :, i], state))
        return torch.stack(outputs, dim=2), state

    def _hgrn(self, x, mode, v, log_a, initial_state=None):
        """Hierarchical gated vector RNN (v1)."""
        b, h, t, d = v.shape
        (state,) = self._unpack_state(initial_state, ((b, h, d),), v.device)
        if t == 0:
            return v.new_empty(b, h, 0, d), state
        f = log_a.exp()
        v_act = F.silu(v)
        g = self._project(self.gate_proj, x).float().reshape(b, t, h, d).transpose(1, 2).sigmoid()
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                fi = f[:, :, i]
                state = fi * state + (1.0 - fi) * v_act[:, :, i]
                outputs.append(g[:, :, i] * state)
        return torch.stack(outputs, dim=2), state

    def _mamba1(self, x, mode, v, log_a, initial_state=None, mamba1_conv_buf=None):
        """Selective diagonal SSM (Mamba-1)."""
        b, h, t, d = v.shape
        n_state = self.mamba1_d_state
        (state,) = self._unpack_state(initial_state, ((b, h, d, n_state),), v.device)
        new_conv_buf = None
        if t == 0:
            return v.new_empty(b, h, 0, d), state, new_conv_buf
        x_ssm = v
        if t > 0 and self.mamba1_conv is not None:
            flat = x_ssm.transpose(1, 2).reshape(b, t, h * d).to(self.mamba1_conv.conv.weight.dtype)
            conv_out, new_conv_buf = _apply_conv1d_step(
                self.mamba1_conv.conv, flat, mamba1_conv_buf, self.config.conv_kernel_size
            )
            x_ssm = conv_out.reshape(b, t, h, d).transpose(1, 2).float()
        dt = -log_a
        a_diag = -self.mamba1_A_log.float().exp()[None, :, None, :]
        b_proj = self._project(self.mamba1_B_proj, x).float().reshape(b, t, h, n_state).transpose(1, 2)
        c_proj = self._project(self.mamba1_C_proj, x).float().reshape(b, t, h, n_state).transpose(1, 2)
        d_skip = self.mamba_D.float()[None, :, None]
        z_gate = F.silu(self._project(self.mamba_z_proj, x).float().reshape(b, t, h, d).transpose(1, 2))
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                dt_i = dt[:, :, i].unsqueeze(-1)
                xi = x_ssm[:, :, i]
                decay = (dt_i * a_diag).exp()
                inp = (dt_i * b_proj[:, :, i].unsqueeze(-2)) * xi.unsqueeze(-1)
                state = decay * state + inp
                y = (state * c_proj[:, :, i].unsqueeze(-2)).sum(dim=-1) + d_skip * xi
                outputs.append(y * z_gate[:, :, i])
        return torch.stack(outputs, dim=2), state, new_conv_buf

    def _rwkv6(self, x, mode, v0=None, v_aug=None, initial_state=None):
        """RWKV-6 Finch: token-shifted projections, dynamic LoRA decay, and u-bonus."""
        b, t, _ = x.shape
        h, d = self.n_heads, self.head_dim
        (state,) = self._unpack_state(initial_state, ((b, h, d, d),), x.device)
        if t == 0:
            empty = x.new_empty(b, h, 0, d, dtype=torch.float32)
            return empty, state, empty, empty, empty
        xf = x.float()
        x_prev = torch.cat((xf.new_zeros(b, 1, xf.shape[-1]), xf[:, :-1]), dim=1)
        x_r, x_k, x_v, x_w, x_g = (torch.lerp(xf, x_prev, self.rwkv6_mu[idx].float()) for idx in range(5))
        def proj_head(layer, src, conv_name):
            z = self._project(layer, src)
            if t > 0 and conv_name in self.convs:
                z = self.convs[conv_name](z)
            return z.reshape(b, t, h, d).transpose(1, 2).float()
        r = proj_head(self.q_proj, x_r, "q")
        k = proj_head(self.k_proj, x_k, "k")
        v = proj_head(self.v_proj, x_v, "v")
        if t > 0 and self.tied_kv_conv is not None:
            def flat(z):
                return z.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim).to(self._param_dtype(self.k_proj))
            k_c, v_c = self.tied_kv_conv(flat(k), flat(v))
            k = k_c.reshape(b, t, h, d).transpose(1, 2).float()
            v = v_c.reshape(b, t, h, d).transpose(1, 2).float()
        r, k = F.normalize(r, dim=-1), F.normalize(k, dim=-1)
        if v0 is not None:
            vv0 = v0.reshape(b, t, h, d).transpose(1, 2).float() if v0.ndim == 3 else v0.float()
            v = (v + vv0) * 0.5
        if v_aug is not None:
            vva = v_aug.reshape(b, t, h, d).transpose(1, 2).float() if v_aug.ndim == 3 else v_aug.float()
            v = v + vva
        if self.qkvo_rope is not None:
            cos, sin = self.qkvo_rope(t, device=x.device, dtype=torch.float32)
            r, k, v = apply_qkvo_rotary(r, k, v, cos, sin)
        w_lora = self._project(self.rwkv6_w2, torch.tanh(self._project(self.rwkv6_w1, x_w).float()))
        w_lora = w_lora.float().reshape(b, t, h, d).transpose(1, 2)
        w_exp = (self.rwkv6_w_base.float()[None, :, None, :] + w_lora).clamp(-10.0, 5.0)
        w = (-w_exp.exp()).exp()
        g = self._project(self.rwkv6_g_proj, x_g).float().reshape(b, t, h, d).transpose(1, 2)
        u_bonus = self.rwkv6_u.float()[None]
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                ri, ki, vi, wi = r[:, :, i], k[:, :, i], v[:, :, i], w[:, :, i]
                u_kv = (u_bonus * ki).unsqueeze(-1) * vi.unsqueeze(-2)
                outputs.append(torch.einsum("bhd,bhdv->bhv", ri, state + u_kv))
                state = wi.unsqueeze(-1) * state + ki.unsqueeze(-1) * vi.unsqueeze(-2)
        return torch.stack(outputs, dim=2), state, w, v, g

    def _precond_delta(self, x, mode, q, k, v, log_a, beta, initial_state=None):
        """Diagonal ATK preconditioner with GDN or KDA delta-rule update."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (state, atk) = self._unpack_state(initial_state, ((b, h, d, v_dim), (b, h, d)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (state, atk)
        g_atk = -F.softplus(self._project(self.atk_decay_proj, x).float().reshape(b, t, h, 1).transpose(1, 2))
        beta_atk = self._project(self.atk_beta_proj, x).float().reshape(b, t, h, 1).transpose(1, 2).sigmoid()
        squash_x = max(1.0 + 1e-6, float(getattr(self.config, "precond_squash_x", 1.5)))
        log_squash_x = math.log(squash_x)
        log_scale = self.log_atk_scale.float()[None]
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi = q[:, :, i], k[:, :, i], v[:, :, i]
                atk = g_atk[:, :, i].exp() * atk + beta_atk[:, :, i] * ki.square()
                ell = (atk + 1e-6).log()
                r = ell - log_scale
                s = r / (1.0 + r.abs())
                m_pre = (-log_squash_x * s).exp()
                k_pre = ki * m_pre
                state = log_a[:, :, i].exp().unsqueeze(-1) * state
                err = vi - torch.einsum("bhd,bhdv->bhv", ki, state)
                state = state + k_pre.unsqueeze(-1) * (beta[:, :, i] * err).unsqueeze(-2)
                outputs.append(torch.einsum("bhd,bhdv->bhv", qi, state))
        return torch.stack(outputs, dim=2), (state, atk)

    def _momentum_deltanet(self, x, mode, q, k, v, log_a, beta, initial_state=None):
        """Momentum DeltaNet (arXiv:2605.05838) with dual matrix state (S, M)."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (state, mom) = self._unpack_state(initial_state, ((b, h, d, v_dim), (b, h, d, v_dim)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (state, mom)
        p = F.normalize(self._project(self.momentum_p_proj, x).float().reshape(b, t, h, d).transpose(1, 2), dim=-1)
        mu = (-F.softplus(self._project(self.momentum_mu_proj, x).float().reshape(b, t, h, 1).transpose(1, 2))).clamp_min(-2.0).exp()
        eta_raw = self._project(self.momentum_eta_proj, x).float().reshape(b, t, h, 1).transpose(1, 2).sigmoid() * 1.5
        eta = torch.minimum(eta_raw, float(self.config.beta_max) / beta.clamp_min(1e-6))
        alpha = log_a.exp()
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi, pi = q[:, :, i], k[:, :, i], v[:, :, i], p[:, :, i]
                w = torch.einsum("bhd,bhdv->bhv", pi, state) - vi
                mom = mu[:, :, i].unsqueeze(-1) * mom + (eta[:, :, i] * ki).unsqueeze(-1) * w.unsqueeze(-2)
                state = alpha[:, :, i].unsqueeze(-1) * state - beta[:, :, i].unsqueeze(-1) * mom
                outputs.append(torch.einsum("bhd,bhdv->bhv", qi, state))
        return torch.stack(outputs, dim=2), (state, mom)

    def _gka(self, x, mode, q, k, v, log_a, initial_state=None):
        """Gated KalmaNet solving (H_kk + lamb * I) x = q via Chebyshev steps."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (h_kk, h_kv) = self._unpack_state(initial_state, ((b, h, d, d), (b, h, d, v_dim)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (h_kk, h_kv)
        gk = -F.softplus(self._project(self.gka_gk_proj, x).float().reshape(b, t, h, 1).transpose(1, 2))
        ridge_ratio = self.gka_ridge_logit.float().sigmoid()[None, :]
        n_iters = int(getattr(self.config, "gka_cheb_iters", 8))
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi = q[:, :, i], k[:, :, i], v[:, :, i]
                h_kk = gk[:, :, i].exp().unsqueeze(-1) * h_kk + ki.unsqueeze(-1) * ki.unsqueeze(-2)
                h_kv = log_a[:, :, i].exp().unsqueeze(-1) * h_kv + ki.unsqueeze(-1) * vi.unsqueeze(-2)
                fro = h_kk.square().sum(dim=(-2, -1)).sqrt()
                lamb = ridge_ratio * fro + 1e-3
                x_sol = self._solve_chebyshev(h_kk, lamb, qi, n_iters)
                outputs.append(torch.einsum("bhd,bhdm->bhm", x_sol, h_kv))
        return torch.stack(outputs, dim=2), (h_kk, h_kv)

    def _gated_oja(self, mode, q, k, v, log_a, beta, initial_state=None):
        """Normalized Gated Oja Rule."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (state,) = self._unpack_state(initial_state, ((b, h, d, v_dim),), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), state
        v_hat = F.normalize(v, p=2, dim=-1)
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi = q[:, :, i], k[:, :, i], v_hat[:, :, i]
                state = log_a[:, :, i].exp().unsqueeze(-1) * state
                err_k = ki - torch.einsum("bhdv,bhv->bhd", state, vi)
                state = state + beta[:, :, i].unsqueeze(-1) * (err_k.unsqueeze(-1) * vi.unsqueeze(-2))
                outputs.append(torch.einsum("bhd,bhdv->bhv", qi, state))
        return torch.stack(outputs, dim=2), state

    def _special(self, x, mode, q, k, v, log_a, beta, j, initial_state=None):
        """Portable algorithmic references, all states and inner updates FP32.

        Mamba-3 uses the SISO exponential-trapezoidal/complex recurrence
        (arXiv:2603.15569). LaCT uses completed-chunk negative-dot updates
        (arXiv:2505.23884); local attention belongs in the hybrid schedule.
        These are reference parameterizations, not upstream checkpoint loaders.
        """
        b, h, t, d = v.shape
        kind = self.mixer_type
        if initial_state is not None and kind in _UNSUPPORTED_INITIAL_STATE_MIXERS:
            raise NotImplementedError(f"{kind} does not support initial_state continuation")
        if kind in {"abc", "raven"}:
            return self._slot_gsa(x, mode, q, k, v, initial_state)
        if kind in {"based", "rebased"}:
            return self._poly_linear_attn(q, k, v, mode, initial_state)
        if kind == "lightnet":
            return self._lightnet(x, mode, q, k, v, initial_state)
        if kind == "hgrn":
            return self._hgrn(x, mode, v, log_a, initial_state)
        if kind == "mamba1":
            out, st, _ = self._mamba1(x, mode, v, log_a, initial_state)
            return out, st
        if kind == "rwkv6":
            out, st, _, _, _ = self._rwkv6(x, mode, initial_state=initial_state)
            return out, st
        if kind in {"precond_gdn", "precond_kda"}:
            return self._precond_delta(x, mode, q, k, v, log_a, beta, initial_state)
        if kind == "momentum_deltanet":
            return self._momentum_deltanet(x, mode, q, k, v, log_a, beta, initial_state)
        if kind == "gka":
            return self._gka(x, mode, q, k, v, log_a, initial_state)
        if kind == "gated_oja":
            return self._gated_oja(mode, q, k, v, log_a, beta, initial_state)
        def projected(layer, channels):
            return self._project(layer, x).float().reshape(b, t, h, channels).transpose(1, 2)
        outer = k.unsqueeze(-1) * v.unsqueeze(-2)
        state = q.new_zeros(b, h, d, d) if initial_state is None else initial_state.float()
        outputs = []
        if kind == "comba":
            # arXiv:2506.02475 Eq. 5: independent SPLR feedback and q-d*k read.
            r = beta / self.config.beta_max
            feedback = projected(self.feedback_proj, 1).sigmoid() * r
            reads = q - self.output_feedback.float()[None] * k
            for i in range(t):
                ki = k[:, :, i]
                prediction = (ki.unsqueeze(-2) @ state).squeeze(-2)
                state = log_a[:, :, i].exp().unsqueeze(-1) * state - feedback[:, :, i].unsqueeze(-1) * ki.unsqueeze(-1) * prediction.unsqueeze(-2)
                state = state + r[:, :, i].unsqueeze(-1) * outer[:, :, i]
                outputs.append((reads[:, :, i, None, :] @ state).squeeze(-2))
            return (torch.stack(outputs, 2) if outputs else v.new_empty(b, h, 0, d)), state
        if kind in {"mom", "rodimus", "ham", "cyfa", "gsa2", "kla", "eda", "deltaformer", "mlstm"}:
            return self._extended_memory(x, mode, q, k, v, log_a, beta)
        if kind in {"rwkv7", "mamba3", "deltaproduct", "path"}:
            if kind == "rwkv7":
                rate = projected(self.rate_proj, d).sigmoid()
                replacement = F.normalize(projected(self.replace_proj, d), dim=-1)
            elif kind == "mamba3":
                angles = projected(self.angle_proj, d // 2)
                dt = -log_a / self.A_log.float().exp()[None, :, None]
                mix = beta / self.config.beta_max
            else:
                rank = self.config.deltaproduct_householder if kind == "deltaproduct" else 1
                keys = F.normalize(projected(self.reflect_proj, d * rank).reshape(b, h, t, rank, d), dim=-1)
                rates = projected(self.reflect_beta_proj, rank).sigmoid() * self.config.beta_max if kind == "deltaproduct" else beta
                return self._affine_scan(q, keys, rates, v, mode, append=outer if kind == "path" else None)
            # Apply structured transitions directly: each rank-one update costs
            # O(D*V), without composing or multiplying dense D-by-D matrices.
            for i in range(t):
                if kind == "rwkv7":
                    u = replacement[:, :, i]
                    read = ((rate[:, :, i] * u).unsqueeze(-2) @ state).squeeze(-2)
                    state = log_a[:, :, i].exp().unsqueeze(-1) * state - u.unsqueeze(-1) * read.unsqueeze(-2) + outer[:, :, i]
                elif kind == "mamba3":
                    decay = log_a[:, :, i].exp().unsqueeze(-1)
                    state = decay * self._rotate_state(state, angles[:, :, i])
                    previous = outer[:, :, i - 1] if i else torch.zeros_like(state)
                    transported = decay * self._rotate_state(previous, angles[:, :, i])
                    state = state + dt[:, :, i].unsqueeze(-1) * (mix[:, :, i].unsqueeze(-1) * outer[:, :, i] + (1 - mix[:, :, i]).unsqueeze(-1) * transported)
                outputs.append((q[:, :, i, None, :] @ state).squeeze(-2))
            return (torch.stack(outputs, 2) if outputs else v.new_empty(b, h, 0, d)), state
        if kind in {"elu_linear", "elu_norm", "elu_qknorm"}:
            if t == 0:
                return v.new_empty(b, h, 0, d), state
            kv_cum = outer.cumsum(dim=2)
            state = kv_cum[:, :, -1]
            out = (q.unsqueeze(-2) @ kv_cum).squeeze(-2)
            if kind == "elu_linear":
                denom = (q * k.cumsum(dim=2)).sum(-1, keepdim=True) + self.config.norm_eps
                out = out / denom
            return out, state
        elif kind == "gsa":
            slots = self.config.gsa_num_slots
            mk, mv = q.new_zeros(b, h, slots, d), q.new_zeros(b, h, slots, d)
            assignment = projected(self.slot_proj, slots).softmax(-1)
            for i in range(t):
                decay = log_a[:, :, i].exp().unsqueeze(-1)
                write = (1.0 - decay) * assignment[:, :, i, :, None]
                mk = decay * mk + write * k[:, :, i, None, :]
                mv = decay * mv + write * v[:, :, i, None, :]
                logits = (mk * q[:, :, i, None, :]).sum(-1) / d ** 0.5
                outputs.append((logits.softmax(-1).unsqueeze(-1) * mv).sum(-2))
            state = torch.stack((mk, mv), 2)
        elif kind == "mesanet":
            # Exact causal regularized least squares: (lambda I + K^T K) W=K^T V.
            ridge = F.softplus(self.ridge_log.float()) + self.config.norm_eps
            gram = torch.eye(d, device=q.device, dtype=torch.float32)[None, None] * ridge[None, :, None, None]
            gram = gram.expand(b, h, d, d)
            for i in range(t):
                ki = k[:, :, i]
                gram = gram + ki.unsqueeze(-1) * ki.unsqueeze(-2)
                state = state + outer[:, :, i]
                weights = torch.linalg.solve(gram, state)
                outputs.append((q[:, :, i, None, :] @ weights).squeeze(-2))
        elif kind == "log_linear":
            # Binary carries maintain disjoint dyadic blocks of the causal prefix.
            # Unlike an ordinary prefix sum, each scale has a learned read weight.
            levels = []
            for i in range(t):
                carry, level = outer[:, :, i], 0
                while level < len(levels) and levels[level] is not None:
                    carry = levels[level] + carry
                    levels[level] = None
                    level += 1
                if level == len(levels):
                    levels.append(carry)
                else:
                    levels[level] = carry
                state = torch.zeros_like(state)
                for level, block in enumerate(levels):
                    if block is not None:
                        index = min(level, self.scale_logits.shape[-1] - 1)
                        weight = 2.0 * self.scale_logits[:, index].float().sigmoid()
                        state = state + weight[None, :, None, None] * block
                outputs.append((q[:, :, i, None, :] @ state).squeeze(-2))
        elif kind in {"ttt_mlp", "lact"}:
            w1 = self.fast_w1.float().unsqueeze(0).expand(b, -1, -1, -1)
            w2 = self.fast_w2.float().unsqueeze(0).expand(b, -1, -1, -1)
            grad1, grad2 = torch.zeros_like(w1), torch.zeros_like(w2)
            for i in range(t):
                g1, g2 = self._mlp_gradient(k[:, :, i], v[:, :, i], w1, w2, negative_dot=kind == "lact")
                if kind == "ttt_mlp":
                    # Both gradients use the SAME pre-update weights.
                    w1 = w1 - self.config.ttt_lr * self.config.ttt_mlp_layer1_lr_scale * g1
                    w2 = w2 - self.config.ttt_lr * g2
                    outputs.append(self._mlp_read(q[:, :, i], w1, w2)[0])
                else:
                    outputs.append(self._mlp_read(q[:, :, i], w1, w2)[0])
                    grad1, grad2 = grad1 + g1, grad2 + g2
                    if (i + 1) % self.config.chunk_size == 0:
                        w1 = w1 - self.config.ttt_lr * self._orthogonalize(grad1 / self.config.chunk_size)
                        w2 = w2 - self.config.ttt_lr * self._orthogonalize(grad2 / self.config.chunk_size)
                        grad1, grad2 = torch.zeros_like(w1), torch.zeros_like(w2)
            state = torch.cat((w1, w2), -1)
        else:
            raise ValueError(f"No reference recurrence for {kind}")
        return (torch.stack(outputs, 2) if outputs else v.new_empty(b, h, 0, d)), state

    def _extended_memory(self, x, mode, q, k, v, log_a, beta):
        """Small portable mechanism references, not upstream checkpoint replicas.

        Non-affine memories run exact online updates within chunk boundaries;
        chunk mode is a scheduling reference, not a parallel-kernel speed claim.
        HAM uses a dense masked buffer to avoid data-dependent shapes. KLA uses
        a diagonal covariance approximation. CyFA uses real Fourier fractional
        cyclic transport (arXiv:2609.36259, Eqs. 12, 15, 18).
        """
        b, h, t, d = q.shape
        kind = self.mixer_type
        def proj(layer, width):
            return self._project(layer, x).float().reshape(b, t, h, width).transpose(1, 2)
        state = q.new_zeros(b, h, d, d)
        rate = beta / self.config.beta_max
        if kind == "mom":
            state = q.new_zeros(b, h, self.num_memories, d, d)
            logits = proj(self.memory_router, self.num_memories)
            selected = logits.topk(self.memory_top_k, dim=-1).indices
            mask = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, selected, True)
            route = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        if kind == "eda":
            write = F.normalize(proj(self.write_proj, d), dim=-1)
        if kind in {"rodimus", "mlstm"}:
            second = proj(self.secondary_gate, 1)
        if kind == "rodimus":
            semantic = q.new_zeros(b, h, d)
        if kind in {"gsa2", "cyfa"}:
            slots = self.clock_slots if kind == "cyfa" else self.config.gsa_num_slots
            mk, mv = q.new_zeros(b, h, slots, d), q.new_zeros(b, h, slots, d)
            if kind == "gsa2":
                mk = F.normalize(self.slot_keys.float(), dim=-1)[None].expand(b, -1, -1, -1)
                assignment = proj(self.slot_proj, slots).softmax(-1)
            else:
                clock = proj(self.clock_proj, 1).sigmoid()
                positions = torch.arange(slots, device=q.device, dtype=torch.float32)
                distance = positions[:, None] - positions[None, :]
                frequency = torch.arange(1, (slots + 1) // 2, device=q.device, dtype=torch.float32) * (2 * torch.pi / slots)
                age_zero = F.one_hot(torch.zeros((), dtype=torch.long, device=q.device), slots).to(q.dtype)
        if kind == "kla":
            covariance = q.new_ones(b, h, d)
            noise = F.softplus(proj(self.noise_proj, 2)) + self.config.norm_eps
        if kind == "ham":
            admitted = []
            threshold = getattr(self.config, "ham_surprise_threshold", 1.0)
        if kind == "mlstm":
            normalizer = q.new_zeros(b, h, d)
            stabilizer = q.new_zeros(b, h, 1)
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi = q[:, :, i], k[:, :, i], v[:, :, i]
                a, r = log_a[:, :, i].exp(), rate[:, :, i]
                if kind == "mom":
                    prediction = torch.einsum("bhd,bhedv->bhev", ki, state)
                    delta = ki[:, :, None, :, None] * (vi[:, :, None, :] - prediction).unsqueeze(-2)
                    # Nonselected memories are untouched, including their decay.
                    candidate = a[:, :, None, :, None] * state + r[:, :, None, :, None] * delta
                    state = torch.where(mask[:, :, i, :, None, None], candidate, state)
                    reads = torch.einsum("bhd,bhedv->bhev", qi, state)
                    y = (route[:, :, i, :, None] * reads).sum(-2)
                elif kind == "eda":
                    state = a.unsqueeze(-1) * state
                    prediction = torch.einsum("bhd,bhdv->bhv", ki, state)
                    error = vi - prediction
                    wi = write[:, :, i]
                    state = state + r.unsqueeze(-1) * wi.unsqueeze(-1) * error.unsqueeze(-2)
                    y = torch.einsum("bhd,bhdv->bhv", qi, state)
                elif kind == "rodimus":
                    semantic_gate = second[:, :, i].sigmoid()
                    semantic = semantic_gate * semantic + (1 - semantic_gate) * vi
                    # Compression and semantic-memory integration have separate timescales.
                    state = a.unsqueeze(-1) * state + (1 - a).unsqueeze(-1) * ki.unsqueeze(-1) * semantic.unsqueeze(-2)
                    y = torch.einsum("bhd,bhdv->bhv", qi, state)
                elif kind == "ham":
                    prediction = torch.einsum("bhd,bhdv->bhv", ki, state)
                    error = vi - prediction
                    admitted.append(error.norm(dim=-1) > threshold)
                    state = a.unsqueeze(-1) * state + r.unsqueeze(-1) * ki.unsqueeze(-1) * error.unsqueeze(-2)
                    approximate = torch.einsum("bhd,bhdv->bhv", qi, state)
                    valid = torch.stack(admitted, -1)
                    scores = torch.einsum("bhd,bhtd->bht", qi, k[:, :, :i + 1]) / d ** 0.5
                    probs = scores.masked_fill(~valid, -torch.finfo(scores.dtype).max).softmax(-1) * valid
                    probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-20)
                    exact = torch.einsum("bht,bhtv->bhv", probs, v[:, :, :i + 1])
                    y = torch.where(valid.any(-1, keepdim=True), exact, approximate)
                elif kind == "gsa2":
                    eta = r.unsqueeze(-1) * assignment[:, :, i, :, None]
                    response = (mk * ki.unsqueeze(-2)).sum(-1, keepdim=True)
                    # Gated Oja key learning and delta value learning share slots.
                    mk = mk + eta * response * (ki.unsqueeze(-2) - response * mk)
                    mk = F.normalize(mk, dim=-1)
                    mv = mv + eta * (vi.unsqueeze(-2) - mv)
                    weights = (mk * qi.unsqueeze(-2)).sum(-1).softmax(-1)
                    y = (weights.unsqueeze(-1) * mv).sum(-2)
                    state = torch.stack((mk, mv), 2)
                elif kind == "cyfa":
                    phase = (distance - clock[:, :, i, :, None])[..., None] * frequency
                    transport = (1 + 2 * phase.cos().sum(-1)) / slots
                    mk = a.unsqueeze(-1) * (transport @ mk) + r.unsqueeze(-1) * age_zero[None, None, :, None] * ki.unsqueeze(-2)
                    mv = a.unsqueeze(-1) * (transport @ mv) + r.unsqueeze(-1) * age_zero[None, None, :, None] * vi.unsqueeze(-2)
                    read_keys = self.clock_readout.float()[None] @ mk
                    read_values = self.clock_readout.float()[None] @ mv
                    weights = ((read_keys * qi.unsqueeze(-2)).sum(-1) / d ** 0.5).softmax(-1)
                    y = (weights.unsqueeze(-1) * read_values).sum(-2)
                    state = torch.stack((mk, mv), 2)
                elif kind == "kla":
                    covariance = a.square() * covariance + noise[:, :, i, :1]
                    pk = covariance * ki
                    gain = pk / ((ki * pk).sum(-1, keepdim=True) + noise[:, :, i, 1:])
                    state = a.unsqueeze(-1) * state
                    error = vi - torch.einsum("bhd,bhdv->bhv", ki, state)
                    state = state + gain.unsqueeze(-1) * error.unsqueeze(-2)
                    covariance = (covariance - gain * pk).clamp_min(self.config.norm_eps)
                    y = torch.einsum("bhd,bhdv->bhv", qi, state)
                elif kind == "deltaformer":
                    qs, ks = qi.softmax(-1), ki.softmax(-1)
                    state = a.unsqueeze(-1) * state
                    error = vi - torch.einsum("bhd,bhdv->bhv", ks, state)
                    state = state + r.unsqueeze(-1) * ks.unsqueeze(-1) * error.unsqueeze(-2)
                    y = torch.einsum("bhd,bhdv->bhv", qs, state)
                elif kind == "mlstm":
                    log_input = second[:, :, i]
                    log_forget = log_a[:, :, i]
                    new_stabilizer = torch.maximum(log_forget + stabilizer, log_input)
                    forget = (log_forget + stabilizer - new_stabilizer).exp()
                    ingate = (log_input - new_stabilizer).exp()
                    state = forget.unsqueeze(-1) * state + ingate.unsqueeze(-1) * ki.unsqueeze(-1) * vi.unsqueeze(-2)
                    normalizer = forget * normalizer + ingate * ki
                    log_denominator = (normalizer * qi).sum(-1, keepdim=True).abs().clamp_min(self.config.norm_eps).log()
                    log_denominator = torch.maximum(log_denominator, -new_stabilizer)
                    y = torch.einsum("bhd,bhdv->bhv", qi, state) * (-log_denominator).exp()
                    stabilizer = new_stabilizer
                outputs.append(y)
        return (torch.stack(outputs, 2) if outputs else v.new_empty(b, h, 0, d)), state

    def _prepare_with_state(self, x: Tensor, v0=None, v_aug=None, conv_state: dict | None = None, offset: int = 0):
        b, t, _ = x.shape
        new_conv_state: dict[str, Tensor] = {}
        ksize = self.config.conv_kernel_size
        def project(name):
            layer = getattr(self, name + "_proj")
            if layer is None:
                return None
            z = self._project(layer, x)
            if t > 0 and name in self.convs:
                prev_buf = None if conv_state is None else conv_state.get(name)
                z, new_conv_state[name] = _apply_conv_module_step(self.convs[name], z, prev_buf, ksize)
            return z.reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2).float()
        q, k, v = (project(name) for name in ("q", "k", "v"))
        if t > 0 and self.tied_kv_conv is not None and k is not None:
            def flat(z):
                return z.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim).to(self._param_dtype(self.k_proj))
            k_flat, new_conv_state["k"] = _apply_conv1d_step(
                self.tied_kv_conv.conv, flat(k), None if conv_state is None else conv_state.get("k"), ksize
            )
            v_flat, new_conv_state["v"] = _apply_conv1d_step(
                self.tied_kv_conv.conv, flat(v), None if conv_state is None else conv_state.get("v"), ksize
            )
            k, v = (z.reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2).float() for z in (k_flat, v_flat))
        kind = self.mixer_type
        if kind in {"elu_linear", "elu_norm", "elu_qknorm"}:
            if kind == "elu_qknorm":
                temperature = self.log_temperature.float().exp()
                q, k = (self._rms(z) * temperature for z in (q, k))
            q, k = F.elu(q) + 1.0, F.elu(k) + 1.0
        elif kind == "gsa":
            if self.config.qk_norm:
                q, k = self._rms(q), self._rms(k)
        else:
            if q is not None:
                q = F.normalize(q, dim=-1)
            if k is not None:
                k = F.normalize(k, dim=-1)
        def value_shape(z):
            if z.ndim == 3:
                z = z.reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            return z.float()
        if v0 is not None:
            v = (v + value_shape(v0)) * 0.5
        if v_aug is not None:
            v = v + value_shape(v_aug)
        if self.beta_proj is None:
            beta = v.new_ones(b, self.n_heads, t, 1)
        else:
            beta_sig = torch.sigmoid(self._project(self.beta_proj, x).float()).transpose(1, 2).unsqueeze(-1)
            if self.mixer_type == "gated_oja":
                beta = beta_sig
            elif self.mixer_type == "momentum_deltanet":
                beta = beta_sig * min(1.5, float(self.config.beta_max))
            else:
                beta = beta_sig * self.config.beta_max
        kind = self.mixer_type
        if kind in {"retnet", "lightning"}:
            h = torch.arange(self.n_heads, device=x.device, dtype=torch.float32)
            log_a = torch.log1p(-torch.pow(2.0, -5.0 - h)).view(1, -1, 1, 1).expand(b, -1, t, 1)
        elif self.decay_proj is None or kind in {"deltanet", "ttt_linear"}:
            log_a = v.new_zeros(b, self.n_heads, t, 1)
        else:
            raw = self._project(self.decay_proj, x).float().reshape(b, t, self.n_heads, self.decay_channels).transpose(1, 2)
            if kind in {"simple_gla", "lightnet", "gated_oja", "precond_gdn", "momentum_deltanet", "gka"}:
                log_a = -F.softplus(raw)
            elif kind == "precond_kda":
                log_a = (-F.softplus(raw)).clamp_min(self.config.kda_log_decay_floor)
            elif kind == "mamba1":
                log_a = -F.softplus(raw).clamp_max(2.0)
            elif kind == "hgrn":
                lb = 1.0 - math.exp(-float(self.layer_idx) / max(1, self.config.n_layers))
                f = lb + (1.0 - lb) * raw.sigmoid()
                log_a = f.clamp_min(torch.finfo(torch.float32).tiny).log()
            else:
                dt = F.softplus(raw)
                log_a = -self.A_log.float().exp()[None, :, None, :] * dt
                if kind == "mamba2":
                    v = v * dt
                if kind == "kda":
                    log_a = log_a.clamp_min(self.config.kda_log_decay_floor)
        j = k
        if kind == "hgrn2":
            # The first layer has no floor; higher layers retain longer memory.
            floor = (self.layer_idx / max(1, self.config.n_layers)) * self.lower_bound.float().sigmoid()
            decay = floor[None, :, None] + (1.0 - floor[None, :, None]) * log_a.exp()
            log_a = decay.clamp_min(torch.finfo(torch.float32).tiny).log()
            j = (1.0 - decay) * k
        if kind == "gdn2":
            delta = self._project(self.j_proj, x).float().reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            # Project the independently learned write vector into the unit ball
            # centered at the normalized erase key (ellipsoid before whitening).
            delta = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1.0)
            j = k + delta
            beta = beta / self.config.beta_max
        if kind == "stable_gdn2":
            mode = getattr(self.config, "stable_gdn2_mode", "symmetric")
            if mode not in ("symmetric", "d_clamp", "j_proj"):
                raise ValueError(f"Unknown stable_gdn2_mode: {mode}")
            if mode == "symmetric":
                j = F.normalize(project("j"), p=2, dim=-1)
                beta = beta.clamp_max(1.95)
            else:
                # Closed-form rank-one contraction: https://spaces.ac.cn/archives/11945
                j_unit = F.normalize(project("j"), p=2, dim=-1)
                k = F.normalize(k, p=2, dim=-1)
                beta_val = beta.clamp_max(self.config.beta_max)
                u = beta_val * j_unit
                c = (u * k).sum(-1, keepdim=True)
                u_norm = (u.square().sum(-1, keepdim=True) + 1e-12).sqrt()
                if mode == "d_clamp":
                    rho = 0.5 * (u_norm + (u_norm.square() - 4.0 * c + 4.0).clamp_min(1e-12).sqrt())
                    rho = rho.clamp_min(1.0)
                    log_a = torch.minimum(log_a, -rho.log())
                    j = j_unit
                    beta = beta_val
                else:
                    lam = log_a.exp().clamp_min(1e-6)
                    inverse_lam = lam.reciprocal()
                    # Preserving c is feasible only when |1-c| <= 1/lam.
                    # Negative c can violate this even with beta <= 1.95.
                    c_eff = torch.minimum(torch.maximum(c, 1.0 - inverse_lam), 1.0 + inverse_lam)
                    tau = ((c_eff - 1.0) * lam + inverse_lam).clamp_min(c_eff.abs())
                    u_perp = u - c * k
                    u_perp_sq = u_perp.square().sum(-1, keepdim=True)
                    slack = (tau.square() - c_eff.square()).clamp_min(0.0)
                    # Smooth strictly-contractive radial scaling avoids the
                    # infinite derivative of sqrt(slack) near slack -> 0+.
                    scale_t = (slack / ((slack + 1e-3).sqrt() * (u_perp_sq + 1e-6).sqrt())).clamp_max(1.0)
                    u_star = c_eff * k + scale_t * u_perp
                    j = u_star / beta_val.clamp_min(1e-6)
                    beta = beta_val
        if kind == "ttt_linear":
            beta = torch.full_like(beta, self.config.ttt_lr)
        if self.qkvo_rope is not None:
            cos, sin = self.qkvo_rope(t, device=x.device, dtype=torch.float32, offset=offset)
            if q is not None and k is not None:
                q, k, v = apply_qkvo_rotary(q, k, v, cos, sin)
            else:
                from ..pe import apply_rotary_emb
                if q is not None:
                    q = apply_rotary_emb(q, cos, sin)
                if k is not None:
                    k = apply_rotary_emb(k, cos, sin)
                v = apply_rotary_emb(v, cos, sin)
            if kind not in {"gdn2", "stable_gdn2", "hgrn2"}:
                j = k
            else:
                from ..pe import apply_rotary_emb
                j = apply_rotary_emb(j, cos, sin)
        return (q, k, v, log_a, beta, j), new_conv_state

    def _prepare(self, x: Tensor, v0=None, v_aug=None):
        prepared, _ = self._prepare_with_state(x, v0=v0, v_aug=v_aug)
        return prepared

    def _recurrent(self, q, k, v, log_a, beta, j, initial_state=None):
        if self.mixer_type == "titans" and initial_state is not None:
            raise NotImplementedError("titans requires momentum state and does not support initial_state continuation")
        b, h, t, d = q.shape
        state = q.new_zeros(b, h, d, v.shape[-1]) if initial_state is None else initial_state.float()
        momentum = torch.zeros_like(state)
        outputs = []
        delta_rule = self.mixer_type in {"deltanet", "gdn", "kda", "gdn2", "stable_gdn2", "ttt_linear"}
        stable_symmetric = (self.mixer_type == "stable_gdn2"
                            and getattr(self.config, "stable_gdn2_mode", "symmetric") == "symmetric")
        for i in range(t):
            if self.mixer_type == "titans":
                error = v[:, :, i] - torch.einsum("bhd,bhdv->bhv", k[:, :, i], state)
                grad = k[:, :, i, :, None] * error[:, :, None, :]
                momentum = self.config.titans_momentum * momentum + self.config.ttt_lr * grad
                state = (1.0 - self.config.titans_decay) * state + momentum
            else:
                state = log_a[:, :, i].exp().unsqueeze(-1) * state
                value = v[:, :, i]
                if stable_symmetric:
                    # Symmetric erase is non-expansive; independent writes consume
                    # the decay budget. For bounded values, ||S_T|| <= M sqrt(T).
                    erase = beta[:, :, i] * torch.einsum("bhd,bhdv->bhv", k[:, :, i], state)
                    state = state - k[:, :, i, :, None] * erase[:, :, None, :]
                    u_decay = -torch.expm1(2 * log_a[:, :, i])
                    scale = torch.where(u_decay > 0, u_decay.clamp_min(1e-12).sqrt(), torch.zeros_like(u_decay))
                    value = value * scale * (beta[:, :, i] / self.config.beta_max)
                elif delta_rule:
                    value = beta[:, :, i] * (value - torch.einsum("bhd,bhdv->bhv", k[:, :, i], state))
                state = state + j[:, :, i, :, None] * value[:, :, None, :]
            outputs.append(torch.einsum("bhd,bhdv->bhv", q[:, :, i], state))
        out = torch.stack(outputs, dim=2) if outputs else v.new_empty(b, h, 0, v.shape[-1])
        return out, state

    def _chunkwise(self, q, k, v, log_a, beta, j, initial_state=None):
        if self.mixer_type == "titans":
            # Momentum carries a second matrix state; keep its exact online GD
            # recurrence rather than silently dropping momentum at chunk edges.
            return self._recurrent(q, k, v, log_a, beta, j, initial_state)
        b, h, t, d = q.shape
        state = q.new_zeros(b, h, d, v.shape[-1]) if initial_state is None else initial_state.float()
        outputs = []
        chunk = min(self.config.chunk_size, 32) if self.mixer_type == "kda" else self.config.chunk_size
        delta_rule = self.mixer_type in {"deltanet", "gdn", "kda", "gdn2", "stable_gdn2", "ttt_linear"}
        stable_symmetric = (self.mixer_type == "stable_gdn2"
                            and getattr(self.config, "stable_gdn2_mode", "symmetric") == "symmetric")
        for start in range(0, t, chunk):
            stop = min(start + chunk, t)
            qc, kc, vc, jc = (z[:, :, start:stop] for z in (q, k, v, j))
            bc = beta[:, :, start:stop]
            prefix = log_a[:, :, start:stop].cumsum(dim=2, dtype=torch.float32)
            n = stop - start
            causal = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
            # P_i-P_j only occurs for i >= j, hence every exponent is <= 0.
            diff = prefix.unsqueeze(3) - prefix.unsqueeze(2)
            weights = diff.masked_fill(~causal[None, None, :, :, None], 0).exp()
            weights = weights * causal[None, None, :, :, None]
            propagated = prefix.exp().unsqueeze(-1) * state.unsqueeze(2)
            if stable_symmetric:
                u_decay = -torch.expm1(2 * log_a[:, :, start:stop])
                scale = torch.where(u_decay > 0, u_decay.clamp_min(1e-12).sqrt(), torch.zeros_like(u_decay))
                external = vc * scale * (bc / self.config.beta_max)
                # Known j-writes form the forcing term; only symmetric k-erases
                # participate in the SAME unit-lower-triangular WY solve.
                write_keys = jc
                jc = kc
            if delta_rule:
                interaction = torch.einsum("bhid,bhijd,bhjd->bhij", kc, weights, jc)
                lower = (interaction * bc).tril(diagonal=-1)
                identity = torch.eye(n, device=q.device, dtype=torch.float32)
                rhs = bc * (vc - torch.einsum("bhid,bhidv->bhiv", kc, propagated))
                if stable_symmetric:
                    cross = torch.einsum("bhid,bhijd,bhjd->bhij", kc, weights, write_keys)
                    rhs = -bc * (torch.einsum("bhid,bhidv->bhiv", kc, propagated)
                                 + cross.tril(diagonal=-1) @ external)
                # WY/UT representation: residual writes satisfy (I+L) r = rhs.
                if q.device.type == "mps":
                    # Some PyTorch MPS versions lack solve_triangular. Native
                    # forward substitution preserves autograd and stays on MPS.
                    rows = []
                    for row in range(n):
                        correction = (lower[:, :, row, :row].unsqueeze(-1)
                                      * torch.stack(rows, dim=2)).sum(dim=2) if rows else 0.0
                        rows.append(rhs[:, :, row] - correction)
                    writes = torch.stack(rows, dim=2)
                else:
                    writes = torch.linalg.solve_triangular(lower + identity, rhs, upper=False, unitriangular=True)
            else:
                writes = vc
            attention = torch.einsum("bhid,bhijd,bhjd->bhij", qc, weights, jc)
            outputs.append(torch.einsum("bhid,bhidv->bhiv", qc, propagated) + attention @ writes)
            if stable_symmetric:
                direct = torch.einsum("bhid,bhijd,bhjd->bhij", qc, weights, write_keys)
                outputs[-1] = outputs[-1] + direct @ external
            terminal_keys = weights[:, :, -1] * jc
            state = propagated[:, :, -1] + torch.einsum("bhjd,bhjv->bhdv", terminal_keys, writes)
            if stable_symmetric:
                state = state + torch.einsum("bhjd,bhjv->bhdv", weights[:, :, -1] * write_keys, external)
        return (torch.cat(outputs, dim=2) if outputs else v.new_empty(b, h, 0, v.shape[-1])), state

    def _forward_mode(self, x, mode, *, shared_kv=None, v0=None, v_aug=None, initial_state=None):
        if initial_state is not None and self.mixer_type in _UNSUPPORTED_INITIAL_STATE_MIXERS:
            raise NotImplementedError(f"{self.mixer_type} does not support initial_state continuation")
        needs_conv = bool(self.convs or self.tied_kv_conv or getattr(self, "mamba1_conv", None) is not None)
        needs_offset = self.qkvo_rope is not None
        conv_state = None
        offset = 0
        rec_initial = initial_state
        if isinstance(initial_state, dict):
            if "state" not in initial_state:
                raise ValueError("Structured initial_state dict must contain 'state'")
            rec_initial = initial_state["state"]
            conv_state = initial_state.get("conv")
            offset = int(initial_state.get("offset", 0))
        if initial_state is not None:
            if needs_conv and conv_state is None:
                raise NotImplementedError(
                    "Incremental decode with short_conv/mamba1_conv requires conv buffers in initial_state dict"
                )
            if needs_offset and (not isinstance(initial_state, dict) or "offset" not in initial_state):
                raise NotImplementedError(
                    "Incremental decode with qkvo_rope requires offset in initial_state dict"
                )
        # Autocast must not silently downcast the matrix-state accumulations.
        rwkv6_g = None
        new_conv_state: dict[str, Tensor] = {}
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.mixer_type == "rwkv6":
                result, state, decay_gate, v, rwkv6_g = self._rwkv6(
                    x, mode, v0=v0, v_aug=v_aug, initial_state=rec_initial
                )
                beta_mean = x.new_zeros(())
                mean_decay_gate = decay_gate.mean()
            else:
                prepared, new_conv_state = self._prepare_with_state(
                    x, v0=v0, v_aug=v_aug, conv_state=conv_state, offset=offset
                )
                if self.mixer_type == "mamba1":
                    _, _, v_p, log_a_p, _, _ = prepared
                    m1_buf = None if conv_state is None else conv_state.get("mamba1")
                    result, state, new_m1_buf = self._mamba1(
                        x, mode, v_p, log_a_p, initial_state=rec_initial, mamba1_conv_buf=m1_buf
                    )
                    if new_m1_buf is not None:
                        new_conv_state["mamba1"] = new_m1_buf
                elif self.mixer_type in self._SPECIAL:
                    result, state = self._special(x, mode, *prepared, initial_state=rec_initial)
                else:
                    fn = self._chunkwise if mode == "chunkwise" else self._recurrent
                    result, state = fn(*prepared, initial_state=rec_initial)
                _, _, v, log_a, beta, _ = prepared
                beta_mean = beta.mean()
                mean_decay_gate = log_a.exp().mean()
        with torch.no_grad():
            self.last_telemetry = {
                "state_norm": _safe_float(self._state_norm(state)),
                "mean_decay_gate": _safe_float(mean_decay_gate),
                "beta_mean": _safe_float(beta_mean),
            }
            if self.replay_cache is not None and not type(x).__name__.endswith("FakeTensor"):
                self.replay_cache = ReplaySSMCache(checkpoint_interval=max(1, self.config.chunk_size))
                for t_idx in range(x.shape[1]):
                    self.replay_cache.push(x[:, t_idx].detach())
                self.last_telemetry["replay_checkpoints"] = float(len(self.replay_cache.checkpoints))
        if self.qkvo_rope is not None:
            cos, sin = self.qkvo_rope(x.shape[1], device=x.device, dtype=torch.float32, offset=offset)
            result = inverse_rotary(result, cos, sin)
        if self.mixer_type == "mamba2":
            z = self._project(self.mamba_z_proj, x).float()
            z = z.reshape(x.shape[0], x.shape[1], self.n_heads, self.head_dim).transpose(1, 2)
            skip = self._project(self.v_proj, x).float()
            skip = skip.reshape(x.shape[0], x.shape[1], self.n_heads, self.head_dim).transpose(1, 2)
            result = (result + self.mamba_D.float()[None, :, None, None] * skip) * F.silu(z)
        if self.mixer_type != "elu_linear":
            result = self.out_norm(result)
        if self.mixer_type in {"lightnet", "raven"}:
            g = self._project(self.gate_proj, x).float()
            g = g.reshape(x.shape[0], x.shape[1], self.n_heads, self.head_dim).transpose(1, 2)
            result = result * F.silu(g)
        elif rwkv6_g is not None:
            result = result * F.silu(rwkv6_g)
        result = self.output_gate(x, result.to(x.dtype))
        result = result.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.n_heads * self.head_dim)
        result = result.to(self._param_dtype(self.out_proj))
        packed_state = self._pack_state(state)
        final_states = {"state": state, "conv": new_conv_state, "offset": offset + x.shape[1]} if (needs_conv or needs_offset) else state
        extras = {
            "final_state": packed_state,
            "final_states": final_states,
            "v": v.to(x.dtype),
            "telemetry": self.last_telemetry,
        }
        return self.out_proj(result), x.new_zeros(()), extras

    def forward_recurrent(self, x: Tensor, *, shared_kv=None, v0=None, v_aug=None, exec_mode=None, initial_state=None):
        return self._forward_mode(x, "recurrent", shared_kv=shared_kv, v0=v0, v_aug=v_aug, initial_state=initial_state)

    def forward_chunkwise(self, x: Tensor, *, shared_kv=None, v0=None, v_aug=None, exec_mode=None, initial_state=None):
        return self._forward_mode(x, "chunkwise", shared_kv=shared_kv, v0=v0, v_aug=v_aug, initial_state=initial_state)

    def forward(self, x: Tensor, *, shared_kv=None, v0=None, v_aug=None, exec_mode: str | None = None, initial_state=None) -> tuple[Tensor, Tensor, dict]:
        mode = exec_mode or self.config.linear_exec_mode
        if mode not in {"recurrent", "chunkwise"}:
            raise ValueError(f"Unknown linear execution mode: {mode}")
        return self._forward_mode(x, mode, shared_kv=shared_kv, v0=v0, v_aug=v_aug, initial_state=initial_state)
