"""Small CPU reference implementations of adaptation, distillation and merging.

Distillation consumes aligned logits: callers must generate OPD inputs with the
student, and align teacher context positions before calling context distillation.
TIES/DARE operate on task vectors relative to ``base_state_dict``; when omitted,
inputs are interpreted as task vectors relative to zero, not inferred checkpoints.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Freeze a linear layer and train a scaled, initially zero low-rank update."""

    def __init__(self, base_linear: nn.Linear, rank: int = 4, alpha: float = 8.0, rslora: bool = False):
        super().__init__()
        if not isinstance(base_linear, nn.Linear) or rank < 1:
            raise ValueError("base_linear must be Linear and rank must be positive")
        self.base = base_linear
        self.base.requires_grad_(False)
        self.rank, self.alpha, self.rslora = rank, float(alpha), bool(rslora)
        self.scaling = self.alpha / (math.sqrt(self.rank) if self.rslora else self.rank)
        self.in_features, self.out_features = base_linear.in_features, base_linear.out_features
        self.lora_A = nn.Parameter(base_linear.weight.new_empty(rank, self.in_features))
        self.lora_B = nn.Parameter(base_linear.weight.new_zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> Tensor:
        return self.base.weight + self.scaling * (self.lora_B @ self.lora_A)

    @property
    def bias(self) -> Tensor | None:
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias)

    def merge_to_linear(self) -> nn.Linear:
        """Materialize a standalone nn.Linear containing the merged adapter weights."""
        has_bias = self.base.bias is not None
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self.weight.detach().to(merged.weight.dtype))
            if has_bias:
                merged.bias.copy_(self.base.bias.detach().to(merged.bias.dtype))
        return merged


class DoRALinear(LoRALinear):
    """Learn output-row magnitudes separately from LoRA weight directions."""

    def __init__(self, base_linear: nn.Linear, rank: int = 4, alpha: float = 8.0, rslora: bool = False):
        super().__init__(base_linear, rank, alpha, rslora=rslora)
        self.magnitude = nn.Parameter(base_linear.weight.detach().float().norm(dim=1).to(base_linear.weight.dtype))
        self.magnitude._lmhub_role = "gate_1d"

    @property
    def weight(self) -> Tensor:
        direction = super().weight
        norm = direction.float().norm(dim=1, keepdim=True).clamp_min(1e-12).detach()
        return direction * (self.magnitude.float().unsqueeze(1) / norm).to(direction.dtype)


def inject_lora(model: nn.Module, target_substrings=("q_proj", "v_proj"),
                rank: int = 4, use_dora: bool = False, alpha: float = 8.0,
                rslora: bool = False) -> nn.Module:
    """Freeze the model, replace matching linears in place, and return it."""
    matches = [(name, module) for name, module in model.named_modules()
               if isinstance(module, nn.Linear) and any(s in name for s in target_substrings)]
    if not matches:
        raise ValueError("No linear layers match target_substrings")
    model.requires_grad_(False)
    adapter = DoRALinear if use_dora else LoRALinear
    for name, module in matches:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, adapter(module, rank=rank, alpha=alpha, rslora=rslora))
    return model


def lora_plus_param_groups(model: nn.Module, lr: float, lr_ratio: float = 16.0) -> list[dict[str, Any]]:
    """Build LoRA+ optimizer parameter groups with ``lr_ratio * lr`` on ``lora_B``."""
    if lr <= 0 or not math.isfinite(lr) or lr_ratio <= 0 or not math.isfinite(lr_ratio):
        raise ValueError("lr and lr_ratio must be positive and finite")
    b_ids = {
        id(module.lora_B)
        for module in model.modules()
        if isinstance(module, LoRALinear) and module.lora_B.requires_grad
    }
    base_params: list[nn.Parameter] = []
    b_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if id(param) in b_ids or name == "lora_B" or name.endswith(".lora_B"):
            b_params.append(param)
        else:
            base_params.append(param)
    groups: list[dict[str, Any]] = []
    if base_params:
        groups.append({"params": base_params, "lr": float(lr)})
    if b_params:
        groups.append({"params": b_params, "lr": float(lr) * float(lr_ratio)})
    if not groups:
        raise ValueError("No trainable parameters found in model")
    return groups


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    if values.shape != mask.shape:
        raise ValueError("mask must match token dimensions")
    weights = mask.to(device=values.device, dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1)


def _log_probs(student_logits: Tensor, teacher_logits: Tensor) -> tuple[Tensor, Tensor]:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must be position/vocabulary aligned")
    return student_logits.float().log_softmax(-1), teacher_logits.detach().float().log_softmax(-1)


def opd_loss(student_logits: Tensor, teacher_logits: Tensor, mask: Tensor) -> Tensor:
    """Reverse KL KL(student || teacher), on caller-supplied student rollouts."""
    student, teacher = _log_probs(student_logits, teacher_logits)
    return _masked_mean((student.exp() * (student - teacher)).sum(-1), mask)


def topk_sparse_kd_loss(student_logits: Tensor, teacher_logits: Tensor,
                       mask: Tensor, k: int = 8, temperature: float = 1.0) -> Tensor:
    """Forward KL over teacher top-k categories plus a probability-mass tail bin."""
    if temperature <= 0 or not 1 <= k <= student_logits.shape[-1]:
        raise ValueError("temperature must be positive and k within vocabulary")
    student, teacher = _log_probs(student_logits / temperature, teacher_logits / temperature)
    tp, indices = teacher.exp().topk(k, dim=-1)
    sp = student.exp().gather(-1, indices)
    if k < student.shape[-1]:
        tp = torch.cat((tp, (1 - tp.sum(-1, keepdim=True)).clamp_min(0)), -1)
        sp = torch.cat((sp, (1 - sp.sum(-1, keepdim=True)).clamp_min(0)), -1)
    per_token = (tp * (tp.clamp_min(1e-12).log() - sp.clamp_min(1e-12).log())).sum(-1)
    return temperature ** 2 * _masked_mean(per_token, mask)


def dft_loss(logits: Tensor, targets: Tensor, mask: Tensor | None = None) -> Tensor:
    """Dynamic Fine-Tuning: detached target probability times token NLL."""
    valid = targets.ne(-100)
    if mask is not None:
        valid = valid & mask.bool()
    nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                          targets.reshape(-1), reduction="none", ignore_index=-100).reshape_as(targets)
    return _masked_mean(nll * (-nll).exp().detach(), valid)


def context_distillation_loss(student_logits: Tensor, teacher_logits: Tensor,
                              mask: Tensor, temperature: float = 1.0) -> Tensor:
    """Forward KL; teacher sees context, student does not, response tokens align."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    student, teacher = _log_probs(student_logits / temperature, teacher_logits / temperature)
    return temperature ** 2 * _masked_mean((teacher.exp() * (teacher - student)).sum(-1), mask)


def merge_models(state_dicts: Sequence[Mapping[str, Tensor]], weights=None,
                 method: str = "wsm", *, base_state_dict: Mapping[str, Tensor] | None = None,
                 density: float = 0.2, seed: int = 42) -> dict[str, Tensor]:
    """Merge compatible tensors without mutation; nonfloating buffers must agree.

    TIES trims each task vector, elects coordinate signs, then averages agreeing
    updates. DARE drops/rescales task-vector entries before weighted summation.
    SLERP accepts exactly two models and uses one angle across all float tensors.
    """
    if not state_dicts or method not in {"wsm", "ties", "dare", "slerp"}:
        raise ValueError("Need state dictionaries and a supported merge method")
    if not 0 < density <= 1:
        raise ValueError("density must be in (0, 1]")
    keys = list(state_dicts[0])
    if any(set(s) != set(keys) for s in state_dicts):
        raise ValueError("State dictionaries must have identical keys")
    if base_state_dict is not None and set(base_state_dict) != set(keys):
        raise ValueError("Base keys must match")
    n = len(state_dicts)
    w = torch.as_tensor([1 / n] * n if weights is None else weights, dtype=torch.float64)
    if w.shape != (n,) or not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be finite, nonnegative, and have positive sum")
    w = w / w.sum()
    if method == "slerp" and n != 2:
        raise ValueError("SLERP requires two models")
    result = {}
    floats, lengths = [], []
    for key in keys:
        first = state_dicts[0][key]
        if first.is_complex():
            raise ValueError("Complex state tensors are unsupported")
        if any(s[key].shape != first.shape or s[key].dtype != first.dtype for s in state_dicts):
            raise ValueError(f"Incompatible tensor: {key}")
        if base_state_dict is not None and base_state_dict[key].shape != first.shape:
            raise ValueError(f"Incompatible base tensor: {key}")
        if not first.is_floating_point():
            if any(not torch.equal(first.cpu(), s[key].cpu()) for s in state_dicts[1:]):
                raise ValueError(f"Nonfloating buffers differ: {key}")
            result[key] = first.clone()
        else:
            floats.append(key)
            lengths.append(first.numel())
    if not floats:
        return result
    vectors = torch.stack([torch.cat([s[key].detach().cpu().double().flatten() for key in floats])
                           for s in state_dicts])
    base = (torch.cat([base_state_dict[key].detach().cpu().double().flatten() for key in floats])
            if base_state_dict is not None else torch.zeros_like(vectors[0]))
    if method == "wsm":
        merged = (vectors * w[:, None]).sum(0)
    elif method == "slerp":
        a, b = vectors
        cosine = (a @ b) / (a.norm() * b.norm()).clamp_min(1e-30)
        cosine = cosine.clamp(-1, 1)
        if cosine.abs() > 0.9995 or a.norm() == 0 or b.norm() == 0:
            merged = w[0] * a + w[1] * b
        else:
            theta = cosine.acos()
            merged = (torch.sin(w[0] * theta) * a + torch.sin(w[1] * theta) * b) / theta.sin()
    else:
        deltas = vectors - base
        if method == "dare":
            generator = torch.Generator().manual_seed(seed)
            keep = torch.rand(deltas.shape, generator=generator) < density
            merged = base + (deltas * keep / density * w[:, None]).sum(0)
        else:
            count = max(1, math.ceil(density * deltas.shape[1]))
            indices = deltas.abs().topk(count, dim=1).indices
            trimmed = torch.zeros_like(deltas).scatter(1, indices, deltas.gather(1, indices))
            elected = (trimmed * w[:, None]).sum(0).sign()
            agree = (trimmed.sign() == elected) & trimmed.ne(0)
            denominator = (agree * w[:, None]).sum(0)
            merged = base + (trimmed * agree * w[:, None]).sum(0) / denominator.clamp_min(1e-30)
    offset = 0
    for key, length in zip(floats, lengths):
        source = state_dicts[0][key]
        result[key] = merged[offset:offset + length].reshape(source.shape).to(source).clone()
        offset += length
    return {key: result[key] for key in keys}


def upcycle_layers(model: nn.Module, repeat_factor: int = 2) -> nn.Module:
    """Return an independent deeper ModularLM by repeating each block in order.

    Supports plain residual, unlooped models; depth-dependent residual and shared
    cross-layer KV schemes require explicit conversion and are rejected.
    Preserves ``moe_shared_pool`` sharing across upcycled MoE blocks.
    """
    from ..models.lm import ModularLM
    from ..models.macro.looped import LoopController
    from ..models.macro.memory import PLEStemMemory
    from ..models.macro.moe import MoEFFN

    if not isinstance(model, ModularLM) or isinstance(repeat_factor, bool) or not isinstance(repeat_factor, int) or repeat_factor < 1:
        raise ValueError("Expected ModularLM and positive integer repeat_factor")
    config = model.config
    has_shared_kv = (
        getattr(config, "kv_share_mode", "none") != "none"
        or getattr(config, "kv_share_tail_layers", 0) > 0
        or bool(getattr(config, "kv_equal", False))
        or bool(getattr(config, "kv_equal_global_only", False))
        or bool(getattr(config, "kv_mirror", False))
        or any(m in {"yoco", "yoco_pp", "hysparse2", "kv_mirror"} for m in config.resolved_layer_mixers())
    )
    if config.loop_mode != "none" or config.residual not in {"prenorm", "postnorm", "perinorm"} or has_shared_kv:
        raise ValueError("Upcycling supports unlooped plain residual models without shared KV")
    result = copy.deepcopy(model)
    mixers = tuple(m for m in config.resolved_layer_mixers() for _ in range(repeat_factor))
    pes = config.resolved_layer_pes()
    if len(set(pes)) != 1:
        raise ValueError("Upcycling mixed positional encodings requires an explicit layer mapping")
    result.config = config.with_updates(
        n_layers=config.n_layers * repeat_factor,
        layer_mixers=mixers,
        hybrid_global_every=0,
        pe=pes[0],
        moe_dense_prefix_layers=config.moe_dense_prefix_layers * repeat_factor,
    )
    result.config.validate()
    if isinstance(getattr(result, "memory", None), PLEStemMemory):
        result.memory.projections = nn.ModuleList(
            copy.deepcopy(proj) for proj in model.memory.projections for _ in range(repeat_factor)
        )
    shared_pool_src = None
    shared_pool_dst = None
    if config.moe_shared_pool:
        first_moe = next((b.ffn for b in model.blocks if isinstance(b.ffn, MoEFFN)), None)
        if first_moe is not None:
            shared_pool_src = first_moe.experts
            shared_pool_dst = copy.deepcopy(shared_pool_src)
    blocks = []
    for block in model.blocks:
        for _ in range(repeat_factor):
            memo = {id(shared_pool_src): shared_pool_dst} if shared_pool_src is not None else {}
            blocks.append(copy.deepcopy(block, memo))
    result.blocks = nn.ModuleList(blocks)
    for index, block in enumerate(result.blocks):
        for module in block.modules():
            if hasattr(module, "config"):
                module.config = result.config
            if hasattr(module, "layer_idx"):
                module.layer_idx = index
    result.loop = LoopController(result.config).to(next(result.parameters()).device)
    return result


class NoRALinear(LoRALinear):
    """Column-normalized down-projection (arXiv:2608.31036), or NoRA-init."""
    def __init__(self, base_linear: nn.Linear, rank: int = 4, alpha: float = 8.0,
                 init_only: bool = False, rslora: bool = False):
        super().__init__(base_linear, rank, alpha, rslora=rslora)
        self.init_only = bool(init_only)
        with torch.no_grad():
            self.lora_A.copy_(F.normalize(self.lora_A.float(), dim=0).to(self.lora_A))

    @property
    def weight(self) -> Tensor:
        down = self.lora_A if self.init_only else F.normalize(self.lora_A.float(), dim=0).to(self.lora_A)
        return self.base.weight + self.scaling * (self.lora_B @ down)


def inject_nora(model: nn.Module, target_substrings=("q_proj", "v_proj"),
                rank: int = 4, alpha: float = 8.0, init_only: bool = False,
                rslora: bool = False) -> nn.Module:
    """Freeze the base and replace matching linears with NoRA adapters in place."""
    matches = [(name, module) for name, module in model.named_modules()
               if isinstance(module, nn.Linear) and any(s in name for s in target_substrings)]
    if not matches:
        raise ValueError('No linear layers match target_substrings')
    if rank < 1:
        raise ValueError('rank must be positive')
    model.requires_grad_(False)
    for name, module in matches:
        parent_name, _, child = name.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, NoRALinear(module, rank, alpha, init_only, rslora=rslora))
    return model


def scheduled_kl_distill_loss(student_logits: Tensor, teacher_logits: Tensor,
                              mask: Tensor, lam: float = 0.5) -> Tensor:
    """Interpolate forward KL (lam=0) to reverse KL (lam=1)."""
    if not 0 <= lam <= 1:
        raise ValueError('lam must be in [0, 1]')
    student, teacher = _log_probs(student_logits, teacher_logits)
    forward = (teacher.exp()*(teacher-student)).sum(-1)
    reverse = (student.exp()*(student-teacher)).sum(-1)
    return _masked_mean((1-lam)*forward + lam*reverse, mask)


def entmax_loss(logits: Tensor, targets: Tensor, alpha: float = 1.5) -> Tensor:
    """Mean alpha-entmax Fenchel-Young loss, with a converged bisection solve.

    Supports 1 <= alpha <= 2 and -100 ignored labels. The envelope gradient
    is p_entmax - one_hot(target), including outside the sparse support.
    """
    if not 1 <= alpha <= 2 or targets.shape != logits.shape[:-1] or logits.shape[-1] < 1:
        raise ValueError('Expected aligned targets and 1 <= alpha <= 2')
    z = logits.float()
    valid = targets.ne(-100)
    if alpha == 1:
        nll = F.cross_entropy(z.reshape(-1, z.shape[-1]), targets.reshape(-1),
                              ignore_index=-100, reduction='none').reshape_as(targets)
        return _masked_mean(nll, valid)
    with torch.no_grad():
        # Translation invariance avoids loss of precision for large logits.
        x = (alpha-1)*(z-z.amax(-1, keepdim=True))
        lower = x.amax(-1, keepdim=True)-1
        upper = x.amax(-1, keepdim=True)
        for _ in range(64):
            tau = (lower+upper)/2
            mass = (x-tau).clamp_min(0).pow(1/(alpha-1)).sum(-1, keepdim=True)
            lower = torch.where(mass > 1, tau, lower)
            upper = torch.where(mass > 1, upper, tau)
        probs = (x-(lower+upper)/2).clamp_min(0).pow(1/(alpha-1))
        probs = probs/probs.sum(-1, keepdim=True)
        entropy = (1-probs.pow(alpha).sum(-1))/(alpha*(alpha-1))
    safe_targets = targets.masked_fill(~valid, 0)
    centered = z-z.amax(-1, keepdim=True).detach()
    values = (probs*centered).sum(-1) + entropy - centered.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    return _masked_mean(values, valid)


def sampled_opd_advantage_loss(
    logp_student: Tensor,
    logp_teacher: Tensor,
    mask: Tensor | None = None,
    logp_old: Tensor | None = None,
    clip_eps: float = 0.2,
    outcome_adv: Tensor | None = None,
    kd_coef: float = 1.0,
) -> Tensor:
    """Sampled-token on-policy distillation surrogate with optional PPO clipping and outcome advantage."""
    if logp_student.shape != logp_teacher.shape:
        raise ValueError("logp_student and logp_teacher must have identical shapes")
    if logp_old is not None and logp_old.shape != logp_student.shape:
        raise ValueError("logp_old must match logp_student shape")
    if clip_eps < 0 or not math.isfinite(clip_eps) or kd_coef < 0 or not math.isfinite(kd_coef):
        raise ValueError("clip_eps and kd_coef must be finite and nonnegative")
    valid = torch.ones_like(logp_student, dtype=torch.bool) if mask is None else mask.bool()
    if valid.shape != logp_student.shape:
        raise ValueError("mask must match logp_student shape")
    cur = torch.where(valid, logp_student.float(), 0.0)
    teacher = torch.where(valid, logp_teacher.detach().float(), 0.0)
    old = cur.detach() if logp_old is None else torch.where(valid, logp_old.detach().float(), 0.0)
    adv = kd_coef * (teacher - old)
    if outcome_adv is not None:
        oa = outcome_adv.detach().float()
        if oa.ndim == cur.ndim - 1 and oa.shape == cur.shape[:-1]:
            oa = oa.unsqueeze(-1)
        elif oa.shape != cur.shape:
            raise ValueError("outcome_adv must match logp_student or its leading sequence shape")
        adv = adv + oa
    ratio = (cur - old).clamp(-60, 60).exp()
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv)
    return -_masked_mean(surrogate, valid)


def generalized_jsd_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    mask: Tensor | None = None,
    beta: float = 0.5,
    temperature: float = 1.0,
) -> Tensor:
    """Generalized Jensen-Shannon divergence (GKD) between teacher and student logits."""
    if not 0.0 <= beta <= 1.0 or not math.isfinite(beta):
        raise ValueError("beta must be in [0, 1]")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    student, teacher = _log_probs(student_logits / temperature, teacher_logits / temperature)
    if beta == 0.0:
        per_token = (teacher.exp() * (teacher - student)).sum(-1)
    elif beta == 1.0:
        per_token = (student.exp() * (student - teacher)).sum(-1)
    else:
        mix_log = torch.logaddexp(student + math.log(1.0 - beta), teacher + math.log(beta))
        kl_teacher = (teacher.exp() * (teacher - mix_log)).sum(-1)
        kl_student = (student.exp() * (student - mix_log)).sum(-1)
        per_token = beta * kl_teacher + (1.0 - beta) * kl_student
    active = torch.ones_like(per_token) if mask is None else mask
    return (temperature ** 2) * _masked_mean(per_token, active)


def tail_sft_loss(
    logits: Tensor,
    targets: Tensor,
    mask: Tensor | None = None,
    prob_threshold: float = 0.5,
) -> Tensor:
    """Tail-token SFT loss focusing cross-entropy on tokens with ``p(target) < prob_threshold``."""
    if targets.shape != logits.shape[:-1]:
        raise ValueError("targets must match logits leading dimensions")
    if not 0.0 <= prob_threshold <= 1.0 or not math.isfinite(prob_threshold):
        raise ValueError("prob_threshold must be in [0, 1]")
    valid = targets.ne(-100)
    if mask is not None:
        if mask.shape != targets.shape:
            raise ValueError("mask must match targets shape")
        valid = valid & mask.bool()
    nll = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).reshape_as(targets)
    target_prob = (-nll).exp().detach()
    tail_valid = valid & (target_prob < prob_threshold)
    return _masked_mean(nll, tail_valid)
