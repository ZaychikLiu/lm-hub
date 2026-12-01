"""CPU/MPS-safe optimizers and role-aware routing for LM Hub."""
from __future__ import annotations

from collections.abc import Iterable
import contextlib
import math
from typing import Any

import torch
from torch import Tensor, nn

# Algorithm 1, https://arxiv.org/html/2505.16932v2 . The input safety
# margin and the per-polynomial margin are both intentional.
_POLAR_COEFFICIENTS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)


def newton_schulz_5(G: Tensor, steps: int = 5, mode: str = "polar_express", eps: float = 1e-7) -> Tensor:
    """Return a FP32 approximate polar factor, using the smaller Gram matrix."""
    if G.ndim < 2 or steps < 0 or eps <= 0:
        raise ValueError("Expected a matrix, nonnegative steps, and positive eps")
    if mode not in ("quintic", "polar_express"):
        raise ValueError(f"Unknown NS mode: {mode}")
    with torch.autocast(device_type=G.device.type, enabled=False):
        X = G.float()
        transposed = X.shape[-2] > X.shape[-1]
        if transposed:
            X = X.mT
        X = X / (1.01 * X.norm(dim=(-2, -1), keepdim=True) + eps)
        for i in range(steps):
            if mode == "quintic":
                a, b, c = 3.4445, -4.7750, 2.0315
            else:
                j = min(i, len(_POLAR_COEFFICIENTS) - 1)
                a, b, c = _POLAR_COEFFICIENTS[j]
                if j < len(_POLAR_COEFFICIENTS) - 1:
                    a, b, c = a / 1.01, b / 1.01**3, c / 1.01**5
            gram = X @ X.mT
            X = a * X + (b * gram + c * (gram @ gram)) @ X
        return X.mT if transposed else X


def polar_express_msign(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Compute approximate matrix sign via Polar Express minimax polynomials."""
    return newton_schulz_5(G, steps=steps, mode="polar_express", eps=eps)


class _FP32StateOptimizer(torch.optim.Optimizer):
    """Optimizer base preserving FP32 floating state tensors across load_state_dict."""

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        raw_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        preserved_by_param: list[tuple[Tensor, dict[Any, tuple[Tensor | float, torch.dtype]]]] = []
        for live_group, saved_group in zip(self.param_groups, saved_groups):
            for p, pid in zip(live_group["params"], saved_group.get("params", ())):
                entry = raw_state.get(pid)
                if not isinstance(entry, dict):
                    continue
                float_entries: dict[Any, tuple[Tensor | float, torch.dtype]] = {}
                for key, val in entry.items():
                    if isinstance(val, Tensor) and val.is_floating_point():
                        target_dtype = torch.float32 if val.dtype in (torch.float16, torch.bfloat16) else val.dtype
                        float_entries[key] = (val.detach().clone(), target_dtype)
                    elif key == "radius" and isinstance(val, (int, float)) and not isinstance(val, bool):
                        float_entries[key] = (float(val), torch.float32)
                if float_entries:
                    preserved_by_param.append((p, float_entries))
        super().load_state_dict(state_dict)
        for p, float_entries in preserved_by_param:
            live_entry = self.state[p]
            for key, (val, target_dtype) in float_entries.items():
                if key not in live_entry:
                    continue
                live_val = live_entry[key]
                if isinstance(val, Tensor):
                    if isinstance(live_val, Tensor):
                        target_device = p.device if key == "radius" else live_val.device
                        if type(live_val) is type(val):
                            live_entry[key] = val.to(device=target_device, dtype=target_dtype)
                        elif hasattr(live_val, "device_mesh"):
                            from torch.distributed.tensor import distribute_tensor
                            local = val.to(device=live_val.device, dtype=target_dtype)
                            live_entry[key] = distribute_tensor(local, live_val.device_mesh, live_val.placements)
                        else:
                            live_entry[key] = val.to(device=p.device, dtype=target_dtype)
                elif key == "radius":
                    live_entry[key] = torch.as_tensor(val, device=p.device, dtype=torch.float32)


class Muon(_FP32StateOptimizer):
    """Momentum polar updates; optional NorMuon row-wise second moments."""
    def __init__(self, params: Iterable, lr: float = 1e-3, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, ns_mode: str = "polar_express",
                 scale_mode: str = "moonlight", weight_decay: float = 0.01,
                 row_norm: bool = False, row_beta: float = 0.95, eps: float = 1e-8,
                 cautious: bool = False):
        if lr < 0 or weight_decay < 0 or not 0 <= momentum < 1 or not 0 <= row_beta < 1:
            raise ValueError("Invalid learning rate, decay, or momentum")
        if ns_steps < 1 or eps <= 0 or ns_mode not in ("quintic", "polar_express"):
            raise ValueError("Invalid Newton-Schulz settings")
        if scale_mode not in ("moonlight", "spectral_mup"):
            raise ValueError(f"Unknown scale_mode: {scale_mode}")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, ns_mode=ns_mode, scale_mode=scale_mode,
            weight_decay=weight_decay, row_norm=row_norm, row_beta=row_beta, eps=eps, cautious=cautious))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.ndim < 2 or p.grad.is_sparse:
                    raise ValueError("Muon requires dense matrix gradients")
                g = p.grad.float()
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                state["momentum_buffer"] = state["momentum_buffer"].float()
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - group["momentum"])
                direction = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                shape = direction.shape
                direction = direction.reshape(shape[0], -1)
                update = newton_schulz_5(direction, group["ns_steps"], group["ns_mode"])
                if group["row_norm"]:
                    row_ms = update.square().mean(dim=-1, keepdim=True)
                    if "row_second_moment" not in state:
                        state["row_second_moment"] = torch.zeros_like(row_ms)
                        state["row_step"] = 0
                    state["row_step"] += 1
                    state["row_second_moment"] = state["row_second_moment"].float()
                    second = state["row_second_moment"]
                    second.lerp_(row_ms, 1 - group["row_beta"])
                    target_norm = update.norm()
                    update = update / (second / (1 - group["row_beta"]**state["row_step"])).sqrt().clamp_min(group["eps"])
                    update *= target_norm / update.norm().clamp_min(group["eps"])
                if group["cautious"]:
                    mask = (update * g.reshape_as(update) > 0).to(update.dtype)
                    mask *= mask.numel() / mask.sum().clamp_min(1)
                    update = update * mask
                m, n = update.shape
                scale = 0.2 * math.sqrt(max(m, n)) if group["scale_mode"] == "moonlight" else math.sqrt(max(1.0, m / n))
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update.reshape(shape).to(p.dtype), alpha=-group["lr"] * scale)
        return loss


# Six-map cascade from https://github.com/KellerJordan/modded-nanogpt/pull/360 .
_ANVIL_MAPS = (
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
)
ANVIL_MAPS = _ANVIL_MAPS


class Anvil(_FP32StateOptimizer):
    """Portable FP32 twin-rail cascade with slow-rail cautious decay.

    The slow rail accumulates from the first update; its blend engages at
    ``engage_step``. Defaults use the requested short warmup, not the PR schedule.
    """
    def __init__(self, params, lr=1e-3, weight_decay=0.01, fast_beta=0.85,
                 slow_beta=0.98, fast_weight=0.4385, engage_step=10,
                 momentum=0.95, nesterov=True, frobenius_margin=1.05,
                 scale_mode="moonlight", eps=1e-8):
        if (not all(math.isfinite(x) for x in (lr, weight_decay, eps, frobenius_margin))
                or lr < 0 or weight_decay < 0 or eps <= 0 or frobenius_margin < 1
                or not all(0 <= b < 1 for b in (fast_beta, slow_beta, momentum))
                or not 0 <= fast_weight <= 1 or not isinstance(engage_step, int)
                or engage_step < 0 or scale_mode not in {"moonlight", "spectral_mup"}):
            raise ValueError("Invalid Anvil settings")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, fast_beta=fast_beta,
            slow_beta=slow_beta, fast_weight=fast_weight, engage_step=engage_step,
            momentum=momentum, nesterov=nesterov, frobenius_margin=frobenius_margin,
            scale_mode=scale_mode, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.ndim != 2 or p.grad.is_sparse:
                    raise ValueError("Anvil requires dense matrix gradients")
                with torch.autocast(device_type=p.device.type, enabled=False):
                    g, state = p.grad.float(), self.state[p]
                    state['step'] = state.get('step', 0) + 1
                    for key, beta in (('fast', group['fast_beta']), ('slow', group['slow_beta'])):
                        state[key] = state.get(key, torch.zeros_like(g)).float()
                        state[key].lerp_(g, 1 - beta)
                    weight = group['fast_weight'] if state['step'] >= group['engage_step'] else 1.0
                    velocity = weight * state['fast'] + (1 - weight) * state['slow']
                    x = g.lerp(velocity, group['momentum']) if group['nesterov'] else velocity
                    transposed = x.shape[0] > x.shape[1]
                    x = x.T if transposed else x
                    x = x / (group['frobenius_margin'] * x.norm() + group['eps'])
                    for a, b, c in _ANVIL_MAPS:
                        gram = x @ x.T
                        x = a * x + (b * gram + c * (gram @ gram)) @ x
                    update = x.T if transposed else x
                    m, n = p.shape
                    scale = 0.2 * math.sqrt(max(m, n)) if group['scale_mode'] == 'moonlight' else math.sqrt(max(1., m / n))
                    # Decay only weights whose sign agrees with slow momentum.
                    decay = p.float() * (p.float() * state['slow'] > 0)
                    p.add_(decay.to(p.dtype), alpha=-group['lr'] * group['weight_decay'])
                    p.add_(update.to(p.dtype), alpha=-group['lr'] * scale)
        return loss


def _scqr(A: Tensor, eps: float = 1e-7) -> Tensor:
    """FP32 shifted Cholesky QR, with reduced QR for unstable Gram matrices."""
    if A.ndim != 2 or min(A.shape) == 0 or A.shape[0] < A.shape[1] or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected nonempty tall matrix and positive eps")
    with torch.autocast(device_type=A.device.type, enabled=False):
        a = A.float()
        # Fake/meta execution has no data on which to select a numerical fallback.
        from torch._subclasses.fake_tensor import is_fake
        if is_fake(a) or a.device.type == 'meta':
            return torch.linalg.qr(a, mode='reduced').Q
        if not torch.isfinite(a).all():
            raise ValueError("Cholesky QR requires finite input")
        a = a / a.norm().clamp_min(torch.finfo(a.dtype).tiny)
        eye = torch.eye(a.shape[1], device=a.device, dtype=a.dtype)
        gram = a.T @ a
        shift = eps * gram.diagonal().mean().clamp_min(torch.finfo(a.dtype).eps)
        lower, info = torch.linalg.cholesky_ex(gram + shift * eye)
        if info == 0:
            q = torch.linalg.solve_triangular(lower, a.T, upper=False).T
            if torch.isfinite(q).all() and (q.T @ q - eye).abs().max() <= 1e-4:
                return q
        q, r = torch.linalg.qr(a, mode='reduced')
        return q * torch.where(r.diagonal() < 0, -1., 1.)


class StreamingMuon(_FP32StateOptimizer):
    """Cached FP32 subspace iteration and QR polar approximation.

    Full rank is the default; a truncated subspace is an approximation, not
    an exact SVD polar factor. Zero momentum produces no matrix update.
    """
    def __init__(self, params, lr=1e-3, weight_decay=0.01, momentum=0.95,
                 nesterov=True, subspace_rank=None, scale_mode="moonlight", eps=1e-7):
        if (not all(math.isfinite(x) for x in (lr, weight_decay, eps))
                or lr < 0 or weight_decay < 0 or eps <= 0 or not 0 <= momentum < 1
                or (subspace_rank is not None and (not isinstance(subspace_rank, int) or subspace_rank < 1))
                or scale_mode not in {"moonlight", "spectral_mup"}):
            raise ValueError("Invalid StreamingMuon settings")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
            nesterov=nesterov, subspace_rank=subspace_rank, scale_mode=scale_mode, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.ndim != 2 or p.grad.is_sparse:
                    raise ValueError("StreamingMuon requires dense matrix gradients")
                with torch.autocast(device_type=p.device.type, enabled=False):
                    g, state = p.grad.float(), self.state[p]
                    state['momentum_buffer'] = state.get('momentum_buffer', torch.zeros_like(g)).float()
                    buf = state['momentum_buffer']
                    buf.lerp_(g, 1 - group['momentum'])
                    x = g.lerp(buf, group['momentum']) if group['nesterov'] else buf
                    transposed = x.shape[0] < x.shape[1]
                    x = x.T if transposed else x
                    x = x / x.norm().clamp_min(torch.finfo(x.dtype).tiny)
                    rank = max(1, min(group['subspace_rank'] or min(x.shape), *x.shape))
                    v = state.get('V')
                    if v is None:
                        v = torch.linalg.qr(torch.randn(x.shape[1], rank, device=x.device,
                                                       dtype=x.dtype), mode='reduced').Q
                    c = _scqr(x @ v.float(), group['eps'])
                    v = _scqr(x.T @ c, group['eps'])
                    state['V'] = v
                    projected = x @ v
                    u = _scqr(projected, group['eps'])
                    # QR completes null columns arbitrarily: never update on them.
                    active = (u * projected).sum(dim=0).abs() > group['eps']
                    update = (u * active) @ v.T
                    update = update.T if transposed else update
                    m, n = p.shape
                    scale = .2 * math.sqrt(max(m, n)) if group['scale_mode'] == 'moonlight' else math.sqrt(max(1., m / n))
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                    p.add_(update.to(p.dtype), alpha=-group['lr'] * scale)
        return loss


class CautiousMuon(Muon):
    """Mask polar momentum by gradient agreement, with exact active-count scaling."""
    def __init__(self, params, **kwargs):
        super().__init__(params, cautious=True, **kwargs)


class CautiousAdamW(_FP32StateOptimizer):
    """AdamW with sign-consistent momentum masking and optional masked decay."""
    def __init__(self, params: Iterable, lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01,
                 cautious_weight_decay: bool = False):
        if lr < 0 or eps <= 0 or weight_decay < 0 or not all(0 <= b < 1 for b in betas):
            raise ValueError("Invalid AdamW hyperparameters")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                    cautious_weight_decay=cautious_weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("CautiousAdamW does not support sparse gradients")
                g = p.grad.float()
                state = self.state[p]
                if not state:
                    state.update(step=0, exp_avg=torch.zeros_like(g), exp_avg_sq=torch.zeros_like(g))
                state["step"] += 1
                state["exp_avg"] = state["exp_avg"].float()
                state["exp_avg_sq"] = state["exp_avg_sq"].float()
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.lerp_(g, 1 - b1)
                v.lerp_(g.square(), 1 - b2)
                mask = (m * g > 0).float()
                mask /= mask.mean() + 1e-6
                update = (m / (1 - b1**state["step"])) / ((v / (1 - b2**state["step"])).sqrt() + group["eps"])
                if group["cautious_weight_decay"]:
                    decay_mask = (p.float() * g > 0).float()
                    p.add_((p.float() * decay_mask).to(p.dtype), alpha=-group["lr"] * group["weight_decay"])
                else:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_((update * mask).to(p.dtype), alpha=-group["lr"])
        return loss


class HyperballOptimizer(_FP32StateOptimizer):
    """Polar/normalized steps projected to each parameter's initial Frobenius sphere."""
    def __init__(self, params: Iterable, lr: float = 1e-3, momentum: float = 0.95,
                 ns_steps: int = 5, ns_mode: str = "polar_express", weight_decay: float = 0.0,
                 eps: float = 1e-8):
        if weight_decay != 0:
            raise ValueError("HyperballOptimizer requires zero weight decay")
        if lr < 0 or not 0 <= momentum < 1 or eps <= 0 or ns_steps < 1:
            raise ValueError("Invalid Hyperball hyperparameters")
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps,
                                    ns_mode=ns_mode, weight_decay=0.0, eps=eps))
        for group in self.param_groups:
            if group["weight_decay"] != 0:
                raise ValueError("HyperballOptimizer requires zero weight decay in every group")
            for p in group["params"]:
                self.state[p]["radius"] = p.detach().float().norm()

    def add_param_group(self, param_group: dict):
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        if group["weight_decay"] != 0:
            raise ValueError("HyperballOptimizer requires zero weight decay in every group")
        for p in group["params"]:
            if "radius" not in self.state[p]:
                self.state[p]["radius"] = p.detach().float().norm()

    @torch.no_grad()
    def refresh_radii(self) -> None:
        """Recompute stored FP32 sphere radii from current parameter weights."""
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p]["radius"] = p.detach().float().norm()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("HyperballOptimizer requires dense gradients")
                state = self.state[p]
                if "radius" not in state:
                    state["radius"] = p.detach().float().norm()
                else:
                    state["radius"] = torch.as_tensor(state["radius"], device=p.device, dtype=torch.float32)
                radius = state["radius"]
                with torch.autocast(device_type=p.device.type, enabled=False):
                    g = p.grad.float()
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    state["momentum_buffer"] = state["momentum_buffer"].float()
                    state["momentum_buffer"].lerp_(g, 1 - group["momentum"])
                    update = state["momentum_buffer"]
                    if p.ndim >= 2:
                        update = newton_schulz_5(update.reshape(p.shape[0], -1), group["ns_steps"], group["ns_mode"]).reshape_as(p)
                    candidate = _hyperball_step(p.float(), update, radius, group["lr"], group["eps"], per_slice=False)
                    p.copy_(candidate.to(p.dtype))
        return loss


def _unwrap_weight(module):
    """Return the underlying Parameter for a possibly parametrized module."""
    if module is None:
        return None
    param_list = getattr(getattr(module, "parametrizations", None), "weight", None)
    if param_list is not None and hasattr(param_list, "original"):
        return param_list.original
    return getattr(module, "weight", module)


def _sync_layer_peaks_ddp(
    peaks: dict[int, float], num_layers: int, device: torch.device,
) -> dict[int, float]:
    """Synchronize layer attention logit peaks across DDP ranks via all_reduce(MAX)."""
    nonfinite = any(not math.isfinite(float(v)) for v in peaks.values())
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1):
        if nonfinite:
            raise ValueError("Nonfinite attention logits cannot be corrected by clipping")
        return peaks
    vec = torch.zeros(num_layers + 1, dtype=torch.float64, device=device)
    for idx, val in peaks.items():
        if not math.isfinite(float(val)):
            vec[-1] = 1.0
        elif 0 <= idx < num_layers:
            vec[idx] = max(float(vec[idx].item()), float(val))
    if nonfinite:
        vec[-1] = 1.0
    torch.distributed.all_reduce(vec, op=torch.distributed.ReduceOp.MAX)
    if float(vec[-1].item()) > 0.0:
        raise ValueError("Nonfinite attention logits cannot be corrected by clipping")
    return {i: float(vec[i].item()) for i in range(num_layers) if float(vec[i].item()) > 0.0}


def _collect_qk_clip_pairs(module: nn.Module) -> list[tuple[Tensor, ...]]:
    """Collect Q/K weight tensors (and optional QK norms / MLA k_rope) for a mixer."""
    pairs: list[tuple[Tensor, ...]] = []
    for qname, kname in (("q_proj", "k_proj"), ("W_q", "W_k"), ("wq", "wk"), ("q_up", "k_up"), ("q_b_proj", "kv_b_proj")):
        q, k = getattr(module, qname, None), getattr(module, kname, None)
        qw, kw = _unwrap_weight(q), _unwrap_weight(k)
        if isinstance(qw, Tensor) and isinstance(kw, Tensor):
            targets = [qw, kw]
            if qname == "q_up":
                k_rope = getattr(module, "k_rope", None)
                if k_rope is not None:
                    krw = _unwrap_weight(k_rope)
                    if isinstance(krw, Tensor):
                        targets.append(krw)
            for norm_name in ("q_norm", "k_norm"):
                norm_mod = getattr(module, norm_name, None)
                if norm_mod is not None and not isinstance(norm_mod, nn.Identity):
                    nw = _unwrap_weight(norm_mod)
                    if not isinstance(nw, Tensor):
                        raise ValueError("Cannot apply QK-clip to parameter-free normalized Q/K projections")
                    targets.append(nw)
            pairs.append(tuple(targets))
            break
    return pairs


@torch.no_grad()
def apply_qk_clip(model: nn.Module, max_logits_by_layer: dict[int, float], tau: float = 100.0) -> int:
    """Scale separate Q/K projection weights once per layer exceeding tau."""
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    layers = getattr(model, "layers", getattr(model, "blocks", None))
    if layers is None:
        return 0
    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    synced_peaks = _sync_layer_peaks_ddp(max_logits_by_layer, len(layers), dev)
    clipped = 0
    for index, peak in synced_peaks.items():
        if peak <= tau or index < 0 or index >= len(layers):
            continue
        pairs: list[tuple[Tensor, ...]] = []
        for module in layers[index].modules():
            pairs.extend(_collect_qk_clip_pairs(module))
        seen = set()
        factor = math.sqrt(tau / float(peak))
        for targets in pairs:
            for weight in targets:
                if id(weight) not in seen:
                    weight.mul_(factor)
                    seen.add(id(weight))
        clipped += bool(seen)
    return clipped


def streaming_power_iter_msign(G: Tensor, steps: int = 8, rank=None) -> Tensor:
    """FP32 rank-one power iteration with deflation, approximating U @ V.T.

    This stateless reference to the streaming-power approach restarts its basis
    each call; it does not cache singular vectors across training steps. ``rank``
    truncates the polar factor. Accuracy depends on iteration count and gaps.
    """
    if G.ndim != 2 or min(G.shape) == 0 or steps < 1:
        raise ValueError("Expected a nonempty matrix and positive steps")
    r = min(G.shape) if rank is None else rank
    if not isinstance(r, int) or not 1 <= r <= min(G.shape):
        raise ValueError("rank must be between one and the smaller dimension")
    with torch.autocast(device_type=G.device.type, enabled=False):
        x = G.float()
        scale = x.norm()
        x = x / scale.clamp_min(torch.finfo(torch.float32).tiny)
        residual, result = x.clone(), torch.zeros_like(x)
        us, vs = [], []
        generator = torch.Generator(device='cpu').manual_seed(1729)
        for _ in range(r):
            v = torch.randn(x.shape[1], generator=generator).to(x.device)
            for _ in range(steps):
                if vs:
                    basis = torch.stack(vs, dim=1)
                    v = v - basis @ (basis.T @ v)
                v = v / v.norm().clamp_min(1e-12)
                u = residual @ v
                if us:
                    basis = torch.stack(us, dim=1)
                    u = u - basis @ (basis.T @ u)
                u = u / u.norm().clamp_min(1e-12)
                v = residual.T @ u
            v = v / v.norm().clamp_min(1e-12)
            u = residual @ v
            sigma = u.norm()
            if sigma <= 1e-7:
                break
            u = u / sigma
            result.add_(u[:, None] @ v[None, :])
            residual.sub_(sigma * (u[:, None] @ v[None, :]))
            us.append(u)
            vs.append(v)
        return result


@torch.no_grad()
def apply_mclip(model: nn.Module, tau: float = 10.0) -> int:
    """Clip Linear operator norms using rank-one power estimates (32 iterations).

    A power estimate is a lower bound: this is approximate clipping, not a
    certified spectral bound for adversarial spectra. Shared weights clip once.
    """
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    seen, count = set(), 0
    for module in model.modules():
        if not isinstance(module, nn.Linear):
            continue
        param = _unwrap_weight(module)
        if not isinstance(param, Tensor) or id(param) in seen:
            continue
        seen.add(id(param))
        w = param.float()
        if not torch.isfinite(w).all():
            raise ValueError("Cannot clip nonfinite weights")
        generator = torch.Generator(device='cpu').manual_seed(1729)
        v = torch.randn(w.shape[1], generator=generator).to(w.device)
        for _ in range(32):
            v = w.T @ (w @ v)
            v = v / v.norm().clamp_min(1e-30)
        sigma = (w @ v).norm()
        if sigma > tau:
            param.mul_(tau / sigma)
            count += 1
    return count


def _svd(x):
    # CPU fallback keeps reference algorithms usable on MPS lacking linalg SVD.
    source = x.cpu() if x.device.type == 'mps' else x
    return tuple(t.to(x.device) for t in torch.linalg.svd(source, full_matrices=False))


def _eigenbasis(x):
    source = x.cpu() if x.device.type == 'mps' else x
    return torch.linalg.eigh(source).eigenvectors.to(x.device)


class _ReferenceOptimizer(_FP32StateOptimizer):
    """Shared dense-gradient/FP32 state handling for portable reference updates."""
    def __init__(self, params, lr, weight_decay, **options):
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Invalid learning rate or weight decay")
        if 'betas' in options and (len(options['betas']) != 2 or not all(0 <= b < 1 for b in options['betas'])):
            raise ValueError("betas must be in [0, 1)")
        if options.get('eps', 1.) <= 0:
            raise ValueError("eps must be positive")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, **options))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("Dense gradients required")
                state = self.state[p]
                for key, value in state.items():
                    if isinstance(value, Tensor) and value.is_floating_point():
                        state[key] = value.float()
                state['step'] = state.get('step', 0) + 1
                with torch.autocast(device_type=p.device.type, enabled=False):
                    update = self._direction(p.grad.float(), state, group)
                    candidate = self._candidate(p.float(), update, state, group)
                    candidate = self._retract(candidate, state, group)
                    p.copy_(candidate.to(p.dtype))
        return loss

    def _candidate(self, w, update, state, group):
        if group.get('radial_brake', False):
            delta = -group['lr'] * (update + group['weight_decay'] * w)
            return w + apply_radial_brake(w, delta)
        return w * (1 - group['lr'] * group['weight_decay']) - group['lr'] * update

    def _retract(self, candidate, state, group):
        return candidate


def _adam_direction(g, state, group):
    b1, b2 = group['betas']
    m = state.setdefault('exp_avg', torch.zeros_like(g))
    v = state.setdefault('exp_avg_sq', torch.zeros_like(g))
    m.lerp_(g, 1 - b1)
    v.lerp_(g.square(), 1 - b2)
    return (m / (1 - b1 ** state['step'])) / ((v / (1 - b2 ** state['step'])).sqrt() + group['eps'])


class AdEMAMix(_ReferenceOptimizer):
    """Fast bias-corrected EMA plus an uncorrected slow EMA and Adam variance.

    T_alpha linearly warms the slow EMA contribution from zero to alpha.
    The slow EMA deliberately has no bias correction.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999, 0.9999),
                 alpha=5.0, T_alpha=0, eps=1e-8, weight_decay=0.01, beta3=None):
        if len(betas) not in (2, 3):
            raise ValueError("AdEMAMix expects two or three betas")
        slow_beta = beta3 if beta3 is not None else (betas[2] if len(betas) == 3 else 0.9999)
        if not 0 <= slow_beta < 1 or not math.isfinite(alpha) or alpha < 0 or T_alpha < 0:
            raise ValueError("Invalid slow EMA or alpha schedule")
        super().__init__(params, lr, weight_decay, betas=tuple(betas[:2]), beta3=slow_beta,
                         alpha=alpha, T_alpha=T_alpha, eps=eps)

    def _direction(self, g, state, group):
        b1, b2 = group['betas']
        fast = state.setdefault('exp_avg', torch.zeros_like(g))
        slow = state.setdefault('exp_avg_slow', torch.zeros_like(g))
        second = state.setdefault('exp_avg_sq', torch.zeros_like(g))
        fast.lerp_(g, 1 - b1)
        slow.lerp_(g, 1 - group['beta3'])
        second.lerp_(g.square(), 1 - b2)
        step = state['step']
        alpha = group['alpha'] * min(1., step / max(1, group['T_alpha']))
        return (fast / (1 - b1 ** step) + alpha * slow) / (
            (second / (1 - b2 ** step)).sqrt() + group['eps'])


class Lion(_ReferenceOptimizer):
    """Sign momentum optimizer; role routing is supplied by build_optimizer."""
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.01):
        super().__init__(params, lr, weight_decay, betas=betas)

    def _direction(self, g, state, group):
        m = state.setdefault('exp_avg', torch.zeros_like(g))
        update = m.lerp(g, 1 - group['betas'][0]).sign()
        m.lerp_(g, 1 - group['betas'][1])
        return update


class SOAP(_ReferenceOptimizer):
    """2D Kronecker eigenbasis Adam approximation with transported moments.

    Basis refresh transports diagonal second moments under an independence
    approximation; full covariance storage is intentionally avoided.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, precondition_frequency=10, shampoo_beta=0.95):
        if precondition_frequency < 1 or not 0 <= shampoo_beta < 1:
            raise ValueError("Invalid SOAP preconditioning settings")
        super().__init__(params, lr, weight_decay, betas=betas, eps=eps,
                         precondition_frequency=precondition_frequency, shampoo_beta=shampoo_beta)

    def _direction(self, g, state, group):
        if g.ndim != 2:
            raise ValueError("SOAP requires 2D matrices")
        left = state.setdefault('left_cov', g.new_zeros(g.shape[0], g.shape[0]))
        right = state.setdefault('right_cov', g.new_zeros(g.shape[1], g.shape[1]))
        left.lerp_(g @ g.T, 1 - group['shampoo_beta'])
        right.lerp_(g.T @ g, 1 - group['shampoo_beta'])
        if 'left_basis' not in state or (state['step'] - 1) % group['precondition_frequency'] == 0:
            ql, qr = _eigenbasis(left), _eigenbasis(right)
            if 'left_basis' in state:
                a, b = ql.T @ state['left_basis'], state['right_basis'].T @ qr
                state['exp_avg'] = a @ state['exp_avg'] @ b
                state['exp_avg_sq'] = (a.square() @ state['exp_avg_sq'] @ b.square()).clamp_min(0)
            state['left_basis'], state['right_basis'] = ql, qr
        ql, qr = state['left_basis'], state['right_basis']
        return ql @ _adam_direction(ql.T @ g @ qr, state, group) @ qr.T


class Dion(_ReferenceOptimizer):
    """Low-rank polar momentum reference with residual error feedback.

    Uses truncated SVD rather than the distributed Dion communication kernel.
    """
    def __init__(self, params, lr=1e-3, momentum=0.95, rank=8, weight_decay=0.01):
        if not 0 <= momentum < 1 or not isinstance(rank, int) or rank < 1:
            raise ValueError("Invalid Dion momentum or rank")
        super().__init__(params, lr, weight_decay, momentum=momentum, rank=rank)

    def _direction(self, g, state, group):
        if g.ndim != 2:
            raise ValueError("Dion requires 2D matrices")
        m = state.setdefault('momentum_buffer', torch.zeros_like(g))
        m.mul_(group['momentum']).add_(g, alpha=1 - group['momentum'])
        u, s, vh = _svd(m)
        r = min(group['rank'], len(s))
        active = (s[:r] > s.max() * 1e-7).float()
        update = (u[:, :r] * active) @ vh[:r]
        m.sub_((u[:, :r] * s[:r]) @ vh[:r])
        return update


class MARS(_ReferenceOptimizer):
    """MARS-AdamW approximation using consecutive stochastic gradients.

    The previous gradient is from the previous batch, not a same-batch second
    evaluation. This is the practical approximate variance-reduction variant.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), gamma=0.025,
                 eps=1e-8, weight_decay=0.01):
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be nonnegative")
        super().__init__(params, lr, weight_decay, betas=betas, gamma=gamma, eps=eps)

    def _direction(self, g, state, group):
        previous = state.get('previous_grad', g)
        b1 = group['betas'][0]
        corrected = g + group['gamma'] * b1 / (1 - b1) * (g - previous)
        state['previous_grad'] = g.clone()
        corrected = corrected / corrected.norm().clamp_min(1.)
        return _adam_direction(corrected, state, group)


class SSO(_ReferenceOptimizer):
    """Spectral-sphere reference: polar momentum and fixed operator-radius retraction.

    Unlike Hyperball, the constraint is sigma_max(W)=R, not ||W||_F=R.
    This implements a retracted polar step, not the paper's tangent dual solver.
    """
    def __init__(self, params, lr=1e-3, momentum=0.95, R=1.0,
                 ns_steps=8, weight_decay=0.0, eps=1e-8):
        if not math.isfinite(R) or R <= 0 or not 0 <= momentum < 1 or ns_steps < 1:
            raise ValueError("Invalid SSO radius, momentum, or iteration count")
        if weight_decay != 0:
            raise ValueError("SSO requires zero weight decay")
        super().__init__(params, lr, weight_decay, momentum=momentum, R=R, ns_steps=ns_steps, eps=eps)
        if any(group['weight_decay'] != 0 for group in self.param_groups):
            raise ValueError("SSO requires zero weight decay in every group")

    def _direction(self, g, state, group):
        if g.ndim != 2:
            raise ValueError("SSO requires 2D matrices")
        m = state.setdefault('momentum_buffer', torch.zeros_like(g))
        m.lerp_(g, 1 - group['momentum'])
        return newton_schulz_5(m, steps=group['ns_steps'])

    def _retract(self, candidate, state, group):
        u, s, vh = _svd(candidate)
        # Clip singular values independently; force the top one to R so the
        # result lies on the sphere, including a candidate at the origin.
        s = s.clamp(max=group['R'])
        s[0] = group['R']
        return (u * s) @ vh


class GaLoreOptimizer(_ReferenceOptimizer):
    """AdamW in a periodically refreshed one-sided truncated-SVD subspace."""
    def __init__(self, params, lr=1e-3, rank=8, update_proj_gap=200,
                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, scale=1.0):
        if not isinstance(rank, int) or rank < 1 or update_proj_gap < 1 or scale <= 0:
            raise ValueError("Invalid GaLore projection settings")
        super().__init__(params, lr, weight_decay, rank=rank, update_proj_gap=update_proj_gap,
                         betas=betas, eps=eps, scale=scale)

    def _direction(self, g, state, group):
        if g.ndim != 2:
            raise ValueError("GaLore requires 2D matrices")
        left = g.shape[0] <= g.shape[1]
        if 'basis' not in state or (state['step'] - 1) % group['update_proj_gap'] == 0:
            u, _, vh = _svd(g)
            r = min(group['rank'], min(g.shape))
            basis = u[:, :r] if left else vh[:r].T
            if 'basis' in state:
                rotation = basis.T @ state['basis']
                state['exp_avg'] = rotation @ state['exp_avg'] if left else state['exp_avg'] @ rotation.T
                state['exp_avg_sq'] = (rotation.square() @ state['exp_avg_sq'] if left
                                       else state['exp_avg_sq'] @ rotation.square().T).clamp_min(0)
            state['basis'] = basis
        basis = state['basis']
        low = basis.T @ g if left else g @ basis
        update = _adam_direction(low, state, group)
        return group['scale'] * (basis @ update if left else update @ basis.T)


class ScheduleFreeAdamW(_ReferenceOptimizer):
    """Schedule-free AdamW with training iterate y and averaged evaluation x.

    Call eval() or use ``with opt.eval_mode():`` before validation/checkpointing
    evaluation weights, and train() before continuing optimization. Mode, x, and
    z are serialized in FP32 inside optimizer state.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, warmup_steps=0):
        if warmup_steps < 0 or not 0 < betas[0] < 1:
            raise ValueError("Invalid warmup or averaging beta")
        super().__init__(params, lr, weight_decay, betas=betas, eps=eps,
                         warmup_steps=warmup_steps, train_mode=True, k=0, weight_sum=0., lr_max=0.)

    def _switch_group_mode(self, group: dict, *, train_mode: bool) -> None:
        if bool(group.get('train_mode', True)) == train_mode:
            return
        beta = group['betas'][0]
        for p in group['params']:
            s = self.state[p]
            if 'x' in s and 'z' in s:
                x_fp32 = s['x'].to(device=p.device, dtype=torch.float32)
                z_fp32 = s['z'].to(device=p.device, dtype=torch.float32)
                if train_mode:
                    p.copy_(z_fp32.lerp(x_fp32, beta).to(p.dtype))
                else:
                    p.copy_(x_fp32.to(p.dtype))
            elif 'z' in s:
                alpha = 1 - beta if train_mode else 1 - 1 / beta
                p.lerp_(s['z'].to(device=p.device, dtype=p.dtype), alpha)
        group['train_mode'] = train_mode

    @torch.no_grad()
    def eval(self):
        for group in self.param_groups:
            self._switch_group_mode(group, train_mode=False)
        return self

    @torch.no_grad()
    def train(self):
        for group in self.param_groups:
            self._switch_group_mode(group, train_mode=True)
        return self

    @contextlib.contextmanager
    def eval_mode(self):
        prev_modes = [bool(group.get('train_mode', True)) for group in self.param_groups]
        self.eval()
        try:
            yield self
        finally:
            with torch.no_grad():
                for group, was_train in zip(self.param_groups, prev_modes):
                    if was_train:
                        self._switch_group_mode(group, train_mode=True)

    @torch.no_grad()
    def step(self, closure=None):
        if any(not group['train_mode'] for group in self.param_groups):
            raise RuntimeError("Call train() before ScheduleFreeAdamW.step()")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            group['k'] += 1
            beta, beta2 = group['betas']
            lr = group['lr'] * min(1., group['k'] / max(1, group['warmup_steps']))
            group['lr_max'] = max(lr, group['lr_max'])
            weight = group['lr_max'] ** 2
            group['weight_sum'] += weight
            c = weight / group['weight_sum'] if group['weight_sum'] else 0.
            for p in group['params']:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("Dense gradients required")
                s, g = self.state[p], p.grad.float()
                if 'z' not in s:
                    s['z'] = p.detach().float().clone()
                else:
                    s['z'] = s['z'].to(device=p.device, dtype=torch.float32)
                if 'x' not in s:
                    s['x'] = p.detach().float().clone()
                else:
                    s['x'] = s['x'].to(device=p.device, dtype=torch.float32)
                s['exp_avg_sq'] = s.get('exp_avg_sq', torch.zeros_like(g)).to(device=p.device, dtype=torch.float32)
                s['step'] = s.get('step', 0) + 1
                s['exp_avg_sq'].lerp_(g.square(), 1 - beta2)
                y_cur = s['z'].lerp(s['x'], beta)
                update = g / ((s['exp_avg_sq'] / (1 - beta2 ** s['step'])).sqrt() + group['eps'])
                update.add_(y_cur, alpha=group['weight_decay'])
                s['z'].add_(update, alpha=-lr)
                s['x'].lerp_(s['z'], c)
                p.copy_(s['z'].lerp(s['x'], beta).to(p.dtype))
        return loss


class WSMCheckpointMerger:
    """Online weighted checkpoint average over a chosen stable-phase window.

    Equal weights approximate a linear-decay tail in constant-step SGD; this is
    checkpoint averaging, not an exact equivalence for adaptive optimizers.
    Nonfloating buffers must agree rather than being silently averaged.
    """
    def __init__(self):
        self.total_weight = 0.0
        self.num_checkpoints = 0
        self._average = {}

    @torch.no_grad()
    def update(self, checkpoint, weight=1.0):
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Checkpoint weight must be finite and positive")
        values = checkpoint.state_dict() if isinstance(checkpoint, nn.Module) else checkpoint
        if not values or not all(isinstance(v, Tensor) for v in values.values()):
            raise ValueError("Expected a nonempty tensor state_dict")
        if self._average:
            if values.keys() != self._average.keys():
                raise ValueError("Checkpoint keys differ")
            for key, value in values.items():
                old = self._average[key]
                if old.shape != value.shape or old.is_floating_point() != value.is_floating_point():
                    raise ValueError(f"Incompatible checkpoint tensor: {key}")
                if not value.is_floating_point() and not torch.equal(old, value.cpu()):
                    raise ValueError(f"Nonfloating buffer differs: {key}")
        for key, value in values.items():
            value = value.detach().cpu()
            if key not in self._average:
                self._average[key] = value.float().clone() if value.is_floating_point() else value.clone()
            elif value.is_floating_point():
                self._average[key].lerp_(value.float(), weight / (self.total_weight + weight))
        self.total_weight += weight
        self.num_checkpoints += 1
        return self

    def merge(self, checkpoints=None, weights=None):
        if checkpoints is not None:
            checkpoints = list(checkpoints)
            weights = [1.] * len(checkpoints) if weights is None else list(weights)
            if len(weights) != len(checkpoints):
                raise ValueError("One weight required per checkpoint")
            for checkpoint, weight in zip(checkpoints, weights):
                self.update(checkpoint, weight)
        elif weights is not None:
            raise ValueError("weights requires checkpoints")
        if not self._average:
            raise ValueError("No checkpoints to merge")
        return {key: value.clone() for key, value in self._average.items()}


class HybridOptimizer:
    """A checkpointable optimizer facade; closure is evaluated only once."""
    def __init__(self, optimizers: Iterable[torch.optim.Optimizer]):
        self.optimizers = list(optimizers)
        if not self.optimizers:
            raise ValueError("At least one sub-optimizer is required")
        seen = set()
        for group in self.param_groups:
            for p in group["params"]:
                if id(p) in seen:
                    raise ValueError("A parameter appears in multiple optimizer groups")
                seen.add(id(p))

    @property
    def param_groups(self):
        return [group for optimizer in self.optimizers for group in optimizer.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None, step_fraction=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for optimizer in self.optimizers:
            if step_fraction is not None and isinstance(optimizer, (ScheduledMuon, _GroupedMatrixOptimizer)):
                optimizer.step(step_fraction=step_fraction)
            else:
                optimizer.step()
        return loss

    def train(self):
        for optimizer in self.optimizers:
            if hasattr(optimizer, "train"):
                optimizer.train()
        return self

    def eval(self):
        for optimizer in self.optimizers:
            if hasattr(optimizer, "eval"):
                optimizer.eval()
        return self

    @contextlib.contextmanager
    def eval_mode(self):
        with contextlib.ExitStack() as stack:
            for optimizer in self.optimizers:
                if hasattr(optimizer, "eval_mode"):
                    stack.enter_context(optimizer.eval_mode())
                elif hasattr(optimizer, "eval"):
                    optimizer.eval()
                    if hasattr(optimizer, "train"):
                        stack.callback(optimizer.train)
            yield self

    def state_dict(self):
        return {"version": 1, "optimizers": [o.state_dict() for o in self.optimizers],
                "types": [type(o).__name__ for o in self.optimizers]}

    def load_state_dict(self, state_dict):
        states = state_dict["optimizers"]
        if len(states) != len(self.optimizers) or state_dict.get("types") != [type(o).__name__ for o in self.optimizers]:
            raise ValueError("Hybrid optimizer checkpoint layout mismatch")
        for optimizer, state in zip(self.optimizers, states):
            optimizer.load_state_dict(state)


def _default_qk_clip_tau(model: nn.Module) -> float:
    """Compute a realistic default QK-clip threshold scaled to head geometry."""
    layers = getattr(model, "layers", getattr(model, "blocks", ()))
    head_dims: list[int] = []
    for layer in layers:
        for module in layer.modules():
            hd = getattr(module, "head_dim", None)
            if isinstance(hd, int) and not isinstance(hd, bool) and hd > 0:
                rd = getattr(module, "rope_dim", 0)
                head_dims.append(hd + (rd if isinstance(rd, int) and not isinstance(rd, bool) and rd > 0 else 0))
    if not head_dims:
        cfg_hd = getattr(getattr(model, "config", None), "head_dim", 8)
        ref_hd = cfg_hd if isinstance(cfg_hd, int) and not isinstance(cfg_hd, bool) and cfg_hd > 0 else 8
    else:
        ref_hd = max(head_dims)
    return round(max(2.85, 1.01 * math.sqrt(ref_hd)), 4)


def _per_head_norm_peaks(
    output: Tensor,
    *,
    head_dim: int,
    num_heads: int | None = None,
    slice_start: int = 0,
    slice_len: int | None = None,
    head_stride: int | None = None,
) -> Tensor:
    """Compute per-head L2 norm maxima without inflating across concatenated heads."""
    out_f = output.detach().float()
    if not bool(torch.isfinite(out_f).all()):
        raise ValueError("Cannot bound nonfinite Q/K outputs")
    last = out_f.shape[-1]
    if head_stride is not None and head_stride > 0 and last % head_stride == 0:
        h_cnt = last // head_stride
        reshaped = out_f.reshape(-1, h_cnt, head_stride)
        if slice_len is not None:
            reshaped = reshaped[..., slice_start:slice_start + slice_len]
        return reshaped.norm(dim=-1).amax(dim=0)
    if out_f.ndim == 4 and last == head_dim:
        # Post-QKNorm layout is [batch, heads, seq_len, head_dim].
        return out_f.norm(dim=-1).amax(dim=(0, 2))
    if isinstance(num_heads, int) and not isinstance(num_heads, bool) and num_heads >= 1 and last % num_heads == 0:
        eff_d = last // num_heads
        return out_f.reshape(-1, num_heads, eff_d).norm(dim=-1).amax(dim=0)
    if head_dim > 1 and last >= head_dim and last % head_dim == 0:
        h_cnt = last // head_dim
        return out_f.reshape(-1, h_cnt, head_dim).norm(dim=-1).amax(dim=0)
    return out_f.reshape(-1, 1, last).norm(dim=-1).amax(dim=0)


def _ensure_qk_clip_monitor(model: nn.Module) -> dict[tuple[int, int], dict[str, Any]]:
    """Attach per-head Q/K norm forward hooks once per model for QK-clipping."""
    if hasattr(model, "_muon_clip_monitor"):
        return model._muon_clip_monitor
    records: dict[tuple[int, int], dict[str, Any]] = {}
    layers = getattr(model, "layers", getattr(model, "blocks", []))
    cfg_hd = getattr(getattr(model, "config", None), "head_dim", 1)
    for index, layer in enumerate(layers):
        for module in layer.modules():
            for qname, kname in (("q_proj", "k_proj"), ("W_q", "W_k"), ("wq", "wk"), ("q_up", "k_up"), ("q_b_proj", "kv_b_proj")):
                q, k = getattr(module, qname, None), getattr(module, kname, None)
                if not isinstance(q, nn.Module) or not isinstance(k, nn.Module):
                    continue
                key = (index, id(module))
                if qname == "q_up":
                    d = getattr(module, "head_dim", cfg_hd)
                    r = getattr(module, "rope_dim", 0)
                    n_h = getattr(module, "n_heads", None)
                    eff_hd = max(1, d + r)
                    q_norm = getattr(module, "q_norm", None)
                    k_norm = getattr(module, "k_norm", None)
                    has_qn = q_norm is not None and not isinstance(q_norm, nn.Identity)
                    has_kn = k_norm is not None and not isinstance(k_norm, nn.Identity)
                    if has_qn:
                        def cap_qn(mod, args, output, key=key, d=d, n_h=n_h, eff_hd=eff_hd):
                            if mod.training and isinstance(output, Tensor) and output.numel():
                                vec = _per_head_norm_peaks(output, head_dim=d, num_heads=n_h)
                                row = records.setdefault(key, {"head_dim": eff_hd})
                                row["q_nope"] = torch.maximum(row["q_nope"], vec) if "q_nope" in row else vec
                        q_norm.register_forward_hook(cap_qn)
                    if not has_qn or r > 0:
                        def cap_qup(mod, args, output, key=key, d=d, r=r, n_h=n_h, has_qn=has_qn, eff_hd=eff_hd):
                            if mod.training and isinstance(output, Tensor) and output.numel():
                                row = records.setdefault(key, {"head_dim": eff_hd})
                                if not has_qn:
                                    vec = _per_head_norm_peaks(output, head_dim=d + r, num_heads=n_h, head_stride=d + r)
                                    row["q"] = torch.maximum(row["q"], vec) if "q" in row else vec
                                else:
                                    vec_r = _per_head_norm_peaks(output, head_dim=r, num_heads=n_h, slice_start=d, slice_len=r, head_stride=d + r)
                                    row["qr"] = torch.maximum(row["qr"], vec_r) if "qr" in row else vec_r
                        q.register_forward_hook(cap_qup)
                    k_hook = k_norm if has_kn else k
                    def cap_k(mod, args, output, key=key, d=d, n_h=n_h, eff_hd=eff_hd):
                        if mod.training and isinstance(output, Tensor) and output.numel():
                            vec = _per_head_norm_peaks(output, head_dim=d, num_heads=n_h)
                            row = records.setdefault(key, {"head_dim": eff_hd})
                            row["k_nope"] = torch.maximum(row["k_nope"], vec) if "k_nope" in row else vec
                    k_hook.register_forward_hook(cap_k)
                    kv_ln = getattr(module, "kv_latent_norm", None)
                    if isinstance(kv_ln, nn.Module):
                        def cap_ckv(mod, args, output, key=key, k_mod=k, d=d, n_h=n_h, eff_hd=eff_hd):
                            if mod.training and isinstance(output, Tensor) and output.numel():
                                out_f = output.detach().float()
                                if not bool(torch.isfinite(out_f).all()):
                                    raise ValueError("Cannot bound nonfinite Q/K outputs")
                                peak_ckv = out_f.norm(dim=-1).amax()
                                row = records.setdefault(key, {"head_dim": eff_hd})
                                row["ckv"] = torch.maximum(row["ckv"], peak_ckv) if "ckv" in row else peak_ckv
                                row["k_up_mod"] = k_mod
                                row["k_nope_dim"] = d
                                row["mla_n_heads"] = n_h
                        kv_ln.register_forward_hook(cap_ckv)
                    k_rope = getattr(module, "k_rope", None)
                    if isinstance(k_rope, nn.Module):
                        def cap_kr(mod, args, output, key=key, r=r, eff_hd=eff_hd):
                            if mod.training and isinstance(output, Tensor) and output.numel():
                                vec = _per_head_norm_peaks(output, head_dim=max(1, r), num_heads=1)
                                row = records.setdefault(key, {"head_dim": eff_hd})
                                row["kr"] = torch.maximum(row["kr"], vec) if "kr" in row else vec
                        k_rope.register_forward_hook(cap_kr)
                else:
                    head_dim = getattr(module, "head_dim", cfg_hd)
                    n_q_heads = getattr(module, "query_heads", getattr(module, "n_heads", None))
                    n_k_heads = getattr(module, "n_kv_heads", getattr(module, "n_heads", None))
                    for kind, projection, norm_name, nh in (
                        ("q", q, "q_norm", n_q_heads),
                        ("k", k, "k_norm", n_k_heads),
                    ):
                        norm_mod = getattr(module, norm_name, None)
                        hook_mod = norm_mod if (norm_mod is not None and not isinstance(norm_mod, nn.Identity)) else projection
                        def capture(mod, args, output, key=key, kind=kind, head_dim=head_dim, nh=nh):
                            if mod.training and isinstance(output, Tensor) and output.numel():
                                vec = _per_head_norm_peaks(output, head_dim=head_dim, num_heads=nh)
                                row = records.setdefault(key, {"head_dim": head_dim})
                                row[kind] = torch.maximum(row[kind], vec) if kind in row else vec
                        hook_mod.register_forward_hook(capture)
                break
    model._muon_clip_monitor = records
    return records


def _collect_qk_clip_bounds(records: dict[tuple[int, int], dict[str, Any]]) -> dict[int, float]:
    """Reduce recorded per-head Q/K norm peaks into layerwise logit bounds."""
    peaks: dict[int, float] = {}
    for (index, _), row in records.items():
        q_vec = row.get("q")
        if q_vec is None and "q_nope" in row:
            q_vec = torch.hypot(row["q_nope"], row["qr"]) if "qr" in row else row["q_nope"]
        k_vec = row.get("k")
        if k_vec is None:
            k_nope = row.get("k_nope")
            if k_nope is None and "ckv" in row and "k_up_mod" in row:
                kw = _unwrap_weight(row["k_up_mod"])
                if isinstance(kw, Tensor):
                    h_cnt = row.get("mla_n_heads") or 1
                    d_nope = row.get("k_nope_dim") or 1
                    k_nope = row["ckv"] * kw.detach().float().reshape(h_cnt, d_nope, -1).flatten(1).norm(dim=-1)
            if k_nope is not None:
                k_vec = torch.hypot(k_nope, row["kr"].expand_as(k_nope)) if "kr" in row else k_nope
        if q_vec is not None and k_vec is not None:
            hq, hk = q_vec.numel(), k_vec.numel()
            if hq != hk and hk > 0 and hq % hk == 0:
                k_vec = k_vec.repeat_interleave(hq // hk)
            if q_vec.shape == k_vec.shape:
                bound = float((q_vec * k_vec).amax().item() / math.sqrt(row["head_dim"]))
            else:
                bound = float(q_vec.amax().item() * k_vec.amax().item() / math.sqrt(row["head_dim"]))
            peaks[index] = max(peaks.get(index, 0.0), bound)
    return peaks


class MuonClip(HybridOptimizer):
    """Muon/AdamW facade applying QK clipping after every optimizer step.

    Projection output norms provide per-head Cauchy-Schwarz logit bounds for
    ordinary scaled dot-product and MLA attention without head-concatenation
    inflation, and synchronize peak bounds across DDP ranks. Callers with
    custom Q/K transforms may supply measured peaks via
    ``step(max_logits_by_layer=...)``. Hooks are shared per model.
    """
    def __init__(self, optimizers, model, tau: float | str | None = 100.0):
        super().__init__(optimizers)
        if tau is None:
            tau = 100.0
        elif tau == "auto":
            tau = _default_qk_clip_tau(model)
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        self.model, self.tau = model, float(tau)
        self._bounds = _ensure_qk_clip_monitor(model)

    def step(self, closure=None, step_fraction=None, max_logits_by_layer=None):
        loss = super().step(closure=closure, step_fraction=step_fraction)
        peaks = _collect_qk_clip_bounds(self._bounds) if max_logits_by_layer is None else max_logits_by_layer
        apply_qk_clip(self.model, peaks, self.tau)
        self._bounds.clear()
        return loss

    def state_dict(self):
        return {**super().state_dict(), "qk_clip_tau": self.tau}

    def load_state_dict(self, state_dict):
        tau = state_dict.get("qk_clip_tau", self.tau)
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau) or tau <= 0:
            raise ValueError("Invalid clipping threshold in checkpoint")
        super().load_state_dict(state_dict)
        self.tau = float(tau)
        self._bounds.clear()


def _apply_muon_scaled_update(
    p: Tensor, direction: Tensor, lr: float, weight_decay: float,
    scale_mode: str, eps: float, *, normalize: bool = True,
) -> None:
    """Apply decoupled weight decay and Moonlight/spectral-muP scaled matrix step."""
    m, n = direction.shape
    if normalize:
        d_norm = direction.norm()
        update = (direction / d_norm.clamp_min(eps)) * math.sqrt(min(m, n)) if d_norm > 0 else torch.zeros_like(direction)
    else:
        update = direction
    scale = 0.2 * math.sqrt(max(m, n)) if scale_mode == "moonlight" else math.sqrt(max(1.0, m / n))
    p.mul_(1.0 - lr * weight_decay)
    p.add_(update.to(p.dtype), alpha=-lr * scale)


class PSGDKron(_FP32StateOptimizer):
    """Kronecker-factored Preconditioned SGD on 2D matrices with diagonal fallback."""
    def __init__(self, params: Iterable, lr: float = 1e-3, momentum: float = 0.9,
                 lr_q: float = 0.05, weight_decay: float = 0.01, eps: float = 1e-8,
                 max_kron_dim: int = 1024, beta2: float = 0.999,
                 scale_mode: str = "moonlight"):
        if (not all(math.isfinite(x) for x in (lr, weight_decay, lr_q, eps, momentum, beta2))
                or lr < 0 or weight_decay < 0 or lr_q <= 0 or eps <= 0
                or not 0 <= momentum < 1 or not 0 <= beta2 < 1
                or isinstance(max_kron_dim, bool) or not isinstance(max_kron_dim, int) or max_kron_dim < 1
                or scale_mode not in ("moonlight", "spectral_mup")):
            raise ValueError("Invalid PSGDKron hyperparameters")
        super().__init__(params, dict(lr=lr, momentum=momentum, lr_q=lr_q,
                                    weight_decay=weight_decay, eps=eps,
                                    max_kron_dim=max_kron_dim, beta2=beta2,
                                    scale_mode=scale_mode))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.ndim != 2 or p.grad.is_sparse:
                    raise ValueError("PSGDKron requires dense 2D matrix gradients")
                with torch.autocast(device_type=p.device.type, enabled=False):
                    g, state = p.grad.float(), self.state[p]
                    for key, value in list(state.items()):
                        if isinstance(value, Tensor) and value.is_floating_point():
                            state[key] = value.float()
                    m, n = g.shape
                    buf = state.setdefault("momentum_buffer", torch.zeros_like(g)).float()
                    buf.lerp_(g, 1.0 - group["momentum"])
                    if max(m, n) <= group["max_kron_dim"]:
                        q_l = state.setdefault("Q_L", torch.eye(m, device=g.device, dtype=torch.float32)).float()
                        q_r = state.setdefault("Q_R", torch.eye(n, device=g.device, dtype=torch.float32)).float()
                        u = q_l @ buf @ q_r.T
                        if u.norm() > 0:
                            eye_m = torch.eye(m, device=g.device, dtype=torch.float32)
                            eye_n = torch.eye(n, device=g.device, dtype=torch.float32)
                            step_l = (u @ u.T - eye_m) @ q_l
                            norm_l = step_l.norm().clamp_min(1.0)
                            q_l.sub_(step_l, alpha=group["lr_q"] / norm_l)
                            step_r = (u.T @ u - eye_n) @ q_r
                            norm_r = step_r.norm().clamp_min(1.0)
                            q_r.sub_(step_r, alpha=group["lr_q"] / norm_r)
                            # Clip factor norms against long-horizon drift.
                            for q_mat, dim in ((q_l, m), (q_r, n)):
                                cap = 1e3 * math.sqrt(dim)
                                q_norm = q_mat.norm()
                                if q_norm > cap:
                                    q_mat.mul_(cap / q_norm)
                        direction = q_l.T @ u @ q_r
                    else:
                        v = state.setdefault("exp_avg_sq", torch.zeros_like(g)).float()
                        v.lerp_(g.square(), 1.0 - group["beta2"])
                        direction = buf / (v.sqrt() + group["eps"])
                    _apply_muon_scaled_update(
                        p, direction, group["lr"], group["weight_decay"],
                        group["scale_mode"], group["eps"], normalize=True,
                    )
        return loss


def _inv_fourth_root(mat: Tensor, eps: float) -> Tensor:
    """Compute FP64 inverse fourth root of a symmetric PSD matrix, MPS-safe."""
    source = mat.cpu() if mat.device.type == "mps" else mat
    eye = torch.eye(source.shape[0], device=source.device, dtype=torch.float64)
    sym = 0.5 * (source.double() + source.double().T) + eps * eye
    evals, evecs = torch.linalg.eigh(sym)
    inv_quarter = evals.clamp_min(eps).pow(-0.25)
    return ((evecs * inv_quarter) @ evecs.T).to(device=mat.device, dtype=torch.float32)


class Shampoo(_FP32StateOptimizer):
    """Kronecker second-moment preconditioning via FP64 inverse fourth roots."""
    def __init__(self, params: Iterable, lr: float = 1e-3, momentum: float = 0.9,
                 beta2: float = 0.99, eps: float = 1e-6, weight_decay: float = 0.01,
                 max_kron_dim: int = 1024, precondition_frequency: int = 1,
                 scale_mode: str = "moonlight"):
        if (not all(math.isfinite(x) for x in (lr, weight_decay, eps, momentum, beta2))
                or lr < 0 or weight_decay < 0 or eps <= 0
                or not 0 <= momentum < 1 or not 0 <= beta2 < 1
                or isinstance(max_kron_dim, bool) or not isinstance(max_kron_dim, int) or max_kron_dim < 1
                or isinstance(precondition_frequency, bool) or not isinstance(precondition_frequency, int) or precondition_frequency < 1
                or scale_mode not in ("moonlight", "spectral_mup")):
            raise ValueError("Invalid Shampoo hyperparameters")
        super().__init__(params, dict(lr=lr, momentum=momentum, beta2=beta2, eps=eps,
                                    weight_decay=weight_decay, max_kron_dim=max_kron_dim,
                                    precondition_frequency=precondition_frequency,
                                    scale_mode=scale_mode))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.ndim != 2 or p.grad.is_sparse:
                    raise ValueError("Shampoo requires dense 2D matrix gradients")
                with torch.autocast(device_type=p.device.type, enabled=False):
                    g, state = p.grad.float(), self.state[p]
                    for key, value in list(state.items()):
                        if isinstance(value, Tensor) and value.is_floating_point():
                            state[key] = value.float()
                    state["step"] = state.get("step", 0) + 1
                    m, n = g.shape
                    buf = state.setdefault("momentum_buffer", torch.zeros_like(g)).float()
                    buf.lerp_(g, 1.0 - group["momentum"])
                    if max(m, n) <= group["max_kron_dim"]:
                        left = state.setdefault("left_cov", torch.zeros((m, m), device=g.device, dtype=torch.float32)).float()
                        right = state.setdefault("right_cov", torch.zeros((n, n), device=g.device, dtype=torch.float32)).float()
                        left.lerp_(g @ g.T, 1.0 - group["beta2"])
                        right.lerp_(g.T @ g, 1.0 - group["beta2"])
                        if "left_inv4" not in state or (state["step"] - 1) % group["precondition_frequency"] == 0:
                            state["left_inv4"] = _inv_fourth_root(left, group["eps"])
                            state["right_inv4"] = _inv_fourth_root(right, group["eps"])
                        direction = state["left_inv4"] @ buf @ state["right_inv4"]
                    else:
                        v = state.setdefault("exp_avg_sq", torch.zeros_like(g)).float()
                        v.lerp_(g.square(), 1.0 - group["beta2"])
                        direction = buf / (v.sqrt() + group["eps"])
                    _apply_muon_scaled_update(
                        p, direction, group["lr"], group["weight_decay"],
                        group["scale_mode"], group["eps"], normalize=True,
                    )
        return loss


class NewtonMuon(_FP32StateOptimizer):
    """Elementwise Adam-preconditioned gradient orthogonalized via Polar Express."""
    def __init__(self, params: Iterable, lr: float = 1e-3,
                 betas: tuple[float, float] = (0.95, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.01, ns_steps: int = 5,
                 ns_mode: str = "polar_express", scale_mode: str = "moonlight"):
        if (not all(math.isfinite(x) for x in (lr, weight_decay, eps))
                or lr < 0 or weight_decay < 0 or eps <= 0
                or len(betas) != 2 or not all(0 <= b < 1 for b in betas)
                or ns_steps < 1 or ns_mode not in ("quintic", "polar_express")
                or scale_mode not in ("moonlight", "spectral_mup")):
            raise ValueError("Invalid NewtonMuon hyperparameters")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                    weight_decay=weight_decay, ns_steps=ns_steps,
                                    ns_mode=ns_mode, scale_mode=scale_mode))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.ndim != 2 or p.grad.is_sparse:
                    raise ValueError("NewtonMuon requires dense 2D matrix gradients")
                with torch.autocast(device_type=p.device.type, enabled=False):
                    g, state = p.grad.float(), self.state[p]
                    for key, value in list(state.items()):
                        if isinstance(value, Tensor) and value.is_floating_point():
                            state[key] = value.float()
                    state["step"] = state.get("step", 0) + 1
                    m_buf = state.setdefault("exp_avg", torch.zeros_like(g)).float()
                    v_buf = state.setdefault("exp_avg_sq", torch.zeros_like(g)).float()
                    m_buf.lerp_(g, 1.0 - b1)
                    v_buf.lerp_(g.square(), 1.0 - b2)
                    m_hat = m_buf / (1.0 - b1 ** state["step"])
                    v_hat = v_buf / (1.0 - b2 ** state["step"])
                    precond = m_hat / (v_hat.sqrt() + group["eps"])
                    update = newton_schulz_5(precond, steps=group["ns_steps"], mode=group["ns_mode"])
                    _apply_muon_scaled_update(
                        p, update, group["lr"], group["weight_decay"],
                        group["scale_mode"], group["eps"], normalize=False,
                    )
        return loss


def _hyperball_step(
    w: Tensor, direction: Tensor, radius: Tensor, lr: float, eps: float,
    *, per_slice: bool = False,
) -> Tensor:
    """Apply Frobenius hyperball step scaled to ||W_0||_F and retract onto radius."""
    if lr == 0:
        return w
    dim = (-2, -1) if per_slice else None
    u_norm = direction.norm(dim=dim, keepdim=per_slice)
    safe_u = torch.where(u_norm > 0, u_norm.clamp_min(eps), torch.ones_like(u_norm))
    step_scale = torch.where((u_norm > 0) & (radius > 0), radius / safe_u, torch.zeros_like(u_norm))
    w_prime = w - lr * direction * step_scale
    wp_norm = w_prime.norm(dim=dim, keepdim=per_slice)
    safe_wp = torch.where(wp_norm > 0, wp_norm.clamp_min(eps), torch.ones_like(wp_norm))
    projected = w_prime * (radius / safe_wp)
    return torch.where((wp_norm > 0) & (u_norm > 0) & (radius > 0), projected, w)


class MuonH(_FP32StateOptimizer):
    """Marin MuonH: Frobenius-hyperball Muon + AdamH + Adam.

    Parameter groups use ``group_type`` in ``{"adam", "adamh", "muonh", "auto"}``:
    - ``adam``: AdamW for embeddings, MoE routers, head gates, and 1D/scalar parameters.
    - ``adamh``: Frobenius-hyperball Adam for ``lm_head``/unembed projections.
    - ``muonh``: Frobenius-hyperball Muon (Nesterov momentum + 5-step quintic NS) for 2D
      matrices and per-expert slices of 3D routed expert tensors.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_mode: str = "quintic",
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        adam_lr: float | None = None,
        adamh_lr: float | None = None,
        group_type: str = "auto",
    ):
        if (isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps < 1
                or ns_mode not in ("quintic", "polar_express")
                or not math.isfinite(lr) or lr < 0
                or not math.isfinite(weight_decay) or weight_decay < 0
                or not math.isfinite(momentum) or not 0 <= momentum < 1
                or not math.isfinite(eps) or eps <= 0
                or len(betas) != 2 or not all(math.isfinite(b) and 0 <= b < 1 for b in betas)
                or group_type not in ("auto", "adam", "adamh", "muonh")):
            raise ValueError("Invalid MuonH hyperparameters")
        for extra_lr in (adam_lr, adamh_lr):
            if extra_lr is not None and (not math.isfinite(extra_lr) or extra_lr < 0):
                raise ValueError("Invalid MuonH group learning rate")
        super().__init__(
            params,
            dict(
                lr=float(lr),
                momentum=float(momentum),
                nesterov=bool(nesterov),
                ns_steps=ns_steps,
                ns_mode=ns_mode,
                betas=tuple(float(b) for b in betas),
                eps=float(eps),
                weight_decay=float(weight_decay),
                group_type=group_type,
            ),
        )
        for group in self.param_groups:
            gtype = self._resolve_group_type(group)
            group["group_type"] = gtype
            if gtype in ("adamh", "muonh"):
                group["weight_decay"] = 0.0
            elif gtype == "adam" and adam_lr is not None and group.get("lr") == lr:
                group["lr"] = float(adam_lr)
            if gtype == "adamh" and adamh_lr is not None and group.get("lr") == lr:
                group["lr"] = float(adamh_lr)
        self.refresh_radii()

    @staticmethod
    def _resolve_group_type(group: dict[str, Any]) -> str:
        gtype = group.get("group_type", "auto")
        if gtype not in ("auto", "adam", "adamh", "muonh"):
            raise ValueError(f"Unknown MuonH group_type: {gtype!r}")
        if gtype != "auto":
            return gtype
        role = group.get("role")
        if role == "lm_head":
            return "adamh"
        if role == "matrix_muon":
            return "muonh"
        if role is not None:
            return "adam"
        return "auto"

    @staticmethod
    def _effective_mode(group: dict[str, Any], p: Tensor) -> str:
        gtype = group.get("group_type", "auto")
        if gtype == "auto":
            return "muonh" if p.ndim in (2, 3) else "adam"
        if gtype == "muonh" and p.ndim not in (2, 3):
            raise ValueError("MuonH 'muonh' group requires 2D or 3D parameters")
        return gtype

    @staticmethod
    def _compute_radius(p: Tensor, *, per_slice: bool) -> Tensor:
        pf = p.detach().float()
        return pf.norm(dim=(-2, -1), keepdim=True) if per_slice else pf.norm()

    def _param_radius(self, p: Tensor, state: dict[str, Any], *, per_slice: bool) -> Tensor:
        if "radius" not in state:
            state["radius"] = self._compute_radius(p, per_slice=per_slice)
        else:
            r = torch.as_tensor(state["radius"], device=p.device, dtype=torch.float32)
            if per_slice and r.ndim != p.ndim:
                r = r.reshape(p.shape[0], 1, 1)
            state["radius"] = r
        return state["radius"]

    def add_param_group(self, param_group: dict):
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        gtype = self._resolve_group_type(group)
        group["group_type"] = gtype
        if gtype in ("adamh", "muonh"):
            group["weight_decay"] = 0.0
        for p in group["params"]:
            mode = self._effective_mode(group, p)
            if mode in ("adamh", "muonh") and "radius" not in self.state[p]:
                self.state[p]["radius"] = self._compute_radius(p, per_slice=(mode == "muonh" and p.ndim == 3))

    @torch.no_grad()
    def refresh_radii(self) -> None:
        """Recompute stored FP32 Frobenius sphere radii from current parameter weights."""
        for group in self.param_groups:
            for p in group["params"]:
                mode = self._effective_mode(group, p)
                if mode in ("adamh", "muonh"):
                    self.state[p]["radius"] = self._compute_radius(p, per_slice=(mode == "muonh" and p.ndim == 3))

    def non_hyperball_parameters(self) -> list[Tensor]:
        """Return parameters updated by Adam (excluding hyperball matrices)."""
        return [
            p for group in self.param_groups for p in group["params"]
            if self._effective_mode(group, p) == "adam"
        ]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            eps = group["eps"]
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None or p.numel() == 0:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("MuonH requires dense gradients")
                mode = self._effective_mode(group, p)
                state = self.state[p]
                for key, val in list(state.items()):
                    if isinstance(val, Tensor) and val.is_floating_point():
                        state[key] = val.to(device=p.device, dtype=torch.float32)
                with torch.autocast(device_type=p.device.type, enabled=False):
                    g = p.grad.float()
                    w = p.float()
                    if mode == "muonh":
                        per_slice = p.ndim == 3
                        radius = self._param_radius(p, state, per_slice=per_slice)
                        buf = state.setdefault("momentum_buffer", torch.zeros_like(g)).float()
                        buf.lerp_(g, 1.0 - group["momentum"])
                        direction = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                        ortho = newton_schulz_5(direction, steps=group["ns_steps"], mode=group["ns_mode"])
                        candidate = _hyperball_step(w, ortho, radius, lr, eps, per_slice=per_slice)
                        p.copy_(candidate.to(p.dtype))
                    elif mode == "adamh":
                        radius = self._param_radius(p, state, per_slice=False)
                        state["step"] = state.get("step", 0) + 1
                        m_buf = state.setdefault("exp_avg", torch.zeros_like(g)).float()
                        v_buf = state.setdefault("exp_avg_sq", torch.zeros_like(g)).float()
                        m_buf.lerp_(g, 1.0 - b1)
                        v_buf.lerp_(g.square(), 1.0 - b2)
                        m_hat = m_buf / (1.0 - b1 ** state["step"])
                        v_hat = v_buf / (1.0 - b2 ** state["step"])
                        u = m_hat / (v_hat.sqrt() + eps)
                        candidate = _hyperball_step(w, u, radius, lr, eps, per_slice=False)
                        p.copy_(candidate.to(p.dtype))
                    else:
                        state["step"] = state.get("step", 0) + 1
                        m_buf = state.setdefault("exp_avg", torch.zeros_like(g)).float()
                        v_buf = state.setdefault("exp_avg_sq", torch.zeros_like(g)).float()
                        m_buf.lerp_(g, 1.0 - b1)
                        v_buf.lerp_(g.square(), 1.0 - b2)
                        m_hat = m_buf / (1.0 - b1 ** state["step"])
                        v_hat = v_buf / (1.0 - b2 ** state["step"])
                        u = m_hat / (v_hat.sqrt() + eps)
                        wd = group["weight_decay"]
                        if wd != 0.0:
                            w = w * (1.0 - lr * wd)
                        w = w - lr * u
                        p.copy_(w.to(p.dtype))
        return loss


def _cayley_retraction(skew: Tensor, lr: float) -> Tensor:
    """Cayley transform (I + 0.5 * lr * A)^{-1} (I - 0.5 * lr * A) in SO(n)."""
    eye = torch.eye(skew.shape[0], device=skew.device, dtype=skew.dtype)
    half = (0.5 * lr) * skew
    return torch.linalg.solve(eye + half, eye - half)


class Pion(_FP32StateOptimizer):
    """Pion (arXiv:2605.12492): Lie-algebra momentum orthogonal rotation optimizer."""

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        use_msign: bool = True,
        ns_steps: int = 5,
        retraction: str = "exp",
        normalize_skew: bool = True,
        eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            use_msign=bool(use_msign),
            ns_steps=ns_steps,
            retraction=retraction,
            normalize_skew=bool(normalize_skew),
            eps=eps,
        )
        self._validate_settings(defaults)
        super().__init__(params, defaults)
        for group in self.param_groups:
            self._validate_settings(group)

    @staticmethod
    def _validate_settings(group: dict[str, Any]) -> None:
        lr = group["lr"]
        momentum = group["momentum"]
        weight_decay = group["weight_decay"]
        ns_steps = group["ns_steps"]
        retraction = group["retraction"]
        eps = group["eps"]
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr < 0:
            raise ValueError("Pion requires finite nonnegative lr")
        if (isinstance(momentum, bool) or not isinstance(momentum, (int, float))
                or not math.isfinite(momentum) or not 0 <= momentum < 1):
            raise ValueError("Pion requires momentum in [0, 1)")
        if (isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float))
                or not math.isfinite(weight_decay) or weight_decay != 0.0):
            raise ValueError("Pion requires weight_decay == 0.0")
        if isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps < 1:
            raise ValueError("Pion requires integer ns_steps >= 1")
        if retraction not in {"exp", "cayley"}:
            raise ValueError(f"Pion retraction must be 'exp' or 'cayley', got {retraction!r}")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Pion requires finite positive eps")

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        self._validate_settings(self.param_groups[-1])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            use_msign = bool(group["use_msign"])
            ns_steps = int(group["ns_steps"])
            retraction = group["retraction"]
            normalize_skew = bool(group["normalize_skew"])
            eps = float(group["eps"])
            for w in group["params"]:
                if w.grad is None or w.numel() == 0:
                    continue
                if w.ndim != 2 or w.grad.is_sparse:
                    raise ValueError("Pion requires dense 2D matrix gradients")
                state = self.state[w]
                for key, val in list(state.items()):
                    if isinstance(val, Tensor) and val.is_floating_point():
                        state[key] = val.to(device=w.device, dtype=torch.float32)
                state["step"] = state.get("step", 0) + 1
                with torch.autocast(device_type=w.device.type, enabled=False):
                    g = w.grad.float()
                    x = w.float()
                    gx = g @ x.T
                    g_out = gx - gx.T
                    xg = x.T @ g
                    g_in = xg - xg.T
                    m_out = state.setdefault(
                        "m_out",
                        torch.zeros((x.shape[0], x.shape[0]), device=x.device, dtype=torch.float32),
                    )
                    m_in = state.setdefault(
                        "m_in",
                        torch.zeros((x.shape[1], x.shape[1]), device=x.device, dtype=torch.float32),
                    )
                    m_out.lerp_(g_out, 1.0 - momentum)
                    m_in.lerp_(g_in, 1.0 - momentum)
                    if lr == 0.0:
                        continue
                    a_out = 0.5 * (m_out - m_out.T)
                    a_in = 0.5 * (m_in - m_in.T)
                    if use_msign:
                        u_out = newton_schulz_5(a_out, steps=ns_steps, eps=eps)
                        u_in = newton_schulz_5(a_in, steps=ns_steps, eps=eps)
                        a_out = 0.5 * (u_out - u_out.T)
                        a_in = 0.5 * (u_in - u_in.T)
                    elif normalize_skew:
                        a_out = a_out / a_out.norm().clamp_min(1.0)
                        a_in = a_in / a_in.norm().clamp_min(1.0)
                    device = x.device
                    work_x, work_out, work_in = (
                        (x.cpu(), a_out.cpu(), a_in.cpu())
                        if device.type == "mps"
                        else (x, a_out, a_in)
                    )
                    if retraction == "exp":
                        q_out = torch.matrix_exp(-lr * work_out)
                        q_in = torch.matrix_exp(-lr * work_in)
                    else:
                        q_out = _cayley_retraction(work_out, lr)
                        q_in = _cayley_retraction(work_in, lr)
                    w.copy_((q_out @ work_x @ q_in).to(device=device, dtype=w.dtype))
        return loss


def _infer_roles_from_named_parameters(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Infer parameter roles for plain nn.Modules lacking parameter_groups_by_role()."""
    groups: dict[str, list[nn.Parameter]] = {
        key: [] for key in (
            "matrix_muon", "embedding", "lm_head", "router", "norm_1d", "gate_1d", "memory_no_wd",
        )
    }
    embedding_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    seen: set[int] = set()
    for pname, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        low = pname.lower()
        tag = getattr(p, "_lmhub_role", None)
        if tag in groups:
            role = tag
        elif id(p) in embedding_ids or ("embed" in low and "unembed" not in low) or "tok_emb" in low or "wte" in low:
            role = "embedding"
        elif "lm_head" in low or "unembed" in low or low == "head.weight" or low.endswith(".head.weight"):
            role = "lm_head"
        elif "router" in low or "head_gate" in low:
            role = "router" if p.ndim >= 2 else "gate_1d"
        elif p.ndim < 2:
            role = "norm_1d" if "norm" in low else "gate_1d"
        elif p.ndim in (2, 3):
            role = "matrix_muon"
        else:
            role = "gate_1d"
        groups[role].append(p)
    return groups


SUPPORTED_OPTIMIZERS = ("adamw", "muon_hybrid", "normuon_hybrid", "anvil_hybrid", "streaming_muon", "cautious_adamw", "hyperball_hybrid",
                 "soap_hybrid", "dion_hybrid", "mars_hybrid", "sso_hybrid",
                 "galore_hybrid", "lion", "schedule_free", "contra_soft_muon",
                 "transport_muon", "muonr_hybrid", "polar_adamw", "scion_hybrid",
                 "echelon_hybrid", "adam_atan2", "muon_clip", "cautious_muon", "ademamix",
                 "psgd_kron", "shampoo_hybrid", "polar_express_hybrid", "newton_muon", "muonh", "pion")


def build_optimizer(
    model,
    name="muon_hybrid",
    lr=1e-3,
    weight_decay=0.01,
    group_mode="matrix",
    adam_lr: float | None = None,
    **kwargs,
):
    """Use AdamW for protected roles, including routers and tied embeddings."""
    supported = SUPPORTED_OPTIMIZERS
    if name not in supported:
        raise ValueError(f"Unknown optimizer {name!r}; expected one of {supported}")
    if group_mode not in {"matrix", "headwise", "joint_qk"}:
        raise ValueError("Unknown matrix group_mode")
    if adam_lr is not None:
        if isinstance(adam_lr, bool) or not isinstance(adam_lr, (int, float)) or not math.isfinite(adam_lr) or adam_lr < 0:
            raise ValueError("Invalid adam_lr")
        adam_lr = float(adam_lr)
    from ..models.norms import ZeroCenteredRMSNorm
    allow_wd_norm_ids = {id(m.weight) for m in model.modules() if isinstance(m, ZeroCenteredRMSNorm)}
    roles = model.parameter_groups_by_role() if hasattr(model, "parameter_groups_by_role") else _infer_roles_from_named_parameters(model)
    param_names = {id(p): pname.lower() for pname, p in model.named_parameters()}
    if name == "muonh":
        import inspect
        allowed = set(inspect.signature(MuonH.__init__).parameters) - {"self", "params", "lr", "weight_decay", "group_type"}
        selected = {k: v for k, v in kwargs.items() if k in allowed}
        if adam_lr is not None:
            selected["adam_lr"] = adam_lr
        seen: set[int] = set()
        non_muonh_groups: list[dict[str, Any]] = []
        matrix: list[Tensor] = []
        expert_3d = [
            p for p in roles.get("gate_1d", [])
            if p.requires_grad and p.ndim == 3 and getattr(p, "_lmhub_role", None) is None
            and "expert" in param_names.get(id(p), "")
        ]
        for p in roles.get("matrix_muon", []) + expert_3d:
            if p.requires_grad and id(p) not in seen and p.ndim in (2, 3):
                seen.add(id(p))
                matrix.append(p)
        for role in ("memory_no_wd", "norm_1d", "gate_1d", "embedding", "lm_head", "router"):
            params = []
            for p in roles.get(role, []):
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
            if not params:
                continue
            if role == "lm_head":
                non_muonh_groups.append({"params": params, "group_type": "adamh", "weight_decay": 0.0, "role": role})
            elif role == "norm_1d":
                wd_params = [p for p in params if id(p) in allow_wd_norm_ids or getattr(p, "_lmhub_allow_wd", False)]
                no_wd_ids = {id(p) for p in wd_params}
                no_wd_params = [p for p in params if id(p) not in no_wd_ids]
                if no_wd_params:
                    non_muonh_groups.append({"params": no_wd_params, "group_type": "adam", "weight_decay": 0.0, "role": "norm_1d"})
                if wd_params:
                    non_muonh_groups.append({"params": wd_params, "group_type": "adam", "weight_decay": weight_decay, "role": "norm_1d_wd"})
            else:
                no_wd_roles = ("memory_no_wd", "gate_1d")
                non_muonh_groups.append({
                    "params": params,
                    "group_type": "adam",
                    "weight_decay": 0.0 if role in no_wd_roles else weight_decay,
                    "role": role,
                })
        remaining = [p for p in model.parameters() if p.requires_grad and id(p) not in seen]
        if remaining:
            non_muonh_groups.append({"params": remaining, "group_type": "adam", "weight_decay": weight_decay, "role": "unclassified"})
        if group_mode != "matrix" and matrix:
            proxies, layout = _matrix_group_layout(model, matrix, group_mode)
            muonh_part = _GroupedMatrixOptimizer(
                MuonH([{"params": proxies, "group_type": "muonh", "weight_decay": 0.0, "role": "matrix_muon"}],
                      lr=lr, weight_decay=0.0, **selected),
                layout,
            )
            if not non_muonh_groups:
                return HybridOptimizer([muonh_part])
            return HybridOptimizer([muonh_part, MuonH(non_muonh_groups, lr=lr, weight_decay=weight_decay, **selected)])
        all_groups = ([{"params": matrix, "group_type": "muonh", "weight_decay": 0.0, "role": "matrix_muon"}] if matrix else []) + non_muonh_groups
        return MuonH(all_groups, lr=lr, weight_decay=weight_decay, **selected)
    protected = ("embedding", "lm_head", "router", "norm_1d", "gate_1d", "memory_no_wd")
    seen, adam_groups, matrix = set(), [], []
    # No-decay exclusions take priority even for parameters with multiple roles.
    for role in ("memory_no_wd", "norm_1d", "gate_1d", "embedding", "lm_head", "router"):
        params = []
        for p in roles.get(role, []):
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
        if params:
            if role == "norm_1d":
                wd_params = [p for p in params if id(p) in allow_wd_norm_ids or getattr(p, "_lmhub_allow_wd", False)]
                wd_ids = {id(p) for p in wd_params}
                no_wd_params = [p for p in params if id(p) not in wd_ids]
                if no_wd_params:
                    adam_groups.append({"params": no_wd_params, "weight_decay": 0.0, "role": "norm_1d"})
                if wd_params:
                    adam_groups.append({"params": wd_params, "weight_decay": weight_decay, "role": "norm_1d_wd"})
            else:
                no_wd_roles = ("memory_no_wd", "gate_1d")
                adam_groups.append({"params": params, "weight_decay": 0.0 if role in no_wd_roles else weight_decay, "role": role})
    for p in roles.get("matrix_muon", []):
        if p.requires_grad and id(p) not in seen and p.ndim == 2:
            seen.add(id(p))
            matrix.append(p)
    # Fail safe: unknown roles or unclassified parameters stay on AdamW.
    remaining = [p for p in model.parameters() if p.requires_grad and id(p) not in seen]
    if remaining:
        adam_groups.append({"params": remaining, "weight_decay": weight_decay, "role": "unclassified"})
    adam_keys = {"betas", "eps", "amsgrad", "foreach", "maximize", "capturable", "differentiable", "fused"}
    adam_kwargs = {k: v for k, v in kwargs.items() if k in adam_keys}
    if name == "ademamix" and "betas" in adam_kwargs:
        adam_kwargs["betas"] = tuple(adam_kwargs["betas"][:2])
    if name == "adamw":
        if matrix:
            adam_groups.append({"params": matrix, "weight_decay": weight_decay, "role": "matrix_muon"})
        return torch.optim.AdamW(adam_groups, lr=lr, **adam_kwargs)
    optimizers = []
    layout = None
    if matrix and group_mode != "matrix":
        matrix, layout = _matrix_group_layout(model, matrix, group_mode)
    if matrix:
        if name in {"contra_soft_muon", "transport_muon", "muonr_hybrid", "polar_adamw",
                    "scion_hybrid", "echelon_hybrid", "adam_atan2", "anvil_hybrid", "streaming_muon",
                    "psgd_kron", "shampoo_hybrid", "newton_muon", "pion"}:
            import inspect
            cls = {"contra_soft_muon": ScheduledMuon, "transport_muon": TransportMuon,
                   "muonr_hybrid": MuonR, "polar_adamw": PolarAdamW,
                   "scion_hybrid": Scion, "echelon_hybrid": Echelon,
                   "adam_atan2": AdamAtan2, "anvil_hybrid": Anvil,
                   "streaming_muon": StreamingMuon, "psgd_kron": PSGDKron,
                   "shampoo_hybrid": Shampoo, "newton_muon": NewtonMuon,
                   "pion": Pion}[name]
            allowed = set(inspect.signature(cls.__init__).parameters) - {"self", "params", "lr", "weight_decay"}
            selected = {k: v for k, v in kwargs.items() if k in allowed}
            decay = 0. if name in {"muonr_hybrid", "scion_hybrid", "pion"} else weight_decay
            optimizers.append(cls(matrix, lr=lr, weight_decay=decay, **selected))
        elif name == "ademamix":
            selected = {k: v for k, v in kwargs.items() if k in {"betas", "beta3", "alpha", "T_alpha", "eps"}}
            optimizers.append(AdEMAMix(matrix, lr=lr, weight_decay=weight_decay, **selected))
        elif name == "cautious_adamw":
            selected = {k: v for k, v in kwargs.items() if k in {"betas", "eps", "cautious_weight_decay"}}
            optimizers.append(CautiousAdamW(matrix, lr=lr, weight_decay=weight_decay, **selected))
        elif name == "hyperball_hybrid":
            selected = {k: v for k, v in kwargs.items() if k in {"momentum", "ns_steps", "ns_mode", "eps"}}
            optimizers.append(HyperballOptimizer(matrix, lr=lr, weight_decay=0.0, **selected))
        elif name in {"soap_hybrid", "dion_hybrid", "mars_hybrid", "sso_hybrid", "galore_hybrid", "lion", "schedule_free"}:
            import inspect
            cls = {"soap_hybrid": SOAP, "dion_hybrid": Dion, "mars_hybrid": MARS,
                   "sso_hybrid": SSO, "galore_hybrid": GaLoreOptimizer,
                   "lion": Lion, "schedule_free": ScheduleFreeAdamW}[name]
            allowed = set(inspect.signature(cls.__init__).parameters) - {"self", "params", "lr", "weight_decay"}
            selected = {k: v for k, v in kwargs.items() if k in allowed}
            optimizers.append(cls(matrix, lr=lr, weight_decay=0. if name == "sso_hybrid" else weight_decay, **selected))
        elif name == "polar_express_hybrid":
            selected = {k: v for k, v in kwargs.items() if k in {"momentum", "nesterov", "ns_steps", "ns_mode", "scale_mode", "eps"}}
            selected.setdefault("ns_mode", "polar_express")
            selected.setdefault("ns_steps", 5)
            optimizers.append(Muon(matrix, lr=lr, weight_decay=weight_decay, **selected))
        else:
            selected = {k: v for k, v in kwargs.items() if k in {"momentum", "nesterov", "ns_steps", "ns_mode", "scale_mode", "row_beta", "eps"}}
            selected.setdefault("ns_mode", "quintic")
            cls = CautiousMuon if name == "cautious_muon" else Muon
            optimizers.append(cls(matrix, lr=lr, weight_decay=weight_decay,
                                   row_norm=name == "normuon_hybrid", **selected))
    if layout is not None:
        optimizers[0] = _GroupedMatrixOptimizer(optimizers[0], layout)
    if adam_groups:
        protected_lr = adam_lr if (name == "pion" and adam_lr is not None) else lr
        optimizers.append(torch.optim.AdamW(adam_groups, lr=protected_lr, **adam_kwargs))
    if name == "muon_clip":
        return MuonClip(optimizers, model, tau=kwargs.get("tau"))
    return HybridOptimizer(optimizers)


def spectral_map_update(G, mode="contra", c=0.25, p=0.1, soft_blend=0.0):
    """Exact SVD reference: Contra map (1+c)-c*s/smax or soft power s**p.

    ``soft_blend`` interpolates the selected map toward the soft power map.
    Zero singular directions stay zero. See nilin.github.io/contra-muon-and-soft-muon/.
    """
    if G.ndim != 2 or min(G.shape) == 0 or mode not in {"contra", "polar", "soft"}:
        raise ValueError("Expected nonempty matrix and contra/polar/soft mode")
    if not 0 <= c <= 1 or not 0 < p <= 1 or not 0 <= soft_blend <= 1:
        raise ValueError("Invalid spectral-map coefficients")
    with torch.autocast(device_type=G.device.type, enabled=False):
        u, s, vh = _svd(G.float())
        ratio = s / s.max().clamp_min(torch.finfo(s.dtype).tiny)
        active = (s > s.max() * 1e-7).to(s.dtype)
        soft = ratio.pow(p) * active
        mapped = {"contra": (1 + c - c * ratio) * active,
                  "polar": active, "soft": soft}[mode]
        return (u * mapped.lerp(soft, soft_blend)) @ vh


def apply_radial_brake(W, delta):
    """Halve only the outward radial part of a proposed displacement."""
    if W.shape != delta.shape:
        raise ValueError("Weight and displacement shapes must match")
    w, d = W.float(), delta.float()
    coefficient = (w * d).sum() / w.square().sum().clamp_min(torch.finfo(w.dtype).tiny)
    return (d - 0.5 * coefficient.clamp_min(0) * w).to(delta.dtype)


def muon_momentum_schedule(step, total_steps, m_start=0.85, m_end=0.95, warmup_frac=0.1):
    """Linear momentum warmup, held at m_end after the warmup fraction."""
    if total_steps <= 0 or step < 0 or not 0 < warmup_frac <= 1:
        raise ValueError("Invalid step count or warmup fraction")
    if not 0 <= m_start < 1 or not 0 <= m_end < 1:
        raise ValueError("Momentum must be in [0, 1)")
    return m_start + (m_end - m_start) * min(1., step / (total_steps * warmup_frac))


class ScheduledMuon(_ReferenceOptimizer):
    """Contra -> polar -> soft reference, with two equal-duration transitions.

    Pass step_fraction to step() or set a group's step_fraction. Otherwise the
    serialized per-parameter step and total_steps determine progress.
    """
    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.01,
                 total_steps=1000, c=0.25, p=0.1, radial_brake=False,
                 step_fraction=None):
        if not 0 <= momentum < 1 or total_steps < 1 or not 0 <= c <= 1 or not 0 < p <= 1:
            raise ValueError("Invalid spectral schedule")
        if step_fraction is not None and not 0 <= step_fraction <= 1:
            raise ValueError("step_fraction must be in [0, 1]")
        super().__init__(params, lr, weight_decay, momentum=momentum,
                         total_steps=total_steps, c=c, p=p,
                         radial_brake=radial_brake, step_fraction=step_fraction)

    def step(self, closure=None, step_fraction=None):
        if step_fraction is not None:
            if not 0 <= step_fraction <= 1:
                raise ValueError("step_fraction must be in [0, 1]")
            for group in self.param_groups:
                group['step_fraction'] = step_fraction
        return super().step(closure)

    def _direction(self, g, state, group):
        m = state.setdefault('momentum_buffer', torch.zeros_like(g))
        m.lerp_(g, 1 - group['momentum'])
        fraction = group['step_fraction']
        if fraction is None:
            fraction = min(1., (state['step'] - 1) / max(1, group['total_steps'] - 1))
        return spectral_map_update(m, 'contra', c=group['c'] * max(0., 1 - 2 * fraction),
                                   p=group['p'], soft_blend=max(0., 2 * fraction - 1))


class TransportMuon(_ReferenceOptimizer):
    """Cached polar factor, Jacobi skew correction and cubic NS retraction.

    Exact-SVD anchors and spectral caps are portable references, not speed kernels.
    The tangent formula follows ethansmith2000's Transport Muon blog.
    """
    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.01,
                 refresh_interval=10, eta=0.5, jacobi_eps=1e-3):
        if not 0 <= momentum < 1 or refresh_interval < 1 or eta <= 0 or jacobi_eps <= 0:
            raise ValueError("Invalid transport settings")
        super().__init__(params, lr, weight_decay, momentum=momentum,
                         refresh_interval=refresh_interval, eta=eta, jacobi_eps=jacobi_eps)

    def _direction(self, g, state, group):
        if g.ndim != 2:
            raise ValueError("TransportMuon requires matrices")
        m = state.setdefault('momentum_buffer', torch.zeros_like(g))
        m.lerp_(g, 1 - group['momentum'])
        # A tall orientation lets left rotations also move the column subspace.
        work = m.T if m.shape[0] < m.shape[1] else m
        if 'polar_factor' not in state or (state['step'] - 1) % group['refresh_interval'] == 0:
            q = spectral_map_update(work, 'polar')
        else:
            q = state['polar_factor']
            r = q @ work.T
            diag = r.diagonal()
            denom = diag[:, None] + diag[None, :]
            floor = group['jacobi_eps'] * (diag.abs().mean() + 1e-8)
            denom = torch.copysign(denom.abs().clamp_min(floor), denom)
            a = -group['eta'] * (r - r.T) / denom
            x = q + a @ q
            _, s, _ = _svd(x)
            x = x / (s.max() / 1.25).clamp_min(1.)
            q = 1.5 * x - 0.5 * x @ (x.T @ x)
        state['polar_factor'] = q.clone()
        return q.T if m.shape[0] < m.shape[1] else q


class MuonR(_ReferenceOptimizer):
    """Spectrum-preserving left/right orthogonal rotations (no weight decay)."""
    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.0):
        if weight_decay != 0 or not 0 <= momentum < 1:
            raise ValueError("MuonR requires zero decay and momentum in [0, 1)")
        super().__init__(params, lr, weight_decay, momentum=momentum)
        if any(g['weight_decay'] != 0 for g in self.param_groups):
            raise ValueError("MuonR requires zero decay in every group")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for w in group['params']:
                if w.grad is None or w.numel() == 0:
                    continue
                if w.ndim != 2 or w.grad.is_sparse:
                    raise ValueError("MuonR requires dense matrices")
                state = self.state[w]
                state["step"] = state.get("step", 0) + 1
                with torch.autocast(device_type=w.device.type, enabled=False):
                    m = state.setdefault('momentum_buffer', torch.zeros_like(w, dtype=torch.float32)).float()
                    m.lerp_(w.grad.float(), 1 - group['momentum'])
                    state['momentum_buffer'] = m
                    x = w.float()
                    left = m @ x.T - x @ m.T
                    right = m.T @ x - x.T @ m
                    # Exponentials of skew matrices are orthogonal; unlike a polar
                    # additive step these preserve EVERY singular value of W.
                    device = x.device
                    if device.type == 'mps':
                        x, left, right = x.cpu(), left.cpu(), right.cpu()
                    ql = torch.matrix_exp(-group['lr'] * left)
                    qr = torch.matrix_exp(-group['lr'] * right)
                    w.copy_((ql @ x @ qr.T).to(device=device, dtype=w.dtype))
        return loss


class PolarAdamW(_ReferenceOptimizer):
    """Polar map of the bias-corrected Adam direction (arXiv:2605.07067)."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr, weight_decay, betas=betas, eps=eps)

    def _direction(self, g, state, group):
        return spectral_map_update(_adam_direction(g, state, group), 'polar')


class Scion(_ReferenceOptimizer):
    """Spectral-ball conditional-gradient reference with residual depth scaling.

    depth**(residual_alpha-1) scales the step; radius*sqrt(out/in) scales
    the spectral LMO. unconstrained=True selects additive uSCION updates.
    """
    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.0,
                 radius=1., depth=1, residual_alpha=1., unconstrained=False):
        if weight_decay != 0 or radius <= 0 or depth < 1 or not 0 <= momentum < 1:
            raise ValueError("Invalid Scion settings (requires zero decay)")
        super().__init__(params, lr, weight_decay, momentum=momentum, radius=radius,
                         depth=depth, residual_alpha=residual_alpha, unconstrained=unconstrained)
        for group in self.param_groups:
            if (group['weight_decay'] != 0 or group['radius'] <= 0 or group['depth'] < 1
                    or not 0 <= group['momentum'] < 1
                    or not math.isfinite(group['residual_alpha'])):
                raise ValueError("Invalid Scion group settings (requires zero decay)")
            scale = group['depth'] ** (group['residual_alpha'] - 1)
            if not group['unconstrained'] and not 0 <= group['lr'] * scale <= 1:
                raise ValueError("Constrained Scion interpolation must be in [0, 1]")

    def _direction(self, g, state, group):
        m = state.setdefault('momentum_buffer', torch.zeros_like(g))
        m.lerp_(g, 1 - group['momentum'])
        return group['radius'] * math.sqrt(g.shape[0] / g.shape[1]) * spectral_map_update(m, 'polar')

    def _candidate(self, w, update, state, group):
        rate = group['lr'] * group['depth'] ** (group['residual_alpha'] - 1)
        return w * (1 if group['unconstrained'] else 1 - rate) - rate * update


class Echelon(_ReferenceOptimizer):
    """Exact rank-r polar head plus tail divided by its spectral norm.

    This SVD reference verifies the map, not the tracked O(mnr) implementation.
    """
    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.01, rank=8):
        if not isinstance(rank, int) or rank < 0 or not 0 <= momentum < 1:
            raise ValueError("Invalid Echelon rank or momentum")
        super().__init__(params, lr, weight_decay, momentum=momentum, rank=rank)

    def _direction(self, g, state, group):
        if g.ndim != 2:
            raise ValueError("Echelon requires matrices")
        m = state.setdefault('momentum_buffer', torch.zeros_like(g))
        m.lerp_(g, 1 - group['momentum'])
        u, s, vh = _svd(m)
        r = min(group['rank'], len(s))
        mapped = (s > s.max() * 1e-7).to(s.dtype)
        if r < len(s):
            mapped[r:] = s[r:] / s[r].clamp_min(torch.finfo(s.dtype).tiny)
        return (u * mapped) @ vh


class AdamAtan2(_ReferenceOptimizer):
    """Epsilon-free Adam: atan2(m_hat, sqrt(v_hat)), with atan2(0,0)=0."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01):
        super().__init__(params, lr, weight_decay, betas=betas)

    def _direction(self, g, state, group):
        b1, b2 = group['betas']
        m = state.setdefault('exp_avg', torch.zeros_like(g))
        v = state.setdefault('exp_avg_sq', torch.zeros_like(g))
        m.lerp_(g, 1 - b1)
        v.lerp_(g.square(), 1 - b2)
        return torch.atan2(m / (1 - b1 ** state['step']),
                           (v / (1 - b2 ** state['step'])).sqrt())


def msign(M: Tensor, *, method: str = "svd", eps: float = 1e-12) -> Tensor:
    """FP64 SVD polar sign with zero contribution from numerical nullspaces."""
    if (M.ndim != 2 or min(M.shape) == 0 or not M.is_floating_point()
            or method != 'svd' or not math.isfinite(eps) or eps <= 0):
        raise ValueError("Expected a nonempty floating matrix, svd method and positive eps")
    source = M.cpu() if M.device.type == 'mps' else M
    with torch.autocast(device_type=source.device.type, enabled=False):
        x = source.double()
        if not torch.isfinite(x).all():
            raise ValueError("Matrix sign requires finite input")
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        mask = s > eps * max(M.shape) * s.amax()
        return ((u * mask) @ vh).to(device=M.device, dtype=M.dtype)


def _exact_msign_skew(S: Tensor) -> Tensor:
    sign = msign(S)
    return (sign - sign.T) * .5


def _stiefel_inputs(W, G, tol):
    if (W.ndim != 2 or W.shape != G.shape or min(W.shape) == 0
            or W.shape[0] < W.shape[1] or not W.is_floating_point()
            or not G.is_floating_point() or W.device != G.device
            or not math.isfinite(tol) or tol <= 0):
        raise ValueError("Expected matching tall floating matrices and positive tolerance")
    device = 'cpu' if W.device.type == 'mps' else W.device
    w, g = W.detach().to(device=device, dtype=torch.float64), G.detach().to(device=device, dtype=torch.float64)
    eye = torch.eye(w.shape[1], device=w.device, dtype=w.dtype)
    if not torch.isfinite(g).all() or not torch.allclose(w.T @ w, eye, atol=tol, rtol=tol):
        raise ValueError("W must have orthonormal columns and G must be finite")
    return w, g


def stiefel_tangent_projection_analytic(W: Tensor, G: Tensor, *, use_qr: bool = True,
                                        tol: float = 1e-4) -> Tensor:
    """Skew-sign tangent map; tall matrices reduce the SVD to 2m by 2m.

    This agrees with the spectral steepest tangent direction for square W;
    it need not solve the nuclear-norm dual for rectangular W.
    """
    w, g = _stiefel_inputs(W, G, tol)
    with torch.autocast(device_type=w.device.type, enabled=False):
        n, m = w.shape
        if use_qr and n > 2 * m:
            q, r = torch.linalg.qr(torch.cat((g, w), dim=1), mode='reduced')
            eye = torch.eye(m, device=w.device, dtype=w.dtype)
            zero = torch.zeros_like(eye)
            j = torch.cat((torch.cat((zero, eye), dim=1), torch.cat((-eye, zero), dim=1)), dim=0)
            s = .5 * (r @ j @ r.T)
            s = .5 * (s - s.T)
            phi = q @ (_exact_msign_skew(s) @ (q.T @ w))
        else:
            gw = g @ w.T
            phi = _exact_msign_skew(.5 * (gw - gw.T)) @ w
    return phi.to(device=W.device, dtype=W.dtype)


def stiefel_retract(W: Tensor, phi: Tensor, lr: float, *, tol: float = 1e-5) -> Tensor:
    """Use scalar retraction when valid, otherwise exact full-rank polar repair."""
    if not math.isfinite(lr) or lr < 0:
        raise ValueError("lr must be finite and nonnegative")
    w, direction = _stiefel_inputs(W, phi, max(tol, 1e-4))
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    with torch.autocast(device_type=w.device.type, enabled=False):
        candidate = w - lr * direction
        result = candidate / math.hypot(1., lr)
        eye = torch.eye(w.shape[1], device=w.device, dtype=w.dtype)
        if (result.T @ result - eye).norm() > tol:
            u, _, vh = torch.linalg.svd(candidate, full_matrices=False)
            result = u @ vh
    return result.to(device=W.device, dtype=W.dtype)


def stiefel_tangent_projection(W, G, max_iters=200, tol=1e-5, method="dual"):
    """Solve symmetric nuclear-norm dual; return its tangent polar subgradient.

    W must have orthonormal columns. A smoothed nuclear norm handles singular
    dual optima, where the polar subgradient is not uniquely determined.
    Raises on a nonconverged dual rather than silently returning a nontangent map.
    """
    if method == 'analytic':
        return stiefel_tangent_projection_analytic(W, G, tol=tol)
    if method != 'dual':
        raise ValueError("Unknown Stiefel method")
    if W.ndim != 2 or W.shape != G.shape or W.shape[0] < W.shape[1] or max_iters < 1 or tol <= 0:
        raise ValueError("Expected matching tall matrices and positive solver settings")
    device, dtype = W.device, W.dtype
    w, g = W.detach().cpu().double(), G.detach().cpu().double()
    if not torch.allclose(w.T @ w, torch.eye(w.shape[1], dtype=w.dtype), atol=1e-4, rtol=1e-4):
        raise ValueError("W must have orthonormal columns")
    scale = g.norm().clamp_min(1e-30)
    g = g / scale
    with torch.enable_grad():
        # For square W the symmetric part cancels at the exact dual optimum.
        # Starting there also avoids L-BFGS instability at odd-rank skew optima.
        initial = -(w.T @ g + g.T @ w) / 2 if w.shape[0] == w.shape[1] else torch.zeros(w.shape[1], w.shape[1], dtype=w.dtype)
        dual = initial.detach().requires_grad_(True)
        optimizer = torch.optim.LBFGS([dual], max_iter=max_iters, tolerance_grad=tol * 0.01,
                                     tolerance_change=1e-14, line_search_fn='strong_wolfe')
        smooth = min(1e-6, tol * 0.01)
        def closure():
            optimizer.zero_grad()
            z = g + w @ ((dual + dual.T) / 2)
            value = (torch.linalg.svdvals(z).square() + smooth ** 2).sqrt().sum()
            value.backward()
            return value
        optimizer.step(closure)
    with torch.no_grad():
        u, s, vh = torch.linalg.svd(g + w @ ((dual + dual.T) / 2), full_matrices=False)
        direction = (u * (s / (s.square() + smooth ** 2).sqrt())) @ vh
        residual = w.T @ direction
        if (residual + residual.T).abs().max() > tol * 10:
            raise RuntimeError("Stiefel dual did not converge; increase max_iters")
        return direction.to(device=device, dtype=dtype)


def _matrix_group_layout(model, matrix, mode):
    """Build owned matrix slices; never split or concatenate protected roles."""
    eligible = {id(p) for p in matrix}
    used, layout, proxies = set(), [], []
    config = getattr(model, 'config', None)
    def add(parts):
        proxy = nn.Parameter(torch.cat([p.detach()[start:end] for p, start, end in parts], dim=0).clone())
        layout.append((proxy, parts))
        proxies.append(proxy)
    for module in model.modules():
        for qname, kname, vname in (("q_proj", "k_proj", "v_proj"), ("W_q", "W_k", "W_v"), ("wq", "wk", "wv")):
            weights = [_unwrap_weight(getattr(module, name, None)) for name in (qname, kname, vname)]
            if mode == 'joint_qk':
                q, k = weights[:2]
                if all(isinstance(p, Tensor) and id(p) in eligible and id(p) not in used for p in (q, k)):
                    if q.shape[1] != k.shape[1]:
                        raise ValueError("Joint QK requires matching input dimensions")
                    add([(q, 0, q.shape[0]), (k, 0, k.shape[0])])
                    used.update((id(q), id(k)))
            else:
                for index, p in enumerate(weights):
                    if not isinstance(p, Tensor) or id(p) not in eligible or id(p) in used:
                        continue
                    head_dim = getattr(module, 'head_dim', getattr(config, 'head_dim', None))
                    if head_dim is None:
                        heads = getattr(module, 'n_heads' if index == 0 else 'n_kv_heads', None)
                        if heads is None:
                            raise ValueError("headwise grouping requires head_dim or head counts")
                        head_dim = p.shape[0] // heads
                    if head_dim < 1 or p.shape[0] % head_dim:
                        raise ValueError("Projection rows must be divisible by head_dim")
                    for start in range(0, p.shape[0], head_dim):
                        add([(p, start, start + head_dim)])
                    used.add(id(p))
    for p in matrix:
        if id(p) not in used:
            add([(p, 0, p.shape[0])])
    return proxies, layout


class _GroupedMatrixOptimizer:
    """Synchronize real weights with serialized headwise/joint matrix states."""
    def __init__(self, optimizer, layout):
        self.optimizer, self.layout = optimizer, layout
        self.param_groups = []
        for group in optimizer.param_groups:
            originals, seen = [], set()
            proxy_ids = {id(p) for p in group['params']}
            for proxy, parts in layout:
                if id(proxy) in proxy_ids:
                    for p, _, _ in parts:
                        if id(p) not in seen:
                            originals.append(p)
                            seen.add(id(p))
            self.param_groups.append({**group, 'params': originals})

    def zero_grad(self, set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for group in self.param_groups:
            for p in group['params']:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def _sync_from_params(self) -> None:
        for proxy, parts in self.layout:
            if proxy.numel() == 0:
                continue
            proxy.copy_(torch.cat([p[start:end] for p, start, end in parts], dim=0))

    @torch.no_grad()
    def _sync_to_params(self) -> None:
        for proxy, parts in self.layout:
            offset = 0
            for p, start, end in parts:
                p[start:end].copy_(proxy[offset:offset + end - start])
                offset += end - start

    def _sync_group_meta(self, *, outer_to_inner: bool = False) -> None:
        for outer, inner in zip(self.param_groups, self.optimizer.param_groups):
            if outer_to_inner:
                inner.update({k: v for k, v in outer.items() if k != 'params'})
            else:
                outer.update({k: v for k, v in inner.items() if k != 'params'})

    @torch.no_grad()
    def step(self, closure=None, step_fraction=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._sync_group_meta(outer_to_inner=True)
        for proxy, parts in self.layout:
            if proxy.numel() == 0:
                proxy.grad = None
                continue
            proxy.copy_(torch.cat([p[start:end] for p, start, end in parts], dim=0))
            grads = [p.grad for p, _, _ in parts]
            if all(g is None for g in grads):
                proxy.grad = None
            elif any(g is None for g in grads):
                raise ValueError("Joint QK matrices must both have gradients or both be unused")
            else:
                if any(g.is_sparse for g in grads):
                    raise ValueError("Dense gradients required")
                proxy.grad = torch.cat([p.grad[start:end] for p, start, end in parts], dim=0)
        if isinstance(self.optimizer, ScheduledMuon):
            self.optimizer.step(step_fraction=step_fraction)
        else:
            self.optimizer.step()
        self._sync_to_params()
        self._sync_group_meta(outer_to_inner=False)
        return loss

    def state_dict(self):
        return {'optimizer': self.optimizer.state_dict(), 'type': type(self.optimizer).__name__,
                'layout': [[(tuple(p.shape), start, end) for p, start, end in parts] for _, parts in self.layout]}

    def load_state_dict(self, state_dict):
        expected = self.state_dict()['layout']
        if state_dict['layout'] != expected or state_dict.get('type') != type(self.optimizer).__name__:
            raise ValueError("Matrix grouping checkpoint layout mismatch")
        self.optimizer.load_state_dict(state_dict['optimizer'])
        self._sync_group_meta(outer_to_inner=False)
        self._sync_from_params()

    @torch.no_grad()
    def train(self):
        self._sync_from_params()
        if hasattr(self.optimizer, 'train'):
            self.optimizer.train()
        self._sync_to_params()
        self._sync_group_meta(outer_to_inner=False)
        return self

    @torch.no_grad()
    def eval(self):
        self._sync_from_params()
        if hasattr(self.optimizer, 'eval'):
            self.optimizer.eval()
        self._sync_to_params()
        self._sync_group_meta(outer_to_inner=False)
        return self

    @contextlib.contextmanager
    def eval_mode(self):
        if hasattr(self.optimizer, 'eval_mode'):
            self._sync_from_params()
            try:
                with self.optimizer.eval_mode():
                    self._sync_to_params()
                    self._sync_group_meta(outer_to_inner=False)
                    yield self
            finally:
                self._sync_to_params()
                self._sync_group_meta(outer_to_inner=False)
        else:
            self.eval()
            try:
                yield self
            finally:
                self.train()
