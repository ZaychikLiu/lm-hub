"""Gradient noise scale estimation and batch/horizon LR & weight-decay scaling."""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch
from torch import Tensor


def _flatten_grad(item: Tensor | Sequence[Tensor]) -> Tensor:
    if isinstance(item, Tensor):
        return item.detach().double().reshape(-1)
    parts = [t.detach().double().reshape(-1) for t in item if t is not None]
    if not parts:
        raise ValueError("Empty gradient list in microbatch")
    return torch.cat(parts)


def estimate_gradient_noise_scale(
    microbatch_grads: Sequence[Tensor | Sequence[Tensor]] | Tensor | None = None,
    *,
    micro_batch_size: int = 1,
    small_batch_size: int | None = None,
    big_batch_size: int | None = None,
    small_grad_norm_sq: float | None = None,
    big_grad_norm_sq: float | None = None,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Estimate McCandlish et al. (2018) gradient noise scale ``B_noise = tr(Sigma) / ||G||^2``.

    Accepts either a sequence of ``K >= 2`` microbatch gradient vectors (each of size
    ``micro_batch_size``) or precomputed ``small_grad_norm_sq`` and ``big_grad_norm_sq``
    at ``small_batch_size < big_batch_size``.
    """
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    if microbatch_grads is not None:
        if isinstance(micro_batch_size, bool) or not isinstance(micro_batch_size, int) or micro_batch_size < 1:
            raise ValueError("micro_batch_size must be a positive integer")
        rows = list(microbatch_grads) if isinstance(microbatch_grads, Tensor) else list(microbatch_grads)
        if len(rows) < 2:
            raise ValueError("At least two microbatch gradients are required to estimate noise scale")
        vecs = [_flatten_grad(r) for r in rows]
        dim = vecs[0].numel()
        if dim == 0 or any(v.numel() != dim for v in vecs):
            raise ValueError("All microbatch gradients must be nonempty and match in dimension")
        stacked = torch.stack(vecs, dim=0)
        if not bool(torch.isfinite(stacked).all()):
            raise ValueError("Microbatch gradients must be finite")
        mean_grad = stacked.mean(dim=0)
        small_grad_norm_sq = float(stacked.square().sum(dim=-1).mean())
        big_grad_norm_sq = float(mean_grad.square().sum())
        small_batch_size = micro_batch_size
        big_batch_size = len(vecs) * micro_batch_size
    else:
        for name, val in (("small_batch_size", small_batch_size), ("big_batch_size", big_batch_size)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        if small_batch_size >= big_batch_size:
            raise ValueError("Require small_batch_size < big_batch_size")
        for name, val in (("small_grad_norm_sq", small_grad_norm_sq), ("big_grad_norm_sq", big_grad_norm_sq)):
            if val is None or isinstance(val, bool) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    inv_diff = (1.0 / small_batch_size) - (1.0 / big_batch_size)
    raw_trace = (float(small_grad_norm_sq) - float(big_grad_norm_sq)) / inv_diff
    raw_signal = (
        float(big_grad_norm_sq) / small_batch_size - float(small_grad_norm_sq) / big_batch_size
    ) / inv_diff
    noise_trace = max(0.0, raw_trace)
    signal_norm_sq = max(eps, raw_signal)
    b_noise = noise_trace / signal_norm_sq
    return {
        "b_noise": float(b_noise),
        "gradient_noise_scale": float(b_noise),
        "noise_trace": float(noise_trace),
        "signal_norm_sq": float(signal_norm_sq),
        "signal_to_noise_valid": bool(raw_signal > 0.0 and raw_trace >= 0.0),
        "small_batch_size": int(small_batch_size),
        "big_batch_size": int(big_batch_size),
        "efficiency_at_small": float(b_noise / (b_noise + small_batch_size)) if (b_noise + small_batch_size) > 0 else 0.0,
        "efficiency_at_big": float(b_noise / (b_noise + big_batch_size)) if (b_noise + big_batch_size) > 0 else 0.0,
        "formula": "B_noise = tr(Sigma) / ||G||^2 (McCandlish et al., 2018)",
    }


def scale_lr_wd_for_batch_and_horizon(
    base_lr: float,
    base_wd: float,
    base_batch_tokens: float,
    target_batch_tokens: float,
    *,
    base_total_tokens: float | None = None,
    target_total_tokens: float | None = None,
    base_steps: float | None = None,
    target_steps: float | None = None,
    b_noise: float | None = None,
    optimizer: str = "adamw",
    base_beta2: float = 0.95,
    horizon_rule: str = "wd_only",
) -> dict[str, Any]:
    """Scale learning rate, decoupled weight decay, and Adam beta2 across batch & horizon.

    Uses Malladi/Surge SDE scaling with optional ``b_noise`` saturation for LR,
    optional Theorem-1 symmetric horizon LR scaling (``horizon_rule`` in
    ``{"wd_only", "sqrt_t", "completep"}``), and preserves cumulative decay
    exposure ``eta * lambda * steps`` across step horizons.
    """
    for name, val in (
        ("base_lr", base_lr),
        ("base_batch_tokens", base_batch_tokens),
        ("target_batch_tokens", target_batch_tokens),
    ):
        if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if isinstance(base_wd, bool) or not math.isfinite(base_wd) or base_wd < 0:
        raise ValueError("base_wd must be finite and nonnegative")
    if not math.isfinite(base_beta2) or not 0.0 <= base_beta2 < 1.0:
        raise ValueError("base_beta2 must lie in [0, 1)")
    if b_noise is not None and (isinstance(b_noise, bool) or not math.isfinite(b_noise) or b_noise <= 0):
        raise ValueError("b_noise must be finite and positive when provided")
    if optimizer not in {"adamw", "muon", "muon_hybrid", "muonh", "pion", "sgd"}:
        raise ValueError("optimizer must be 'adamw', 'muon', 'muon_hybrid', 'muonh', 'pion', or 'sgd'")
    if horizon_rule not in {"wd_only", "sqrt_t", "completep"}:
        raise ValueError("horizon_rule must be 'wd_only', 'sqrt_t', or 'completep'")

    if base_steps is not None or target_steps is not None:
        if base_steps is None or target_steps is None:
            raise ValueError("Provide both base_steps and target_steps")
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (base_steps, target_steps)):
            raise ValueError("base_steps and target_steps must be finite and positive")
        steps_base = float(base_steps)
        steps_target = float(target_steps)
    elif base_total_tokens is not None or target_total_tokens is not None:
        if base_total_tokens is None:
            base_total_tokens = target_total_tokens
        if target_total_tokens is None:
            target_total_tokens = base_total_tokens
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (base_total_tokens, target_total_tokens)):
            raise ValueError("Token budgets must be finite and positive")
        steps_base = float(base_total_tokens) / float(base_batch_tokens)
        steps_target = float(target_total_tokens) / float(target_batch_tokens)
    else:
        # Default fixed token budget across batch change -> steps scale inversely with batch.
        steps_base = 1.0
        steps_target = float(base_batch_tokens) / float(target_batch_tokens)

    batch_ratio = float(target_batch_tokens) / float(base_batch_tokens)
    if b_noise is None:
        linear_factor = batch_ratio
    else:
        linear_factor = (target_batch_tokens * (b_noise + base_batch_tokens)) / (
            base_batch_tokens * (b_noise + target_batch_tokens)
        )
    batch_lr_scale = linear_factor if optimizer == "sgd" else math.sqrt(linear_factor)
    step_ratio = steps_base / steps_target
    horizon_ratio = step_ratio
    if horizon_rule == "wd_only":
        horizon_lr_scale = 1.0
    elif horizon_rule == "sqrt_t":
        horizon_lr_scale = math.sqrt(horizon_ratio)
    else:  # completep
        horizon_lr_scale = horizon_ratio ** (1.0 / 3.0)

    lr_scale = batch_lr_scale * horizon_lr_scale
    scaled_lr = float(base_lr) * lr_scale

    is_norm_preserving = optimizer in {"pion", "muonh"}
    if is_norm_preserving:
        wd_scale = 0.0
        scaled_wd = 0.0
        decay_exposure_ratio = 1.0
    else:
        wd_scale = step_ratio / lr_scale
        scaled_wd = float(base_wd) * wd_scale
        decay_exposure_ratio = (
            (scaled_lr * scaled_wd * steps_target) / (base_lr * base_wd * steps_base)
            if base_wd > 0
            else 1.0
        )

    scaled_beta2: float | None = None if optimizer == "pion" else float(base_beta2 ** batch_ratio)

    out: dict[str, Any] = {
        "lr": scaled_lr,
        "weight_decay": scaled_wd,
        "beta2": scaled_beta2,
        "lr_scale": float(lr_scale),
        "batch_lr_scale": float(batch_lr_scale),
        "horizon_lr_scale": float(horizon_lr_scale),
        "horizon_ratio": float(horizon_ratio),
        "horizon_rule": horizon_rule,
        "wd_scale": float(wd_scale),
        "batch_ratio": float(batch_ratio),
        "step_ratio": float(step_ratio),
        "base_steps": float(steps_base),
        "target_steps": float(steps_target),
        "cumulative_decay_exposure_ratio": float(decay_exposure_ratio),
        "optimizer": optimizer,
        "b_noise": b_noise,
        "assumptions": {
            "lr_scaling": "linear_with_gns_saturation" if optimizer == "sgd" else "sqrt_sde_with_gns_saturation",
            "horizon_rule": horizon_rule,
            "horizon_ratio": float(horizon_ratio),
            "horizon_lr_scale": float(horizon_lr_scale),
            "wd_rule": (
                "zero_weight_decay_norm_preserving_invariance"
                if is_norm_preserving
                else "invariant cumulative decay exposure lr * wd * steps"
            ),
        },
    }
    if is_norm_preserving:
        out["note"] = (
            f"Norm-preserving optimizer {optimizer!r} operates on invariant spectral/hyperball manifolds; "
            "weight_decay and wd_scale are forced to 0.0."
        )
    return out
