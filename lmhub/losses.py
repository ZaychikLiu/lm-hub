"""Fixed-shape language-model scoring rules and logit softcaps."""
from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F


def apply_softcap(logits: Tensor, cap: float, mode: str = "tanh") -> Tensor:
    if cap <= 0:
        return logits
    if mode == "tanh":
        return cap * torch.tanh(logits / cap)
    if mode == "isru":
        return cap * logits * torch.rsqrt(logits.square() + cap * cap)
    raise ValueError(f"Unknown softcap mode: {mode}")


def entmax_probs(logits: Tensor, alpha: float = 1.5, n_iters: int = 40) -> Tensor:
    """Return alpha-entmax probabilities over the final (vocabulary) axis."""
    if not 1.0 < alpha <= 2.0:
        raise ValueError("entmax requires 1 < alpha <= 2")
    if n_iters < 1:
        raise ValueError("n_iters must be positive")
    scaled = (logits - logits.amax(dim=-1, keepdim=True)) * (alpha - 1.0)
    lower = torch.full_like(scaled[..., :1], -1.0)
    upper = torch.zeros_like(lower)
    # Fixed iterations and tensor selection preserve shapes under FakeTensorMode.
    for _ in range(n_iters):
        threshold = (lower + upper) * 0.5
        probs = (scaled - threshold).clamp_min(0).pow(1.0 / (alpha - 1.0))
        excess = probs.sum(dim=-1, keepdim=True) > 1.0
        lower = torch.where(excess, threshold, lower)
        upper = torch.where(excess, upper, threshold)
    probs = (scaled - (lower + upper) * 0.5).clamp_min(0).pow(1.0 / (alpha - 1.0))
    return probs / probs.sum(dim=-1, keepdim=True)


class _FenchelYoungTsallis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat_logits, flat_targets, alpha):
        z = flat_logits.float()
        q = entmax_probs(z, alpha)
        z_y = z.gather(-1, flat_targets.unsqueeze(-1)).squeeze(-1)
        entropy = (1.0 - q.pow(alpha).sum(-1)) / (alpha * (alpha - 1.0))
        ctx.save_for_backward(q, flat_targets)
        # The conjugate includes POSITIVE entropy, giving gradient q - e_y.
        return entropy + (q * z).sum(-1) - z_y

    @staticmethod
    def backward(ctx, grad_out):
        q, targets = ctx.saved_tensors
        grad_z = q.scatter_add(-1, targets.unsqueeze(-1), -torch.ones_like(targets.unsqueeze(-1), dtype=q.dtype))
        return grad_z * grad_out.unsqueeze(-1), None, None


def compute_lm_loss(logits: Tensor, targets: Tensor, *, mode: str = "cross_entropy",
                    alpha: float = 1.5, ignore_index: int = -100,
                    reduction: str = "mean") -> Tensor:
    """Score flattened [tokens, vocabulary] logits against [tokens] targets.

    Alternative objectives accumulate in FP32; an all-ignored batch returns zero.
    Cross entropy preserves PyTorch's native reduction semantics.
    """
    if mode == "cross_entropy":
        return F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=reduction)
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"Unknown reduction: {reduction}")
    valid = targets != ignore_index
    safe_targets = torch.where(valid, targets, 0)
    if mode == "spherical":
        if not alpha > 1.0:
            raise ValueError("spherical requires alpha > 1")
        q = F.softmax(logits.float(), dim=-1).clamp_min(1e-12)
        q_y = q.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        norm_alpha = q.pow(alpha).sum(-1).pow((alpha - 1.0) / alpha).clamp_min(1e-12)
        losses = (1.0 - q_y.pow(alpha - 1.0) / norm_alpha) / (alpha - 1.0)
    elif mode == "renyi":
        if not 0.0 < alpha < 1.0:
            raise ValueError("renyi requires 0 < alpha < 1")
        log_q = F.log_softmax(logits.float(), dim=-1)
        log_sum_q_alpha = torch.logsumexp(alpha * log_q, dim=-1)
        log_q_y = log_q.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        losses = (log_sum_q_alpha + alpha * ((alpha - 1.0) * log_q_y - log_sum_q_alpha).exp() - alpha) / (1.0 - alpha)
    elif mode == "tsallis_fy":
        losses = _FenchelYoungTsallis.apply(logits, safe_targets, alpha)
    else:
        raise ValueError(f"Unknown LM loss mode: {mode}")
    losses = losses * valid
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.sum() / valid.sum().clamp_min(1)


def output_z_loss(logits: Tensor, targets: Tensor | None = None,
                  ignore_index: int = -100) -> Tensor:
    """PaLM / OLMo-2 FP32 logsumexp(logits)^2 z-loss averaged over valid tokens."""
    z_sq = torch.logsumexp(logits.float(), dim=-1).square()
    if targets is None:
        return z_sq.mean()
    valid = targets.ne(ignore_index)
    if valid.shape != z_sq.shape:
        valid = valid.reshape(z_sq.shape)
    return (z_sq * valid).sum() / valid.sum().clamp_min(1)
