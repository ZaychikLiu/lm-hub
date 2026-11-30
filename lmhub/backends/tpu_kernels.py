"""TPU/XLA sharding helpers, splash-attention reference, and static bucket padding."""
from __future__ import annotations

import importlib
import importlib.util
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .kernels import is_fake_tensor
from .tpu_xla import TPUPlan, parameter_sharding_spec, validate_tpu_plan


def build_model_sharding_map(model: nn.Module, plan: TPUPlan) -> dict[str, tuple]:
    """Map every parameter name in ``model`` to its TPU GSPMD sharding spec."""
    validate_tpu_plan(plan)
    return {
        name: parameter_sharding_spec(tuple(param.shape), plan)
        for name, param in model.named_parameters()
    }


def _reference_splash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    causal: bool = True,
    window_size: int | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    t_q, t_k = q.shape[-2], k.shape[-2]
    if t_q == 0 or t_k == 0:
        return q.new_zeros((q.shape[0], q.shape[1], t_q, v.shape[-1]))
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (q.float() @ k.float().transpose(-2, -1)) * scale

    allowed = torch.ones((t_q, t_k), dtype=torch.bool, device=q.device)
    if causal:
        allowed = allowed & torch.tril(torch.ones((t_q, t_k), dtype=torch.bool, device=q.device), diagonal=t_k - t_q)
    if window_size is not None:
        q_pos = torch.arange(t_q, device=q.device).unsqueeze(1) + (t_k - t_q)
        k_pos = torch.arange(t_k, device=q.device).unsqueeze(0)
        if causal:
            allowed = allowed & ((q_pos - k_pos) >= 0) & ((q_pos - k_pos) < window_size)
        else:
            allowed = allowed & ((q_pos - k_pos).abs() < window_size)
    if mask is not None:
        allowed = allowed & mask.to(dtype=torch.bool, device=q.device)

    probs = scores.masked_fill(~allowed, -torch.finfo(torch.float32).max).softmax(dim=-1)
    probs = probs * allowed.to(probs.dtype)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return (probs @ v.float()).to(q.dtype)


def tpu_splash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    causal: bool = True,
    window_size: int | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    """Causal (+ optional sliding window) FP32 attention with Pallas dispatch check.

    Executes the exact PyTorch FP32 reference on CPU and FakeTensor inputs.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must have shape [batch, heads, seq_len, head_dim]")
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, v batch dimensions must match")
    if q.shape[1] < 1 or k.shape[1] < 1 or k.shape[1] != v.shape[1]:
        raise ValueError("k and v head counts must match and be positive")
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError("KV head count must divide query head count")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Incompatible q, k, v dimensions")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, v must share the same device")
    if window_size is not None and (isinstance(window_size, bool) or window_size < 1):
        raise ValueError("window_size must be a positive integer")
    if mask is not None:
        target_shape = (q.shape[0], q.shape[1], q.shape[-2], k.shape[-2])
        if mask.ndim > 4:
            raise ValueError(f"mask rank {mask.ndim} exceeds 4D attention score shape {target_shape}")
        try:
            broadcasted = torch.broadcast_shapes(tuple(mask.shape), target_shape)
        except RuntimeError as exc:
            raise ValueError(f"mask shape {tuple(mask.shape)} is not broadcastable to {target_shape}") from exc
        if broadcasted != target_shape:
            raise ValueError(f"mask shape {tuple(mask.shape)} expands beyond attention shape {target_shape}")

    if q.shape[1] != k.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

    if not is_fake_tensor(q, k, v) and q.device.type == "xla" and mask is None:
        has_pallas = (
            importlib.util.find_spec("jax.experimental.pallas") is not None
            and importlib.util.find_spec("torch_xla.experimental.custom_kernel") is not None
        )
        if has_pallas:
            custom_kernel = importlib.import_module("torch_xla.experimental.custom_kernel")
            splash_fn = getattr(custom_kernel, "tpu_splash_attention", None)
            if callable(splash_fn):
                return splash_fn(q.float(), k.float(), v.float(), causal=causal, window_size=window_size).to(q.dtype)

    return _reference_splash_attention(q, k, v, causal=causal, window_size=window_size, mask=mask)


def pad_to_xla_bucket(
    tensor: Tensor,
    buckets: tuple[int, ...] = (128, 256, 512, 1024, 2048),
    dim: int = -1,
) -> tuple[Tensor, int]:
    """Pad ``tensor`` along ``dim`` to the smallest bucket >= size to limit XLA recompilations."""
    if not buckets or any(isinstance(b, bool) or not isinstance(b, int) or b < 1 for b in buckets):
        raise ValueError("buckets must be a nonempty tuple of positive integers")
    if tensor.ndim == 0:
        raise ValueError("Cannot bucket-pad a scalar tensor")
    norm_dim = dim if dim >= 0 else tensor.ndim + dim
    if not 0 <= norm_dim < tensor.ndim:
        raise ValueError(f"dim {dim} out of range for tensor with {tensor.ndim} dims")

    size = int(tensor.shape[norm_dim])
    sorted_buckets = sorted(buckets)
    target = next((b for b in sorted_buckets if b >= size), size)
    pad_len = target - size
    if pad_len == 0:
        return tensor, size
    pad_spec = [0] * (2 * (tensor.ndim - 1 - norm_dim)) + [0, pad_len]
    return F.pad(tensor, pad_spec), size
