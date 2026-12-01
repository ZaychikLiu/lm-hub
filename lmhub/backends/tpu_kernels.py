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
                t_q, t_k = q.shape[-2], k.shape[-2]
                if t_q == 0 or t_k == 0:
                    return q.new_zeros((q.shape[0], q.shape[1], t_q, v.shape[-1]))
                if causal and t_q > t_k:
                    prefix = t_q - t_k
                    out_tail = splash_fn(
                        q[:, :, prefix:, :].float(), k.float(), v.float(), causal=True, window_size=window_size
                    ).to(q.dtype)
                    return torch.cat((q.new_zeros((q.shape[0], q.shape[1], prefix, v.shape[-1])), out_tail), dim=-2)
                return splash_fn(q.float(), k.float(), v.float(), causal=causal, window_size=window_size).to(q.dtype)

    return _reference_splash_attention(q, k, v, causal=causal, window_size=window_size, mask=mask)


def pad_to_xla_bucket(
    tensor: Tensor,
    buckets: tuple[int, ...] = (128, 256, 512, 1024, 2048),
    dim: int = -1,
    *,
    pad_value: float | int = 0,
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
    return F.pad(tensor, pad_spec, value=pad_value), size


def build_varlen_attention_mask(
    cu_seqlens: Tensor,
    total_len: int | None = None,
    *,
    causal: bool = True,
    device: torch.device | None = None,
) -> Tensor:
    """Build a static block-diagonal attention mask from packed ``cu_seqlens`` boundaries."""
    if not isinstance(cu_seqlens, Tensor) or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must be a 1D integer boundary tensor with at least two entries")
    if cu_seqlens.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("cu_seqlens must have integer dtype")
    bounds = cu_seqlens.detach().cpu().tolist()
    if bounds[0] != 0 or any(a >= b for a, b in zip(bounds, bounds[1:])):
        raise ValueError("cu_seqlens must start at 0 and increase strictly")
    active_len = int(bounds[-1])
    seq_len = active_len if total_len is None else int(total_len)
    if seq_len < active_len:
        raise ValueError("total_len must be >= cu_seqlens[-1]")
    target_device = cu_seqlens.device if device is None else device
    seg_ids = torch.full((seq_len,), -1, dtype=torch.long, device=target_device)
    for seg_idx, (start, end) in enumerate(zip(bounds, bounds[1:])):
        seg_ids[start:end] = seg_idx
    valid_q = seg_ids[:, None] >= 0
    same_seg = seg_ids[:, None] == seg_ids[None, :]
    mask = valid_q & same_seg
    if causal:
        pos = torch.arange(seq_len, device=target_device)
        mask = mask & (pos[None, :] <= pos[:, None])
    return mask


def pad_varlen_batch_to_xla_bucket(
    input_ids: Tensor,
    targets: Tensor,
    cu_seqlens: Tensor,
    buckets: tuple[int, ...] = (128, 256, 512, 1024, 2048),
    *,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Pad packed varlen ``(input_ids, targets, cu_seqlens)`` to static XLA bucket length."""
    if input_ids.shape != targets.shape or input_ids.ndim not in (1, 2):
        raise ValueError("input_ids and targets must share 1D or 2D shape")
    if input_ids.ndim == 2 and input_ids.shape[0] != 1:
        raise ValueError("varlen batches require batch dimension 1")
    seq_len = int(input_ids.shape[-1])
    bounds = cu_seqlens.detach().cpu().tolist()
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != seq_len or any(a >= b for a, b in zip(bounds, bounds[1:])):
        raise ValueError("cu_seqlens must strictly partition input_ids length")
    padded_x, orig_len = pad_to_xla_bucket(input_ids, buckets=buckets, dim=-1, pad_value=pad_token_id)
    padded_y, _ = pad_to_xla_bucket(targets, buckets=buckets, dim=-1, pad_value=ignore_index)
    target_len = int(padded_x.shape[-1])
    if target_len > orig_len:
        pad_tail = cu_seqlens.new_tensor([target_len])
        padded_cu = torch.cat((cu_seqlens, pad_tail), dim=0)
    else:
        padded_cu = cu_seqlens
    return padded_x, padded_y, padded_cu, orig_len


def prepare_tpu_varlen_batch(
    input_ids: Tensor,
    targets: Tensor,
    cu_seqlens: Tensor,
    runtime: dict,
    *,
    buckets: tuple[int, ...] = (128, 256, 512, 1024, 2048),
    pad_token_id: int = 0,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Bucket-pad a packed varlen batch and place it cleanly on the TPU mesh without batch-1 failure."""
    if runtime.get("dry_run"):
        raise ValueError("prepare_tpu_varlen_batch requires an activated TPU runtime")
    padded_x, padded_y, padded_cu, orig_len = pad_varlen_batch_to_xla_bucket(
        input_ids, targets, cu_seqlens, buckets=buckets, pad_token_id=pad_token_id
    )
    dev = runtime["device"]
    plan = runtime["plan"]
    sharding = runtime["sharding"]
    mesh = runtime["mesh"]
    x_dev = padded_x.to(dev)
    y_dev = padded_y.to(dev)
    cu_dev = padded_cu.to(dev)
    if x_dev.ndim >= 2 and x_dev.shape[0] % plan.num_devices == 0:
        spec = (("data", "fsdp"),) + (None,) * (x_dev.ndim - 1)
    else:
        spec = (None,) * x_dev.ndim
    sharding.mark_sharding(x_dev, mesh, spec)
    sharding.mark_sharding(y_dev, mesh, spec)
    return x_dev, y_dev, cu_dev, orig_len


def restore_tpu_checkpoint_state(model: nn.Module, optimizer, runtime: dict) -> None:
    """Re-shard model weights and relocate optimizer state tensors to XLA after checkpoint load."""
    if runtime.get("dry_run"):
        raise ValueError("restore_tpu_checkpoint_state requires an activated TPU runtime")
    dev = runtime["device"]
    plan = runtime["plan"]
    sharding = runtime["sharding"]
    mesh = runtime["mesh"]
    for param in model.parameters():
        if param.device != dev:
            param.data = param.data.to(dev)
        sharding.mark_sharding(param, mesh, parameter_sharding_spec(tuple(param.shape), plan))
    sub_optimizers = getattr(optimizer, "optimizers", (optimizer,))
    for sub in sub_optimizers:
        inner = getattr(sub, "optimizer", sub)
        state = getattr(inner, "state", None)
        if not isinstance(state, dict):
            continue
        for entry in state.values():
            if not isinstance(entry, dict):
                continue
            for key, val in list(entry.items()):
                if isinstance(val, Tensor) and val.device != dev:
                    entry[key] = val.to(dev)
    runtime["xla_model"].mark_step()
