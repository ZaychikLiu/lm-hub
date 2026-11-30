"""Portable weight/activation quant-dequant experiments, not hardware kernels.

All format arithmetic uses FP32, so FP8/FP4 simulation also works on CPU/MPS.
The randomized Hadamard transform has deterministic signs and an explicit inverse.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def stochastic_round(x: Tensor, scale: Tensor, generator=None) -> Tensor:
    """Unbiased rounding to the lattice ``scale * Z`` (positive scales only)."""
    scale = torch.as_tensor(scale, device=x.device, dtype=torch.float32)
    if bool((scale <= 0).any()):
        raise ValueError("scale must be positive")
    y = x.float() / scale
    lo = y.floor()
    noise = torch.rand(y.shape, device=y.device, dtype=y.dtype, generator=generator)
    return ((lo + (noise < y - lo)) * scale).to(x.dtype)


def _signs(n: int, device) -> Tensor:
    # Fixed integer hash, independent of global RNG and host/device RNG algorithms.
    i = torch.arange(n, device=device, dtype=torch.int64)
    bits = ((i * 1103515245 + 12345) >> 16) & 1
    return bits.float() * 2 - 1


def _hadamard(x: Tensor) -> Tensor:
    n = x.shape[-1]
    y = x.float()
    h = 1
    while h < n:
        z = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a, b = z[..., 0, :], z[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape_as(y)
        h *= 2
    return y / math.sqrt(n)


def fast_hadamard_transform(x: Tensor) -> Tensor:
    """Return orthogonal RHT ``H D x``, padding the last axis to a power of 2.

    The padded axis is retained: truncation would destroy orthogonality. Inverse
    is ``D H y`` followed by trimming to the original last-axis length.
    """
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("RHT requires a nonempty last dimension")
    n = 1 << (x.shape[-1] - 1).bit_length()
    y = F.pad(x.float(), (0, n - x.shape[-1]))
    return _hadamard(y * _signs(n, x.device)).to(x.dtype)


def _e4m3(x: Tensor, stochastic: bool = False) -> Tensor:
    """Finite E4M3: subnormal spacing 2^-9, normal exponents -6..8."""
    y = x.float().clamp(-448, 448)
    magnitude = y.abs()
    exponent = torch.floor(torch.log2(magnitude.clamp_min(2.0 ** -6)))
    spacing = torch.pow(2.0, exponent - 3)
    if stochastic:
        return stochastic_round(y, spacing).clamp(-448, 448)
    return (torch.round(y / spacing) * spacing).clamp(-448, 448)


def _e2m1(x: Tensor, stochastic: bool = False) -> Tensor:
    levels = x.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    a = x.abs().clamp(max=6)
    idx = (a.unsqueeze(-1) >= levels).sum(-1).sub(1).clamp(0, 6)
    lo, hi = levels[idx], levels[idx + 1]
    if stochastic:
        use_hi = torch.rand_like(a) < (a - lo) / (hi - lo)
    else:
        # Round midpoint ties to the even encoding (IEEE-style nearest-even).
        fraction = (a - lo) / (hi - lo)
        use_hi = (fraction > .5) | ((fraction == .5) & ((idx & 1) == 1))
    return torch.where(use_hi, hi, lo) * x.sign()


def _blocks(x: Tensor, size: int) -> tuple[Tensor, int]:
    n = x.shape[-1]
    padded = F.pad(x, (0, (-n) % size))
    return padded.reshape(*x.shape[:-1], -1, size), n


def _four_over_six(x: Tensor, stochastic: bool = False, master: bool = True) -> Tensor:
    """Block-32 E2M1 compute, optionally preceded by finite E3M2 master rounding.

    E3M2 uses bias 3, subnormal spacing 1/16 and maximum 28. Separate
    power-of-two scales model master storage and compute; no state is mutated.
    """
    shape = x.shape
    y = x.float().reshape(1) if x.ndim == 0 else x.float()
    blocks, width = _blocks(y, 32)
    tiny = torch.finfo(torch.float32).tiny
    if master:
        scale = torch.pow(2., torch.ceil(torch.log2(
            (blocks.abs().amax(-1, keepdim=True) / 28).clamp_min(tiny))).clamp(-127, 127))
        value = (blocks / scale).clamp(-28, 28)
        spacing = torch.pow(2., value.abs().clamp_min(.25).log2().floor() - 2)
        value = (stochastic_round(value, spacing) if stochastic
                 else torch.round(value / spacing) * spacing)
        blocks = value.clamp(-28, 28) * scale
    scale = torch.pow(2., torch.ceil(torch.log2(
        (blocks.abs().amax(-1, keepdim=True) / 6).clamp_min(tiny))).clamp(-127, 127))
    return (_e2m1(blocks / scale, stochastic) * scale).flatten(-2)[..., :width].reshape(shape).to(x.dtype)


def apply_2_4_sparsity(tensor: Tensor) -> Tensor:
    """Keep the two largest magnitudes in each last-axis block of four.

    Returns a new tensor; selected zeros stay zero. Incomplete blocks are
    rejected because padding/trimming would violate exact 2:4 selection.
    """
    if tensor.ndim == 0 or tensor.shape[-1] % 4:
        raise ValueError("2:4 sparsity requires a last dimension divisible by four")
    blocks = tensor.reshape(*tensor.shape[:-1], tensor.shape[-1] // 4, 4)
    indices = blocks.abs().topk(2, dim=-1).indices
    mask = torch.zeros_like(blocks, dtype=torch.bool).scatter_(-1, indices, True)
    return torch.where(mask, blocks, 0).reshape_as(tensor)


@torch.no_grad()
def check_odo_precision(q: Tensor, k: Tensor, v: Tensor, dO: Tensor) -> dict[str, float]:
    """Measure OdO backward bias from storing O in BF16 (round-to-nearest).

    Uses unscaled, noncausal ``softmax(Q K^T) V`` as specified by this
    diagnostic. ONLY O is cast; both row reductions accumulate in FP32.
    """
    if min(q.ndim, k.ndim, v.ndim, dO.ndim) < 2:
        raise ValueError("OdO inputs require sequence and feature dimensions")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Incompatible attention dimensions")
    if any(not x.is_floating_point() for x in (q, k, v, dO)):
        raise TypeError("OdO inputs must be floating point")
    with torch.autocast(device_type=q.device.type, enabled=False):
        output = (q.float() @ k.float().mT).softmax(-1) @ v.float()
        if output.shape != dO.shape or output.numel() == 0:
            raise ValueError("dO must match the nonempty attention output")
        reference = (output * dO.float()).sum(-1)
        truncated = (output.to(torch.bfloat16).float() * dO.float()).sum(-1)
        difference = truncated - reference
    return {"max_abs_diff": float(difference.abs().max()),
            "mean_abs_diff": float(difference.abs().mean()),
            "mean_bias": float(difference.mean())}


def quantize_dequantize(x: Tensor, mode: str, stochastic_rounding: bool = False) -> Tensor:
    """Simulate the named storage format and return the original shape/dtype.

    MX uses one power-of-two (UE8M0) scale per block. NVFP4 uses an E4M3
    block scale plus a tensor-level FP32 scale, and deliberately has no RHT.
    ``four_over_six`` rounds through E3M2 master storage before E2M1 compute;
    distortion measurement uses E2M1 alone for transient activations.
    """
    if mode == "fp32":
        return x.float()
    if mode in ("bf16", "fp16"):
        return x.to(torch.bfloat16 if mode == "bf16" else torch.float16).to(x.dtype)
    valid = {"fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six"}
    if mode not in valid:
        raise ValueError(f"Unknown precision mode: {mode}")
    if not x.is_floating_point():
        raise TypeError("quantization expects floating point input")
    if x.numel() == 0:
        return x.clone()
    if mode == "four_over_six":
        return _four_over_six(x, stochastic_rounding)
    shape, dtype = x.shape, x.dtype
    y = x.float().reshape(1) if x.ndim == 0 else x.float()
    tiny = torch.finfo(torch.float32).tiny
    if mode == "fp8_tensor":
        scale = (y.abs().amax() / 448).clamp_min(tiny)
        return (_e4m3(y / scale, stochastic_rounding) * scale).reshape(shape).to(dtype)
    original_width = y.shape[-1]
    if mode == "mxfp4_rht":
        y = fast_hadamard_transform(y)
    width = y.shape[-1]
    size = {"fp8_block": 128, "mxfp8": 32, "mxfp4_rht": 32, "nvfp4": 16}[mode]
    blocks, _ = _blocks(y, size)
    peak = blocks.abs().amax(-1, keepdim=True)
    limit = 448. if mode in ("fp8_block", "mxfp8") else 6.
    scale = (peak / limit).clamp_min(tiny)
    if mode in ("mxfp8", "mxfp4_rht"):
        scale = torch.pow(2., torch.ceil(torch.log2(scale)).clamp(-127, 127))
    elif mode == "nvfp4":
        tensor_scale = (scale.amax() / 448).clamp_min(tiny)
        scale = (_e4m3(scale / tensor_scale) * tensor_scale).clamp_min(tiny)
    q = (_e4m3(blocks / scale, stochastic_rounding) if limit == 448.
         else _e2m1(blocks / scale, stochastic_rounding))
    y = (q * scale).flatten(-2)[..., :width]
    if mode == "mxfp4_rht":
        y = (_hadamard(y) * _signs(width, y.device))[..., :original_width]
    return y.reshape(shape).to(dtype)


def _logits(output) -> Tensor:
    return output["logits"] if isinstance(output, dict) else output


def measure_precision_distortion(model, input_ids,
                                 modes=("bf16", "fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six")) -> dict[str, dict[str, float]]:
    """Evaluate quantized Linear inputs/weights without mutating any parameters.

    Norms, routers, output head, and linear-attention gates remain FP32 islands.
    This is numerical simulation; it makes no latency or hardware claims.
    """
    from .parity import compute_logit_parity
    training = [(module, module.training) for module in model.modules()]
    protected = set()
    if hasattr(model, "parameter_groups_by_role"):
        roles = model.parameter_groups_by_role()
        for role in ("embedding", "lm_head", "router", "norm_1d", "gate_1d", "memory_no_wd"):
            protected.update(id(p) for p in roles.get(role, []))
    islands = ("norm", "router", "lm_head", "beta", "decay", "dt_proj")
    candidates = [(name, module) for name, module in model.named_modules()
                  if isinstance(module, nn.Linear)
                  and id(module.weight) not in protected
                  and not any(word in name.lower() for word in islands)
                  and not ("gate" in name.lower() and any(
                      word in name.lower() for word in ("mixer", "attn", "attention")))]
    results = {}
    try:
        model.eval()
        with torch.no_grad():
            reference = _logits(model(input_ids)).float()
            for mode in modes:
                handles = []
                def simulate(module, args, output, precision=mode):
                    inputs = (_four_over_six(args[0].float(), master=False)
                              if precision == "four_over_six"
                              else quantize_dequantize(args[0].float(), precision))
                    weight = quantize_dequantize(module.weight.float(), precision)
                    bias = module.bias.float() if module.bias is not None else None
                    return F.linear(inputs, weight, bias).to(output.dtype)
                try:
                    handles = [module.register_forward_hook(simulate) for _, module in candidates]
                    candidate = _logits(model(input_ids)).float()
                    parity = compute_logit_parity(reference, candidate)
                    results[mode] = {key: parity[key] for key in
                                     ("max_abs_diff", "cosine_sim", "top20_kl", "top1_flip_rate")}
                    results[mode]["mse"] = float((reference - candidate).square().mean())
                finally:
                    for handle in handles:
                        handle.remove()
    finally:
        for module, flag in training:
            module.training = flag
    return results


def rht_protected_reduce(tensors, mode: str = "fp8_tensor", seed: int = 0) -> Tensor:
    """Sum quantized tensors in one common randomized Hadamard basis (FP32).

    Last axes are padded before rotation and trimmed only after inversion.
    Compare against ``sum(quantize_dequantize(x, mode) for x in tensors)``;
    RHT reduces outlier sensitivity, but does not guarantee lower error.
    """
    tensors = list(tensors)
    if not tensors or tensors[0].ndim == 0 or tensors[0].numel() == 0:
        raise ValueError("Expected nonempty tensors with a feature axis")
    first = tensors[0]
    if any(x.shape != first.shape or x.device != first.device or
           not x.is_floating_point() for x in tensors):
        raise ValueError("Reduction tensors must have matching shapes/devices and floating dtype")
    width = first.shape[-1]
    n = 1 << (width - 1).bit_length()
    rng = torch.Generator(device='cpu').manual_seed(seed)
    signs = (torch.randint(2, (n,), generator=rng) * 2 - 1).to(first.device).float()
    transformed = [quantize_dequantize(_hadamard(
        F.pad(x.float(), (0, n - width)) * signs), mode).float() for x in tensors]
    return (_hadamard(torch.stack(transformed).sum(0)) * signs)[..., :width]


def _quantize_sequence_v(v: Tensor, block_size: int, causal: bool) -> Tensor:
    """Sequence-axis E4M3 blocks, with power-of-two scales per feature."""
    pieces = []
    for start in range(0, v.shape[-2], block_size):
        block = v[..., start:start + block_size, :].float()
        peak = (block.abs().cummax(-2).values if causal
                else block.abs().amax(-2, keepdim=True))
        scale = torch.pow(2., (peak / 448).clamp_min(
            torch.finfo(torch.float32).tiny).log2().ceil().clamp(-127, 127))
        pieces.append(_e4m3(block / scale) * scale)
    return torch.cat(pieces, dim=-2).to(v.dtype)


def quantize_v_causal_prefix(v: Tensor, mode: str = "mxfp8", block_size: int = 16) -> Tensor:
    """Quantize [ ..., sequence, feature ] with prefix-only sequence block scales.

    Each token's scale uses only earlier tokens in its block and itself. This
    is a causal reference representation, not a shared-scale MX hardware tile.
    """
    if v.ndim < 2 or v.numel() == 0 or not v.is_floating_point():
        raise ValueError("v must be a nonempty floating sequence/feature tensor")
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be positive")
    if mode == 'fp32':
        return v.float()
    if mode != 'mxfp8':
        raise ValueError("Causal sequence quantization supports mxfp8 or fp32")
    return _quantize_sequence_v(v, block_size, causal=True)


@torch.no_grad()
def check_v_quant_causality_leak(q: Tensor, k: Tensor, v: Tensor,
                                 block_size: int = 16) -> dict[str, float]:
    """Perturb each future V token; report maximal earlier-output changes.

    Q/K stay fixed and attention is causal. The naive path shares sequence
    scales; the prefix path cannot depend on a future outlier (MatX, 2026).
    """
    quantize_v_causal_prefix(v, block_size=block_size)
    if q.ndim < 2 or k.ndim < 2 or q.shape[-2] != k.shape[-2] or k.shape[-2] != v.shape[-2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Expected matching self-attention sequence lengths and Q/K features")
    length = v.shape[-2]
    scores = q.float() @ k.float().mT / math.sqrt(q.shape[-1])
    mask = torch.ones(length, length, device=q.device, dtype=torch.bool).tril()
    probs = scores.masked_fill(~mask, -torch.inf).softmax(-1)
    base_naive = probs @ _quantize_sequence_v(v, block_size, False).float()
    base_causal = probs @ quantize_v_causal_prefix(v, block_size=block_size).float()
    naive_error, causal_error = 0., 0.
    for index in range(1, length):
        changed = v.clone()
        peak = v[..., :index + 1, :].float().abs().amax().clamp_min(1.)
        changed[..., index, :] = (peak * 1024).clamp_max(torch.finfo(v.dtype).max / 2).to(v.dtype)
        naive = probs @ _quantize_sequence_v(changed, block_size, False).float()
        causal = probs @ quantize_v_causal_prefix(changed, block_size=block_size).float()
        naive_error = max(naive_error, float((naive[..., :index, :] - base_naive[..., :index, :]).abs().max()))
        causal_error = max(causal_error, float((causal[..., :index, :] - base_causal[..., :index, :]).abs().max()))
    return {'naive_max_abs_diff': naive_error, 'causal_max_abs_diff': causal_error,
            'leak_detected': naive_error > 0.}
