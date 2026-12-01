"""Portable weight/activation quant-dequant experiments, not hardware kernels.

All format arithmetic uses FP32, so FP8/FP4 simulation also works on CPU/MPS.
The randomized Hadamard transform has deterministic signs and an explicit inverse.
"""
from __future__ import annotations

import contextlib
import math
from typing import Any
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def stochastic_round(x: Tensor, scale: Tensor, generator=None) -> Tensor:
    """Unbiased rounding to the lattice ``scale * Z`` (positive finite scales only)."""
    scale = torch.as_tensor(scale, device=x.device, dtype=torch.float32)
    if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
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


def _candidate_quant_linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    protected = set()
    if hasattr(model, "parameter_groups_by_role"):
        roles = model.parameter_groups_by_role()
        for role in ("embedding", "lm_head", "router", "norm_1d", "gate_1d", "memory_no_wd"):
            protected.update(id(p) for p in roles.get(role, []))
    islands = ("norm", "router", "lm_head", "beta", "decay", "dt_proj")
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and id(module.weight) not in protected
        and not any(word in name.lower() for word in islands)
        and not ("gate" in name.lower() and any(word in name.lower() for word in ("mixer", "attn", "attention")))
    ]


def _ste_qdq(x: Tensor, mode: str, *, stochastic_rounding: bool = False) -> Tensor:
    q = (_four_over_six(x.float(), stochastic=stochastic_rounding, master=False)
         if mode == "four_over_six"
         else quantize_dequantize(x.float(), mode, stochastic_rounding=stochastic_rounding))
    return x.float() + (q - x.float()).detach()


@contextlib.contextmanager
def precision_sim_context(
    model: nn.Module,
    mode: str | None = None,
    *,
    stochastic_rounding: bool | None = None,
):
    """Temporarily simulate low-precision Linear ops via STE hooks without mutating weights."""
    cfg = getattr(model, "config", None)
    eff_mode = getattr(cfg, "precision_sim", "fp32") if mode is None else mode
    if eff_mode == "fp32":
        yield
        return
    valid = {"bf16", "fp16", "fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six"}
    if eff_mode not in valid:
        raise ValueError(f"Unknown precision mode: {eff_mode}")
    stochastic = bool(getattr(cfg, "stochastic_rounding", False)) if stochastic_rounding is None else bool(stochastic_rounding)
    candidates = _candidate_quant_linears(model)
    originals: list[tuple[nn.Linear, Any, bool]] = []

    def _make_sim_forward(mod: nn.Linear, precision: str = eff_mode, sr: bool = stochastic):
        def simulate(input_tensor: Tensor) -> Tensor:
            inputs = _ste_qdq(input_tensor, precision, stochastic_rounding=sr)
            weight = _ste_qdq(mod.weight, precision, stochastic_rounding=sr)
            bias = mod.bias.float() if mod.bias is not None else None
            return F.linear(inputs, weight, bias).to(input_tensor.dtype)
        return simulate

    try:
        for _, module in candidates:
            was_active = bool(getattr(module, "_precision_sim_active", False))
            originals.append((module, module.forward, was_active))
            module._precision_sim_active = True
            module.forward = _make_sim_forward(module)
        yield
    finally:
        for module, orig_forward, was_active in originals:
            module.forward = orig_forward
            if was_active:
                module._precision_sim_active = True
            elif hasattr(module, "_precision_sim_active"):
                delattr(module, "_precision_sim_active")


def measure_precision_distortion(model, input_ids,
                                 modes=("bf16", "fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six"),
                                 *, stochastic_rounding: bool | None = None) -> dict[str, dict[str, float]]:
    """Evaluate quantized Linear inputs/weights without mutating any parameters.

    Norms, routers, output head, and linear-attention gates remain FP32 islands.
    This is numerical simulation; it makes no latency or hardware claims.
    """
    from .parity import compute_logit_parity
    training = [(module, module.training) for module in model.modules()]
    stochastic = (bool(getattr(getattr(model, "config", None), "stochastic_rounding", False))
                  if stochastic_rounding is None else bool(stochastic_rounding))
    candidates = _candidate_quant_linears(model)
    results = {}
    try:
        model.eval()
        with torch.no_grad():
            reference = _logits(model(input_ids)).float()
            for mode in modes:
                handles = []
                def simulate(module, args, output, precision=mode, sr=stochastic):
                    inputs = (_four_over_six(args[0].float(), stochastic=sr, master=False)
                              if precision == "four_over_six"
                              else quantize_dequantize(args[0].float(), precision, stochastic_rounding=sr))
                    weight = quantize_dequantize(module.weight.float(), precision, stochastic_rounding=sr)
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


KV_QUANT_MODES = (
    "fp8_e4m3",
    "k_smooth_fp8",
    "kivi_int4",
    "kivi_int2",
    "qjl_1bit",
    "turboquant_3bit",
)
PTQ_LINEAR_MODES = ("rtn_w4a16", "awq_w4a16", "smoothquant_w8a8", "quarot_w4a4")
_TURBOQUANT_3BIT_CENTROIDS = (
    -2.1519, -1.3439, -0.7560, -0.2451,
    0.2451, 0.7560, 1.3439, 2.1519,
)


def _seeded_signs(n: int, device, seed: int) -> Tensor:
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    return (torch.randint(2, (n,), generator=rng) * 2 - 1).to(device=device, dtype=torch.float32)


def _asym_int_quant_axis(x: Tensor, bits: int, group_size: int, axis: int) -> Tensor:
    qmax = (1 << bits) - 1
    tiny = torch.finfo(torch.float32).tiny
    moved = x.float().movedim(axis, -1)
    orig_len = moved.shape[-1]
    eff_group = max(1, min(group_size, orig_len))
    groups, _ = _blocks(moved, eff_group)
    z_min = groups.amin(dim=-1, keepdim=True)
    z_max = groups.amax(dim=-1, keepdim=True)
    scale = ((z_max - z_min) / qmax).clamp_min(tiny)
    q = torch.round((groups - z_min) / scale).clamp(0, qmax)
    deq = (q * scale + z_min).flatten(-2)[..., :orig_len]
    return deq.movedim(-1, axis).to(x.dtype)


def _asym_int_quant_causal_seq(x: Tensor, bits: int, group_size: int) -> Tensor:
    """Asymmetric integer quant-dequant along sequence axis -2 using causal prefix min/max."""
    qmax = (1 << bits) - 1
    tiny = torch.finfo(torch.float32).tiny
    xf = x.float()
    seq_len = xf.shape[-2]
    eff_group = max(1, min(group_size, seq_len))
    pieces = []
    for start in range(0, seq_len, eff_group):
        block = xf[..., start:start + eff_group, :]
        z_min = block.cummin(dim=-2).values
        z_max = block.cummax(dim=-2).values
        scale = ((z_max - z_min) / qmax).clamp_min(tiny)
        q = torch.round((block - z_min) / scale).clamp(0, qmax)
        pieces.append(q * scale + z_min)
    return torch.cat(pieces, dim=-2).to(x.dtype)


def _causal_prefix_mean(x: Tensor) -> Tensor:
    """Running prefix mean along sequence axis -2 so token t never sees t' > t."""
    seq_len = x.shape[-2]
    counts_shape = [1] * x.ndim
    counts_shape[-2] = seq_len
    counts = torch.arange(1, seq_len + 1, device=x.device, dtype=x.dtype).reshape(counts_shape)
    return x.cumsum(dim=-2) / counts


def _quantize_kv_single(
    x: Tensor, mode: str, is_key: bool, group_size: int, seed: int, *, causal: bool = True,
) -> Tensor:
    xf = x.float()
    tiny = torch.finfo(torch.float32).tiny
    if mode == "fp8_e4m3":
        scale = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(tiny)
        return (_e4m3(xf / scale) * scale).to(x.dtype)
    if mode == "k_smooth_fp8":
        if is_key:
            mu = _causal_prefix_mean(xf) if causal else xf.mean(dim=-2, keepdim=True)
            res = xf - mu
            scale = (res.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(tiny)
            return (mu + _e4m3(res / scale) * scale).to(x.dtype)
        scale = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(tiny)
        return (_e4m3(xf / scale) * scale).to(x.dtype)
    if mode in ("kivi_int4", "kivi_int2"):
        bits = 4 if mode == "kivi_int4" else 2
        # KIVI quantizes K per-channel (sequence axis -2) and V per-token (feature axis -1).
        if is_key:
            if causal:
                return _asym_int_quant_causal_seq(xf, bits=bits, group_size=group_size).to(x.dtype)
            return _asym_int_quant_axis(xf, bits=bits, group_size=group_size, axis=-2).to(x.dtype)
        return _asym_int_quant_axis(xf, bits=bits, group_size=group_size, axis=-1).to(x.dtype)
    d = xf.shape[-1]
    n = 1 << (d - 1).bit_length()
    signs = _seeded_signs(n, xf.device, seed + (0 if is_key else 17))
    if mode == "qjl_1bit":
        mu = (_causal_prefix_mean(xf) if causal else xf.mean(dim=-2, keepdim=True)) if is_key else 0.0
        centered = xf - mu
        norm = centered.norm(dim=-1, keepdim=True)
        padded = F.pad(centered, (0, n - d))
        rot = _hadamard(padded * signs)
        sketch = torch.where(rot >= 0, 1.0, -1.0)
        scale = norm * math.sqrt(math.pi / (2.0 * n))
        recon = (_hadamard(sketch * scale) * signs)[..., :d]
        recon = torch.where(norm > 0, recon, torch.zeros_like(recon))
        return (mu + recon).to(x.dtype)
    if mode == "turboquant_3bit":
        norm = xf.norm(dim=-1, keepdim=True)
        padded = F.pad(xf, (0, n - d))
        rot = _hadamard(padded * signs)
        std = (rot.norm(dim=-1, keepdim=True) / math.sqrt(n)).clamp_min(tiny)
        z = rot / std
        centroids = xf.new_tensor(_TURBOQUANT_3BIT_CENTROIDS)
        idx = (z.unsqueeze(-1) - centroids).abs().argmin(dim=-1)
        q_rot = centroids[idx] * std
        recon = (_hadamard(q_rot) * signs)[..., :d]
        return torch.where(norm > 0, recon, torch.zeros_like(recon)).to(x.dtype)
    raise ValueError(f"Unknown KV quantization mode: {mode!r}")


def quantize_kv_cache(
    k: Tensor,
    v: Tensor | str | None = None,
    mode: str = "fp8_e4m3",
    *,
    group_size: int = 32,
    seed: int = 0,
    causal: bool = True,
) -> tuple[Tensor, Tensor] | Tensor:
    """Quantize/dequantize KV cache tensors under KV compression algorithms.

    When ``causal=True`` (the default), sequence-axis statistics for keys
    (K-smoothing means and KIVI channel min/max) use strictly causal prefix
    statistics so future tokens ``t' > t`` never leak into past tokens.
    """
    if isinstance(v, str):
        mode = v
        v_tensor = None
    else:
        v_tensor = v
    if mode not in KV_QUANT_MODES:
        raise ValueError(f"Unknown KV quantization mode: {mode!r}; expected one of {KV_QUANT_MODES}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if not k.is_floating_point() or k.ndim < 2 or k.numel() == 0:
        raise ValueError("k must be a nonempty floating-point tensor with ndim >= 2")
    kq = _quantize_kv_single(k, mode, is_key=True, group_size=group_size, seed=seed, causal=causal)
    if v_tensor is None:
        return kq
    if not v_tensor.is_floating_point() or v_tensor.ndim < 2 or v_tensor.numel() == 0:
        raise ValueError("v must be a nonempty floating-point tensor with ndim >= 2")
    if k.shape[:-1] != v_tensor.shape[:-1]:
        raise ValueError("k and v must share batch/head/sequence leading dimensions")
    vq = _quantize_kv_single(v_tensor, mode, is_key=False, group_size=group_size, seed=seed, causal=causal)
    return kq, vq


@torch.no_grad()
def measure_kv_quant_distortion(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    modes: tuple[str, ...] = KV_QUANT_MODES,
    *,
    causal: bool = True,
    group_size: int = 32,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Measure KV-cache quantization distortion against FP32 causal/noncausal attention."""
    if any(not isinstance(t, Tensor) or not t.is_floating_point() or t.ndim < 2 or t.numel() == 0 for t in (q, k, v)):
        raise ValueError("q, k, v must be nonempty floating-point tensors with ndim >= 2")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2] or q.shape[:-2] != k.shape[:-2]:
        raise ValueError("Incompatible attention Q/K/V dimensions")
    tq, tk = q.shape[-2], k.shape[-2]
    scale = 1.0 / math.sqrt(q.shape[-1])
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf, vf = q.float(), k.float(), v.float()
        if causal:
            row = torch.arange(tq, device=q.device) + tk - tq
            col = torch.arange(tk, device=q.device)
            mask = col[None, :] <= row[:, None]
        else:
            mask = torch.ones((tq, tk), device=q.device, dtype=torch.bool)
        scores_ref = (qf @ kf.mT) * scale
        scores_ref_masked = scores_ref.masked_fill(~mask, -torch.inf)
        probs_ref = scores_ref_masked.softmax(-1)
        out_ref = probs_ref @ vf
        k_norm = kf.norm().clamp_min(1e-12)
        v_norm = vf.norm().clamp_min(1e-12)
        results: dict[str, dict[str, float]] = {}
        for mode in modes:
            kq, vq = quantize_kv_cache(kf, vf, mode=mode, group_size=group_size, seed=seed, causal=causal)
            kqf, vqf = kq.float(), vq.float()
            scores_q = (qf @ kqf.mT) * scale
            probs_q = scores_q.masked_fill(~mask, -torch.inf).softmax(-1)
            out_q = probs_q @ vqf
            active_scores_diff = (scores_q - scores_ref).masked_select(mask)
            kl = (probs_ref * (probs_ref.clamp_min(1e-20).log() - probs_q.clamp_min(1e-20).log())).sum(-1).mean().clamp_min(0.0)
            cos = F.cosine_similarity(out_ref.reshape(-1, out_ref.shape[-1]), out_q.reshape(-1, out_q.shape[-1]), dim=-1).mean()
            results[mode] = {
                "k_mse": float((kf - kqf).square().mean()),
                "v_mse": float((vf - vqf).square().mean()),
                "k_rel_error": float((kf - kqf).norm() / k_norm),
                "v_rel_error": float((vf - vqf).norm() / v_norm),
                "score_mse": float(active_scores_diff.square().mean()),
                "score_max_abs_diff": float(active_scores_diff.abs().max()),
                "attn_out_mse": float((out_ref - out_q).square().mean()),
                "attn_out_max_abs_diff": float((out_ref - out_q).abs().max()),
                "attn_out_cosine_sim": float(cos),
                "attn_kl": float(kl),
            }
        return results


def quantize_int_group(
    x: Tensor,
    bits: int = 4,
    group_size: int = 128,
    symmetric: bool = True,
    axis: int = -1,
) -> Tensor:
    """Group-wise symmetric or asymmetric integer quant-dequant along ``axis``."""
    if not isinstance(x, Tensor) or not x.is_floating_point():
        raise TypeError("quantize_int_group requires a floating-point tensor")
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError("bits must be an integer in [2, 8]")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if x.ndim == 0:
        raise ValueError("quantize_int_group requires at least 1 dimension")
    if axis < -x.ndim or axis >= x.ndim:
        raise ValueError("axis out of bounds")
    if x.numel() == 0:
        return x.clone()
    if not symmetric:
        return _asym_int_quant_axis(x, bits=bits, group_size=group_size, axis=axis)
    qmax = (1 << (bits - 1)) - 1
    tiny = torch.finfo(torch.float32).tiny
    moved = x.float().movedim(axis, -1)
    orig_len = moved.shape[-1]
    eff_group = max(1, min(group_size, orig_len))
    groups, _ = _blocks(moved, eff_group)
    scale = (groups.abs().amax(dim=-1, keepdim=True) / max(1, qmax)).clamp_min(tiny)
    q = torch.round(groups / scale).clamp(-qmax, qmax)
    deq = (q * scale).flatten(-2)[..., :orig_len]
    return deq.movedim(-1, axis).to(x.dtype)


@torch.no_grad()
def simulate_ptq_linear(
    x_or_linear: Tensor | nn.Linear,
    weight_or_x: Tensor,
    bias: Tensor | None = None,
    mode: str = "rtn_w4a16",
    *,
    group_size: int = 128,
    alpha: float | None = None,
    calib_x: Tensor | None = None,
) -> dict[str, Any]:
    """Simulate linear-layer PTQ under RTN W4A16, AWQ W4A16, SmoothQuant W8A8, or QuaRot W4A4.

    When ``calib_x`` is supplied, activation scales and AWQ alpha selection are
    computed strictly from ``calib_x`` so the evaluation input ``x`` never leaks
    into calibration scales.
    """
    if isinstance(x_or_linear, nn.Linear):
        x = weight_or_x
        weight = x_or_linear.weight
        bias = x_or_linear.bias if bias is None else bias
    else:
        x = x_or_linear
        weight = weight_or_x
    if mode not in PTQ_LINEAR_MODES:
        raise ValueError(f"Unknown PTQ mode: {mode!r}; expected one of {PTQ_LINEAR_MODES}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if not isinstance(x, Tensor) or not isinstance(weight, Tensor):
        raise TypeError("Expected Tensor inputs")
    if not x.is_floating_point() or not weight.is_floating_point():
        raise TypeError("PTQ simulation requires floating-point tensors")
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1] or x.numel() == 0 or weight.numel() == 0:
        raise ValueError("Incompatible x and weight shapes for linear projection")
    if calib_x is not None:
        if not isinstance(calib_x, Tensor) or not calib_x.is_floating_point():
            raise TypeError("calib_x must be a floating-point tensor")
        if calib_x.ndim < 1 or calib_x.shape[-1] != weight.shape[1] or calib_x.numel() == 0:
            raise ValueError("Incompatible calib_x shape for linear projection")
        if calib_x.device != x.device:
            raise ValueError("calib_x must share x device")
    if alpha is not None and (not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be finite and in [0, 1]")

    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        wf = weight.float()
        bf = bias.float() if bias is not None else None
        calib_xf = calib_x.float() if calib_x is not None else xf
        ref = F.linear(xf, wf, bf)
        in_features = wf.shape[1]

        if mode == "rtn_w4a16":
            wq = quantize_int_group(wf, bits=4, group_size=group_size, symmetric=False)
            out = F.linear(xf, wq, bf)
        elif mode == "awq_w4a16":
            s_x = calib_xf.reshape(-1, in_features).abs().mean(dim=0).clamp_min(1e-5)
            calib_ref = F.linear(calib_xf, wf, bf)
            alphas = (float(alpha),) if alpha is not None else (0.0, 0.25, 0.5, 0.75, 1.0)
            best_wq = None
            best_mse = float("inf")
            for cand_alpha in alphas:
                s = s_x.pow(cand_alpha).clamp(1e-4, 1e4)
                wq_scaled = quantize_int_group(wf * s, bits=4, group_size=group_size, symmetric=False) / s
                cand_calib = F.linear(calib_xf, wq_scaled, bf)
                cand_mse = float((calib_ref - cand_calib).square().mean())
                if cand_mse < best_mse:
                    best_mse = cand_mse
                    best_wq = wq_scaled
            assert best_wq is not None
            out = F.linear(xf, best_wq, bf)
        elif mode == "smoothquant_w8a8":
            eff_alpha = 0.5 if alpha is None else float(alpha)
            s_x = calib_xf.reshape(-1, in_features).abs().amax(dim=0).clamp_min(1e-5)
            s_w = wf.abs().amax(dim=0).clamp_min(1e-5)
            s = (s_x.pow(eff_alpha) / s_w.pow(1.0 - eff_alpha)).clamp(1e-4, 1e4)
            xq = quantize_int_group(xf / s, bits=8, group_size=in_features, symmetric=True)
            wq = quantize_int_group(wf * s, bits=8, group_size=in_features, symmetric=True)
            out = F.linear(xq, wq, bf)
        else:  # quarot_w4a4
            x_rot = fast_hadamard_transform(xf)
            w_rot = fast_hadamard_transform(wf)
            g_sz = min(group_size, x_rot.shape[-1])
            xq = quantize_int_group(x_rot, bits=4, group_size=g_sz, symmetric=True)
            wq = quantize_int_group(w_rot, bits=4, group_size=g_sz, symmetric=True)
            out = F.linear(xq, wq, bf)

        diff = ref - out
        mse = float(diff.square().mean())
        max_abs = float(diff.abs().max())
        rel_err = float(diff.norm() / ref.norm().clamp_min(1e-12))
        cos = float(F.cosine_similarity(ref.reshape(-1, ref.shape[-1]), out.reshape(-1, out.shape[-1]), dim=-1).mean())
        return {
            "output": out.to(x.dtype),
            "reference": ref.to(x.dtype),
            "mse": mse,
            "max_abs_diff": max_abs,
            "rel_error": rel_err,
            "cosine_sim": cos,
            "mode": mode,
            "scale_source": "calib" if calib_x is not None else "eval_fallback",
        }


def _ptq_batch_inputs(batch, device: torch.device) -> tuple[Tensor, Tensor | None]:
    if isinstance(batch, dict):
        x = torch.as_tensor(batch["input_ids"], device=device)
        y = batch.get("targets", batch.get("labels"))
        y_t = torch.as_tensor(y, device=device) if y is not None else None
        return x, y_t
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return torch.as_tensor(batch[0], device=device), torch.as_tensor(batch[1], device=device)
    return torch.as_tensor(batch, device=device), None


@torch.no_grad()
def eval_quantized_model(
    model: nn.Module,
    eval_batches,
    *,
    calib_batches=None,
    mode: str = "rtn_w4a16",
    group_size: int = 128,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Evaluate PTQ-simulated model cleanly without eval-set calibration leakage or weight mutation.

    Data-dependent PTQ modes (``awq_w4a16`` and ``smoothquant_w8a8``) require
    ``calib_batches`` separate from ``eval_batches``. Caller model parameters,
    training flags, and forward hooks are never permanently modified.
    """
    from .parity import compute_logit_parity

    if mode not in PTQ_LINEAR_MODES:
        raise ValueError(f"Unknown PTQ mode: {mode!r}; expected one of {PTQ_LINEAR_MODES}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if alpha is not None and (not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be finite and in [0, 1]")
    if mode in ("awq_w4a16", "smoothquant_w8a8") and calib_batches is None:
        raise ValueError(f"PTQ mode {mode!r} requires calib_batches separate from eval_batches")

    eval_list = [eval_batches] if isinstance(eval_batches, (Tensor, dict)) else list(eval_batches)
    if not eval_list:
        raise ValueError("eval_batches must be nonempty")
    calib_list = (
        None if calib_batches is None
        else ([calib_batches] if isinstance(calib_batches, (Tensor, dict)) else list(calib_batches))
    )
    if calib_list is not None and not calib_list:
        raise ValueError("calib_batches must be nonempty when provided")

    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    training_flags = [(module, module.training) for module in model.modules()]
    candidates = _candidate_quant_linears(model)
    calibrated_layers: dict[int, dict[str, Tensor]] = {}

    try:
        model.eval()
        # 1) Collect activation statistics strictly on calib_batches (never eval_batches).
        if calib_list is not None and mode in ("awq_w4a16", "smoothquant_w8a8"):
            stats: dict[int, dict[str, Any]] = {}
            calib_handles = []
            for _, mod in candidates:
                def capture_calib(m, args, output, mod_id=id(mod)):
                    xf = args[0].detach().float().reshape(-1, m.weight.shape[1])
                    if xf.numel() == 0:
                        return
                    entry = stats.setdefault(mod_id, {
                        "abs_sum": torch.zeros(xf.shape[1], device=xf.device, dtype=torch.float32),
                        "abs_max": torch.zeros(xf.shape[1], device=xf.device, dtype=torch.float32),
                        "count": 0,
                        "samples": [],
                    })
                    entry["abs_sum"].add_(xf.abs().sum(dim=0))
                    entry["abs_max"] = torch.maximum(entry["abs_max"], xf.abs().amax(dim=0))
                    entry["count"] += xf.shape[0]
                    if mode == "awq_w4a16" and sum(s.shape[0] for s in entry["samples"]) < 256:
                        entry["samples"].append(xf[:max(1, 256 - sum(s.shape[0] for s in entry["samples"]))].clone())
                calib_handles.append(mod.register_forward_hook(capture_calib))
            try:
                for batch in calib_list:
                    bx, _ = _ptq_batch_inputs(batch, device)
                    model(bx)
            finally:
                for handle in calib_handles:
                    handle.remove()

            for _, mod in candidates:
                wf = mod.weight.detach().float()
                bf = mod.bias.detach().float() if mod.bias is not None else None
                in_features = wf.shape[1]
                entry = stats.get(id(mod))
                if entry is None or entry["count"] == 0:
                    wq = quantize_int_group(wf, bits=4 if mode == "awq_w4a16" else 8, group_size=group_size, symmetric=(mode != "awq_w4a16"))
                    calibrated_layers[id(mod)] = {"wq": wq}
                elif mode == "awq_w4a16":
                    s_x = (entry["abs_sum"] / entry["count"]).clamp_min(1e-5)
                    calib_xf = torch.cat(entry["samples"], dim=0)
                    calib_ref = F.linear(calib_xf, wf, bf)
                    alphas = (float(alpha),) if alpha is not None else (0.0, 0.25, 0.5, 0.75, 1.0)
                    best_wq = None
                    best_mse = float("inf")
                    for cand_alpha in alphas:
                        s = s_x.pow(cand_alpha).clamp(1e-4, 1e4)
                        wq_scaled = quantize_int_group(wf * s, bits=4, group_size=group_size, symmetric=False) / s
                        cand_mse = float((calib_ref - F.linear(calib_xf, wq_scaled, bf)).square().mean())
                        if cand_mse < best_mse:
                            best_mse = cand_mse
                            best_wq = wq_scaled
                    assert best_wq is not None
                    calibrated_layers[id(mod)] = {"wq": best_wq}
                else:  # smoothquant_w8a8
                    eff_alpha = 0.5 if alpha is None else float(alpha)
                    s_x = entry["abs_max"].clamp_min(1e-5)
                    s_w = wf.abs().amax(dim=0).clamp_min(1e-5)
                    s = (s_x.pow(eff_alpha) / s_w.pow(1.0 - eff_alpha)).clamp(1e-4, 1e4)
                    wq = quantize_int_group(wf * s, bits=8, group_size=in_features, symmetric=True)
                    calibrated_layers[id(mod)] = {"wq": wq, "s": s}
        else:
            for _, mod in candidates:
                wf = mod.weight.detach().float()
                if mode == "rtn_w4a16":
                    calibrated_layers[id(mod)] = {"wq": quantize_int_group(wf, bits=4, group_size=group_size, symmetric=False)}
                elif mode == "quarot_w4a4":
                    w_rot = fast_hadamard_transform(wf)
                    g_sz = min(group_size, w_rot.shape[-1])
                    calibrated_layers[id(mod)] = {"wq": quantize_int_group(w_rot, bits=4, group_size=g_sz, symmetric=True)}

        # 2) Run unquantized reference evaluation on eval_batches.
        ref_logits_list: list[Tensor] = []
        for batch in eval_list:
            bx, _ = _ptq_batch_inputs(batch, device)
            ref_logits_list.append(_logits(model(bx)).float().cpu())

        # 3) Run frozen PTQ evaluation via temporary forward hooks (never modifying module weights).
        eval_handles = []
        for _, mod in candidates:
            layer_spec = calibrated_layers[id(mod)]

            def apply_ptq(m, args, output, spec=layer_spec):
                xf = args[0].float()
                bf = m.bias.float() if m.bias is not None else None
                if mode == "smoothquant_w8a8" and "s" in spec:
                    in_features = m.weight.shape[1]
                    xq = quantize_int_group(xf / spec["s"], bits=8, group_size=in_features, symmetric=True)
                    return F.linear(xq, spec["wq"], bf).to(output.dtype)
                if mode == "quarot_w4a4":
                    x_rot = fast_hadamard_transform(xf)
                    g_sz = min(group_size, x_rot.shape[-1])
                    xq = quantize_int_group(x_rot, bits=4, group_size=g_sz, symmetric=True)
                    return F.linear(xq, spec["wq"], bf).to(output.dtype)
                return F.linear(xf, spec["wq"], bf).to(output.dtype)

            eval_handles.append(mod.register_forward_hook(apply_ptq))

        cand_logits_list: list[Tensor] = []
        try:
            for batch in eval_list:
                bx, _ = _ptq_batch_inputs(batch, device)
                cand_logits_list.append(_logits(model(bx)).float().cpu())
        finally:
            for handle in eval_handles:
                handle.remove()

        ref_cat = torch.cat([t.reshape(-1, t.shape[-1]) for t in ref_logits_list], dim=0)
        cand_cat = torch.cat([t.reshape(-1, t.shape[-1]) for t in cand_logits_list], dim=0)
        parity = compute_logit_parity(ref_cat, cand_cat)
        return {
            "mode": mode,
            "max_abs_diff": parity["max_abs_diff"],
            "cosine_sim": parity["cosine_sim"],
            "top20_kl": parity["top20_kl"],
            "top1_flip_rate": parity["top1_flip_rate"],
            "mse": float((ref_cat - cand_cat).square().mean()),
            "num_quantized_layers": len(candidates),
            "calibrated_from_calib_batches": calib_list is not None,
        }
    finally:
        for module, flag in training_flags:
            module.training = flag
