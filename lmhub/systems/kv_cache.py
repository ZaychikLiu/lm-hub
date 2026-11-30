"""Exact cache storage under explicit architecture layouts (decimal bytes).

Linear state is H x d_k x d_v with equal head dimensions, stored in FP32.
Convolution buffers, allocator padding, and runtime workspaces are excluded.
GVA-KV uses one shared key head and n_kv_heads value heads. YOCO uses a
recurrent first half and one shared GQA cache for its cross-attention half.
Replay retains per-token recurrent-state snapshots, an optional upper bound.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

from .hardware import HARDWARE_CATALOG, HardwareSpec


@dataclass
class ArchMemoryProfile:
    arch_name: str = "gqa"
    n_layers: int = 80
    d_model: int = 8192
    n_heads: int = 64
    n_kv_heads: int = 8
    head_dim: int = 128
    kv_lora_rank: int = 512
    rope_head_dim: int = 64
    window_size: int = 4096
    hybrid_global_every: int = 0
    state_bytes_per_elem: float = 4.0
    kv_bytes_per_elem: float = 2.0
    loop_repeats: int = 4
    tpa_rank: int = 2
    cache_repeats: int = 1
    share_loop_kv: bool = False


ARCHITECTURES = ("mha", "gqa", "mqa", "mla", "gva_kv", "swa", "gdn", "kda",
                 "hybrid_3_1_gdn_full", "hybrid_3_1_kda_mla",
                 "hybrid_5_1_swa_full", "yoco")
EXTENDED_ARCHITECTURES = ("tpa", "hymba", "yoco_u")
LOOP_ARCHITECTURES = ("Looped-Dense",
                 "Looped-MoE (Unshared KV)", "Looped-MoE (Shared KV)",
                 "Hybrid KDA+MLA Looped-MoE", "LatentMoE-Loop")


class CacheMemoryResult(dict):
    """Numeric mapping plus a concurrency method; callable also available by key.

    The per-sequence denominator is independent of the queried batch size.
    """
    def max_concurrency_on_hw(self, hw: HardwareSpec | str, model_weight_gb: float) -> int | float:
        if isinstance(hw, str):
            hw = HARDWARE_CATALOG[hw]
        if not math.isfinite(model_weight_gb) or model_weight_gb < 0:
            raise ValueError("model_weight_gb must be finite and nonnegative")
        available = hw.memory_gb * 1e9 - model_weight_gb * 1e9
        if available < 0:
            return 0
        per_sequence = self["total_bytes"] / self["batch_size"]
        return math.floor(available / per_sequence) if per_sequence else math.inf


def compute_cache_bytes(profile: ArchMemoryProfile, seq_len: int, batch_size: int = 1,
                        replay_ssm: bool = False) -> dict[str, Any]:
    """Return exact element-count storage and a callable capacity helper.

    Hybrid global layers are every kth layer (floor(L/k)), matching LMConfig.
    Effective bytes/token are total bytes divided by batch times sequence length.
    """
    p = profile
    for name, value, minimum in (("seq_len", seq_len, 0), ("batch_size", batch_size, 1),
                               *((n, getattr(p, n), 1) for n in
                                 ("n_layers", "d_model", "n_heads", "n_kv_heads", "head_dim", "window_size")),
                               ("kv_lora_rank", p.kv_lora_rank, 0),
                               ("rope_head_dim", p.rope_head_dim, 0),
                               ("hybrid_global_every", p.hybrid_global_every, 0),
                               ("loop_repeats", p.loop_repeats, 1),
                               ("tpa_rank", p.tpa_rank, 1),
                               ("cache_repeats", p.cache_repeats, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if p.n_heads % p.n_kv_heads:
        raise ValueError("n_kv_heads must divide n_heads")
    if any(not math.isfinite(x) or x <= 0 for x in (p.kv_bytes_per_elem, p.state_bytes_per_elem)):
        raise ValueError("element sizes must be finite and positive")
    a = "gva_kv" if p.arch_name == "gva" else p.arch_name
    if a not in ARCHITECTURES + LOOP_ARCHITECTURES + EXTENDED_ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {p.arch_name}")
    full = 2 * p.n_heads * p.head_dim * p.kv_bytes_per_elem * seq_len
    gqa = 2 * p.n_kv_heads * p.head_dim * p.kv_bytes_per_elem * seq_len
    mla = (p.kv_lora_rank + p.rope_head_dim) * p.kv_bytes_per_elem * seq_len
    state = p.n_heads * p.head_dim ** 2 * p.state_bytes_per_elem
    state *= max(1, seq_len) if replay_ssm else 1
    kv = recurrent = 0.0
    if a in {"Looped-Dense", "Looped-MoE (Unshared KV)", "LatentMoE-Loop"}:
        kv = p.n_layers * p.loop_repeats * gqa
    elif a == "Looped-MoE (Shared KV)":
        kv = p.n_layers * gqa
    elif a == "Hybrid KDA+MLA Looped-MoE":
        kv = (p.n_layers // 4) * mla
        recurrent = (p.n_layers - p.n_layers // 4) * p.loop_repeats * state
    elif a in ("gdn", "kda"):
        recurrent = p.n_layers * state
    elif a.startswith("hybrid_"):
        every = p.hybrid_global_every or (6 if a == "hybrid_5_1_swa_full" else 4)
        global_layers = p.n_layers // every
        local_layers = p.n_layers - global_layers
        kv = global_layers * (mla if a == "hybrid_3_1_kda_mla" else gqa if a == "hybrid_3_1_gdn_full" else full)
        if a == "hybrid_5_1_swa_full":
            kv += local_layers * 2 * p.n_kv_heads * p.head_dim * p.kv_bytes_per_elem * min(seq_len, p.window_size)
        else:
            recurrent = local_layers * state
    elif a == "tpa":
        # Two contextual factors per K/V: rank x heads and rank x head_dim.
        # Tensor Product Attention, arXiv:2501.06425.
        kv = p.n_layers * 2 * p.tpa_rank * (p.n_heads + p.head_dim) * p.kv_bytes_per_elem * seq_len
    elif a == "hymba":
        # Half-head analytical approximation, not the full arXiv:2411.13676 layout.
        kv = p.n_layers * gqa / 2
        recurrent = p.n_layers * state / 2
    elif a in {"yoco", "yoco_u"}:
        recurrent = (p.n_layers // 2) * state
        kv = gqa
    else:
        per_layer = {"mha": full, "gqa": gqa, "mqa": full / p.n_heads,
                     "mla": mla,
                     "gva_kv": (1 + p.n_kv_heads) * p.head_dim * p.kv_bytes_per_elem * seq_len,
                     "swa": 2 * p.n_kv_heads * p.head_dim * p.kv_bytes_per_elem * min(seq_len, p.window_size)}[a]
        kv = p.n_layers * per_layer
    if a not in LOOP_ARCHITECTURES:
        if a == "hybrid_5_1_swa_full" and p.share_loop_kv:
            global_kv = (p.n_layers // (p.hybrid_global_every or 6)) * full
            kv = global_kv + (kv - global_kv) * p.cache_repeats
        else:
            kv *= 1 if (p.share_loop_kv and a != "swa") or a == "yoco_u" else p.cache_repeats
        recurrent *= p.cache_repeats
    total = (kv + recurrent) * batch_size
    result = CacheMemoryResult(kv_bytes=float(kv * batch_size),
                              recurrent_state_bytes=float(recurrent * batch_size),
                              total_bytes=float(total), batch_size=batch_size,
                              bytes_per_token_effective=total / (seq_len * batch_size) if seq_len else 0.0)
    result["max_concurrency_on_hw"] = result.max_concurrency_on_hw
    return result


def sweep_kv_wall(seq_lens=(1024, 4096, 16384, 65536, 262144, 1048576),
                  hw_id="h100_sxm", model_scale="70b", *, architectures=None) -> dict[str, Any]:
    """Plot-ready curves; pass architectures to opt into extended cache layouts.

    The default architecture set remains stable for existing plot consumers.
    """
    scales = {"7b": (32, 4096, 32, 8, 7), "8b": (32, 4096, 32, 8, 8),
              "70b": (80, 8192, 64, 8, 70), "405b": (126, 16384, 128, 8, 405)}
    if model_scale.lower() not in scales:
        raise ValueError(f"model_scale must be one of {tuple(scales)}")
    layers, width, heads, kv_heads, params_b = scales[model_scale.lower()]
    hw = HARDWARE_CATALOG[hw_id]
    p = ArchMemoryProfile(n_layers=layers, d_model=width, n_heads=heads, n_kv_heads=kv_heads)
    lengths = list(seq_lens)
    curves = {}
    for a in ARCHITECTURES if architectures is None else architectures:
        rows = []
        for length in lengths:
            result = compute_cache_bytes(replace(p, arch_name=a), length)
            rows.append({"seq_len": length, "kv_gb": result["kv_bytes"] / 1e9,
                         "state_gb": result["recurrent_state_bytes"] / 1e9,
                         "total_gb": result["total_bytes"] / 1e9,
                         "max_concurrency": result.max_concurrency_on_hw(hw, params_b * 2)})
        curves[a] = rows
    crossovers = {}
    for linear in ("gdn", "kda"):
        state = compute_cache_bytes(replace(p, arch_name=linear), 1)["total_bytes"]
        for attention in ("mha", "gqa", "mla"):
            slope = compute_cache_bytes(replace(p, arch_name=attention), 1)["total_bytes"]
            equality = state / slope
            crossovers[f"{linear}_vs_{attention}"] = {
                "equal_seq_len": equality, "first_smaller_seq_len": math.floor(equality) + 1}
    return {"seq_lens": lengths, "curves": curves, "crossovers": crossovers,
            "hw_id": hw_id, "model_scale": model_scale, "model_weight_gb": params_b * 2,
            "weights_fit": params_b * 2 <= hw.memory_gb,
            "assumptions": "BF16 weights/KV, FP32 matrix state; per-device capacity; no workspace reserve."}
