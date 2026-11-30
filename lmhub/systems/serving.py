"""CPU-only serving estimates. Latencies are analytical, not measured benchmarks."""
from __future__ import annotations

import math
from typing import Any
from .hardware import HARDWARE_CATALOG


def _positive_int(name: str, value: int, *, zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be a {'nonnegative' if zero else 'positive'} integer")


def simulate_speculative_decoding(alpha: float, gamma: int, batch_size: int,
                                 hw_id: str = "h100_sxm", is_moe: bool = False,
                                 moe_top_k: int = 8, moe_experts: int = 64, *,
                                 mode: str = "standard", draft_tree_width: int | None = None) -> dict[str, Any]:
    """Expected accepted tokens and roofline speedup under independent acceptance.

    Draft is assumed to cost 10% of a target decode per proposed token. Target
    verification amortizes a weight read, but pays for all B*(gamma+1) tokens.
    Expert-union estimates assume independent uniform routing, not measured load.
    EAGLE-3 mode uses training-time-test multi-layer feature fusion conceptually;
    width w assumes acceptance 1-(1-alpha)**w and gamma*w verified draft nodes.
    This is a bounded-frontier surrogate, not a full branching-tree simulation.
    """
    # EAGLE-3 (arXiv:2503.01840) fuses multiple target-layer features.
    # Width models a bounded tree frontier: independent candidate acceptance
    # is an illustrative assumption, not a measured acceptance improvement.
    if mode not in {"standard", "eagle3"}:
        raise ValueError("mode must be standard or eagle3")
    if draft_tree_width is None:
        draft_tree_width = 4 if mode == "eagle3" else 1
    _positive_int("draft_tree_width", draft_tree_width)
    if mode == "standard" and draft_tree_width != 1:
        raise ValueError("draft_tree_width requires eagle3 mode")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    _positive_int("gamma", gamma, zero=True)
    _positive_int("batch_size", batch_size)
    _positive_int("moe_top_k", moe_top_k)
    _positive_int("moe_experts", moe_experts)
    if moe_top_k > moe_experts:
        raise ValueError("moe_top_k cannot exceed moe_experts")
    hw = HARDWARE_CATALOG[hw_id]
    branch_alpha = alpha
    if mode == "eagle3" and 0 < alpha < 1:
        alpha = -math.expm1(draft_tree_width * math.log1p(-alpha))
    proposed = gamma * draft_tree_width
    tau = float(gamma + 1) if alpha == 1 else (-math.expm1((gamma + 1) * math.log(alpha)) / (1 - alpha) if alpha else 1.0)
    def union(tokens: int) -> float:
        return float(moe_experts) if moe_top_k == moe_experts else -moe_experts * math.expm1(tokens * math.log1p(-moe_top_k / moe_experts))
    baseline_union = union(batch_size)
    verify_union = union(batch_size * (proposed + 1))
    inflation = verify_union / baseline_union if is_moe else 1.0
    # BF16 dense AI is approximately B FLOP/byte; normalise to one weight read.
    base_compute = batch_size / hw.ridge_bf16
    baseline_cost = max(1.0, base_compute)
    verify_cost = max(inflation, base_compute * (proposed + 1))
    draft_cost = 0.1 * proposed * baseline_cost
    relative_cost = (verify_cost + draft_cost) / baseline_cost
    result = {"tau": tau, "expected_tokens": tau, "acceptance_rate": float(alpha),
            "draft_overhead": draft_cost / baseline_cost,
            "verification_overhead": verify_cost / baseline_cost,
            "expert_union": verify_union if is_moe else 0.0,
            "baseline_expert_union": baseline_union if is_moe else 0.0,
            "expert_union_inflation": inflation, "relative_step_cost": relative_cost,
            "speedup": tau / relative_cost,
            "tokens_per_target_call": tau, "draft_cost_fraction": 0.1}
    if mode == "eagle3":
        result.update(mode=mode, draft_tree_width=draft_tree_width,
                      branch_acceptance_rate=branch_alpha, proposed_tokens=proposed,
                      assumptions="Multi-layer feature reuse draft head; independent candidates at each bounded-width frontier; 10% draft cost per node; no measured calibration",
                      reference="arXiv:2503.01840")
    return result


def simulate_pd_disaggregation(input_len: int, output_len: int, prefix_hit_rate: float,
                                turns: int, hw_id: str = "h100_sxm", arch: str = "gqa",
                                interconnect_gb_s: float = 400.0, *,
                                mode: str | None = None) -> dict[str, Any]:
    """Compare serial per-session latency for a fixed 8B, 32-layer reference model.

    Each turn adds input_len new prompt tokens and retains prior input/output.
    Prefix hits save recomputation of cached history, not the new prompt. PD
    transfers uncached surviving context plus newly written KV and full updated
    recurrent state; hits mean destination-resident KV.
    DCP uses two decode devices and pays a per-token reduction. These are explicit
    workload assumptions; aggregate cluster throughput is not inferred here.
    Default mode returns the original three strategies. Selecting afd also adds
    a serial attention/FFN split with activation transfers and resident KV.
    """
    from .kv_cache import ArchMemoryProfile, compute_cache_bytes
    from .roofline import analyze_roofline
    for name, value in (("input_len", input_len), ("output_len", output_len), ("turns", turns)):
        _positive_int(name, value)
    if not math.isfinite(prefix_hit_rate) or not 0 <= prefix_hit_rate <= 1:
        raise ValueError("prefix_hit_rate must be in [0, 1]")
    if not math.isfinite(interconnect_gb_s) or interconnect_gb_s <= 0:
        raise ValueError("interconnect_gb_s must be positive")
    if mode not in {None, "colocated_chunked_prefill", "pd_disaggregation", "dcp", "afd"}:
        raise ValueError("Unknown serving mode")
    HARDWARE_CATALOG[hw_id]
    profile = ArchMemoryProfile(arch_name=arch, n_layers=32, d_model=4096,
        n_heads=32, n_kv_heads=8, head_dim=128, kv_lora_rank=512,
        rope_head_dim=64, window_size=4096, hybrid_global_every=0)
    rows = []
    totals = {"colocated_chunked_prefill": 0.0, "pd_disaggregation": 0.0, "dcp": 0.0}
    if mode == "afd":
        totals["afd"] = 0.0
    total_transfer = 0.0
    for turn in range(turns):
        history = turn * (input_len + output_len)
        context = history + input_len
        prefill_tokens = max(1, math.ceil(input_len + history * (1 - prefix_hit_rate)))
        base = dict(hw_id=hw_id, arch=arch, params_active_b=8.0, params_total_b=8.0,
                    n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128)
        prefill = analyze_roofline(**base, seq_len=context)["ttft_ms"] * prefill_tokens / context
        decode = analyze_roofline(**base, seq_len=context + output_len // 2)["tpot_ms"]
        full_cache = compute_cache_bytes(profile, context)
        new_cache = compute_cache_bytes(profile, input_len)
        # Only surviving historical KV is reusable. For windowed layers, new
        # tokens overwrite min(input_len, window_size) slots even after saturation.
        # This subtraction works layerwise for full/window/hybrid/shared caches.
        reusable_kv = max(0.0, full_cache["kv_bytes"] - new_cache["kv_bytes"])
        transfer = (full_cache["kv_bytes"] - prefix_hit_rate * reusable_kv
                    + full_cache["recurrent_state_bytes"])
        transfer_ms = transfer / (interconnect_gb_s * 1e9) * 1e3
        # Chunk scheduling interference is an explicit 10% reference assumption.
        colocated = prefill * 1.1 + output_len * decode
        pd = prefill + transfer_ms + output_len * decode
        # Only attention/context work parallelises; projection/weight work remains.
        no_context = analyze_roofline(**base, seq_len=1)["tpot_ms"]
        context_part = max(0.0, decode - no_context)
        reduction_ms = 2 * 32 * 4096 * 2 / (interconnect_gb_s * 1e9) * 1e3
        dcp_decode = no_context + context_part / 2 + reduction_ms
        dcp = prefill + transfer_ms + output_len * dcp_decode
        for key, value in zip(("colocated_chunked_prefill", "pd_disaggregation", "dcp"), (colocated, pd, dcp)):
            totals[key] += value
        total_transfer += transfer
        rows.append({"turn": turn + 1, "context_tokens": context,
                     "prefill_tokens": prefill_tokens, "kv_transfer_bytes": transfer,
                     "kv_transfer_ms": transfer_ms, "prefill_ms": prefill,
                     "decode_tpot_ms": decode, "dcp_tpot_ms": dcp_decode,
                     "colocated_chunked_prefill_ms": colocated, "pd_disaggregation_ms": pd,
                     "dcp_ms": dcp})
        if mode == "afd":
            # Attention and FFN execute serially on two devices. KV stays with
            # attention; each layer sends BF16 hidden states out and back.
            activation_transfer = 2 * 32 * 4096 * 2 * (prefill_tokens + output_len)
            activation_ms = activation_transfer / (interconnect_gb_s * 1e9) * 1e3
            afd = prefill + output_len * decode + activation_ms
            totals["afd"] += afd
            rows[-1].update(afd_ms=afd, afd_activation_transfer_bytes=activation_transfer,
                            afd_activation_transfer_ms=activation_ms)
    strategies = {name: {"total_latency_ms": value, "output_tps": turns * output_len * 1000 / value,
                         "device_count": 1 if name == "colocated_chunked_prefill" else (3 if name == "dcp" else 2)}
                  for name, value in totals.items()}
    result = {"strategies": strategies, "turns": rows, "io_ratio": input_len / output_len,
            "total_kv_transfer_bytes": total_transfer, "total_kv_transfer_gb": total_transfer / 1e9,
            "total_kv_transfer_ms": total_transfer / (interconnect_gb_s * 1e9) * 1e3,
            "best_latency_strategy": min(totals, key=totals.get),
            "assumptions": ["8B BF16 reference model, 32 layers, 32 query / 8 KV heads",
                "Prefix hits refer to prior history resident at both prefill and decode",
                "Colocated chunk interference factor 1.10; DCP degree 2",
                "Serial session latency; unequal device counts, no queueing or overlap model"]}

    if mode is not None:
        result["mode"] = mode
        result["selected_strategy"] = strategies[mode]
    if mode == "afd":
        result["assumptions"].append("AFD: serial attention/FFN stages on two devices; unchanged aggregate compute cost; two BF16 hidden-state transfers per layer; KV remains on attention device")
        result["total_afd_activation_transfer_bytes"] = sum(row["afd_activation_transfer_bytes"] for row in rows)
    return result
