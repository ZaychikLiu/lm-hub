"""Transparent analytical training planner; decimal GB and ideal link bandwidths."""
from __future__ import annotations

import math
from typing import Any
from .hardware import HARDWARE_CATALOG


def plan_3d_parallelism(params_total_b: float, params_active_b: float, n_layers: int,
                        d_model: int, n_heads: int, n_kv_heads: int, seq_len: int,
                        global_batch_tokens: int, n_gpus: int, gpus_per_node: int = 8,
                        tp: int = 1, pp: int = 1, ep: int = 1, cp: int = 1,
                        cp_mode: str = "ring", optimizer: str = "muon_hybrid",
                        activation_checkpointing: bool = True, dualpipe: bool = False,
                        hw_id: str = "h100_sxm") -> dict[str, Any]:
    """Plan TP/PP/EP/CP with residual ranks used for FSDP data parallelism.

    Exact byte arithmetic is conditional on the reported model assumptions:
    BF16 weights/grads, FP32 master weights, Adam moments, 90% 2D matrices for
    Muon, and 20% shared weights for MoE. No architecture tensor inventory is
    supplied, so activation sizes, overlap and runtime are estimates.
    """
    for name, value in (("params_total_b", params_total_b), ("params_active_b", params_active_b)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if params_active_b > params_total_b:
        raise ValueError("params_active_b cannot exceed params_total_b")
    values = locals().copy()
    for name in ("n_layers", "d_model", "n_heads", "n_kv_heads", "seq_len",
                 "global_batch_tokens", "n_gpus", "gpus_per_node", "tp", "pp", "ep", "cp"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if n_gpus % (tp * pp * ep * cp):
        raise ValueError("n_gpus must be divisible by tp * pp * ep * cp")
    if n_heads % n_kv_heads or d_model % n_heads or n_heads % tp:
        raise ValueError("Require heads divisible by KV heads and TP, and d_model divisible by heads")
    if n_layers % pp:
        raise ValueError("n_layers must be divisible by pp")
    if global_batch_tokens % seq_len:
        raise ValueError("global_batch_tokens must contain whole sequences")
    if cp_mode not in ("ring", "ulysses"):
        raise ValueError("cp_mode must be ring or ulysses")
    if optimizer not in ("muon_hybrid", "adamw", "adam", "sgd"):
        raise ValueError("optimizer must be muon_hybrid, adamw, adam, or sgd")
    hw = HARDWARE_CATALOG[hw_id]
    dp = n_gpus // (tp * pp * ep * cp)
    sequences = global_batch_tokens // seq_len
    if sequences % (dp * ep):
        raise ValueError("global batch sequences must be divisible by DP times EP")
    microbatches = sequences // (dp * ep)
    warnings: list[str] = []
    if cp_mode == "ulysses" and (cp > n_kv_heads or n_kv_heads % cp):
        warnings.append("Ulysses requires CP <= n_kv_heads and n_kv_heads divisible by CP")
    if "nvl72" in hw_id and n_gpus <= 72 and pp > 1:
        warnings.append("PP unnecessary inside NVL72; prefer topology-local sharding")
    is_moe = params_active_b < params_total_b
    if is_moe and tp > 1:
        warnings.append("Never TP-shard small MoE experts; expert size is unspecified, check before using TP")
    if not is_moe and ep > 1:
        warnings.append("EP offers no weight sharding for a dense model")
    if tp > gpus_per_node:
        warnings.append("TP crosses nodes; default interconnect bandwidth overestimates throughput")
    if microbatches < pp:
        warnings.append("Too few microbatches to fill the pipeline")
    if seq_len % cp:
        warnings.append("Sequence length is not divisible by CP; padding is required")
    shared_fraction = 0.2 if is_moe else 1.0
    partitioned_b = params_total_b * (shared_fraction + (1 - shared_fraction) / ep) / (tp * pp)
    # FSDP shards persistent tensors over DP; CP ranks replicate model state.
    local_b = partitioned_b / dp
    weights = 2 * local_b
    grads = 2 * local_b
    moment_bytes = {"adamw": 8.0, "adam": 8.0, "muon_hybrid": 4.4, "sgd": 0.0}[optimizer]
    optim = (4 + moment_bytes) * local_b
    layers = n_layers // pp
    live_microbatches = min(pp, microbatches) * (2 if dualpipe else 1)
    local_tokens = math.ceil(seq_len / cp)
    # One sequence per microbatch; sequence-parallel activation storage over TP.
    saved_factor = 2.0 if activation_checkpointing else 16.0
    activations = saved_factor * 2 * local_tokens * d_model * layers * live_microbatches / tp / 1e9
    # FSDP all-gathers one layer's BF16 weights while persistent shards remain live.
    transient = (2 * partitioned_b / layers) * (1 - 1 / dp)
    total = weights + grads + optim + activations + transient
    link = hw.interconnect_bw_gb_s or hw.hbm_bw_tb_s * 1000
    def comm_ms(byte_count: float) -> float:
        return byte_count / (link * 1e9) * 1000
    # EP ranks own disjoint token shards before expert dispatch. TP and CP
    # collectives operate on these local tokens, not the entire EP group.
    local_step_tokens = global_batch_tokens / (dp * ep * cp)
    hidden_bytes = local_step_tokens * d_model * 2
    tp_comm = comm_ms(4 * layers * hidden_bytes * (tp - 1) / tp)
    cp_comm = comm_ms(4 * layers * hidden_bytes * (n_kv_heads / n_heads) * (cp - 1) / cp)
    ep_comm = comm_ms(4 * layers * hidden_bytes * (ep - 1) / ep) if is_moe else 0.0
    fsdp_comm = comm_ms(6 * partitioned_b * 1e9 * (dp - 1) / dp)
    bubble = (pp - 1) / (microbatches + pp - 1)
    if dualpipe:
        bubble *= 0.5
    train_flops = 6 * params_active_b * 1e9 * global_batch_tokens
    ideal_ms = train_flops / (n_gpus * hw.bf16_tflops * 1e12) * 1000
    # Explicit 55% compute utilisation and 50% communication overlap estimates.
    compute_ms = ideal_ms * (4 / 3 if activation_checkpointing else 1) / 0.55
    comm = tp_comm + cp_comm + ep_comm + fsdp_comm
    step = compute_ms / (1 - bubble) + 0.5 * comm
    return {"weights_gb": weights, "grads_gb": grads, "optim_gb": optim,
            "activations_gb": activations, "fsdp_transient_gb": transient,
            "total_gb": total, "fits_in_hbm": total <= hw.memory_gb,
            "tp_sp_comm_ms": tp_comm, "pp_bubble_frac": bubble,
            "ep_alltoall_ms": ep_comm, "cp_comm_ms": cp_comm, "fsdp_comm_ms": fsdp_comm,
            "mfu": ideal_ms / step, "step_time_ms": step, "dp": dp,
            "microbatches": microbatches, "local_step_tokens": local_step_tokens, "warnings": warnings,
            "assumptions": {"memory_unit": "decimal GB", "weights_bytes": 2,
                "grads_bytes": 2, "master_weights_bytes": 4,
                "optimizer_moment_bytes_per_param": moment_bytes,
                "muon_2d_fraction": 0.9, "moe_shared_fraction": shared_fraction,
                "microbatch_sequences": 1, "compute_utilization": 0.55,
                "communication_overlap": 0.5,
                "dualpipe_bubble_multiplier": 0.5 if dualpipe else 1.0,
                "scope": "Estimated activations/runtime; excludes allocator, kernels, and expert routing buffers"}}
