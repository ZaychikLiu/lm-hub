"""Megatron-Core recipe bridge and parallelism validation for LMConfig architectures.

Translates frozen LM Hub configurations into Megatron-Core ``TransformerConfig``
parameters and CLI launch arguments without requiring ``megatron.core`` at import
time. Non-standard linear, sparse, residual, or recurrent-depth axes are explicitly
tagged under ``requires_custom_layer_spec`` rather than silently dropped.
"""
from __future__ import annotations

from typing import Any

from lmhub.models.config import LMConfig

_NATIVE_MIXERS = frozenset({"mha", "gqa", "mqa", "mla", "swa"})
_NATIVE_NORMS = frozenset({"rmsnorm", "layernorm", "zero_centered_rmsnorm"})
_NATIVE_FFNS = frozenset({"swiglu", "relu2", "geglu", "silu", "gelu", "moe", "latent_moe"})
_NATIVE_RESIDUALS = frozenset({"prenorm", "postnorm"})
_NATIVE_PES = frozenset({"rope", "partial_rope", "yarn", "nope"})


def validate_megatron_compatibility(config: LMConfig) -> dict[str, Any]:
    """Classify an ``LMConfig`` into native Megatron-Core vs custom-layer-spec axes."""
    custom_hooks: list[str] = []
    notes: list[str] = []

    if config.mixer not in _NATIVE_MIXERS:
        custom_hooks.append(f"mixer:{config.mixer}")
        notes.append(f"Mixer {config.mixer!r} requires a custom TransformerLayerSpec SelfAttention/Recurrent module.")
    if config.resolved_layer_mixers() and len(set(config.resolved_layer_mixers())) > 1:
        custom_hooks.append("hybrid_layer_schedule")
        notes.append("Heterogeneous layer_mixers schedule requires per-layer TransformerLayerSpec routing.")
    if config.norm not in _NATIVE_NORMS:
        custom_hooks.append(f"norm:{config.norm}")
    if config.ffn not in _NATIVE_FFNS:
        custom_hooks.append(f"ffn:{config.ffn}")
    if config.residual not in _NATIVE_RESIDUALS:
        custom_hooks.append(f"residual:{config.residual}")
        notes.append(f"Residual topology {config.residual!r} requires custom cross-layer skip hooks.")
    if config.pe not in _NATIVE_PES:
        custom_hooks.append(f"pe:{config.pe}")
    if config.loop_mode != "none":
        custom_hooks.append(f"loop:{config.loop_mode}")
        notes.append(f"Looped recurrence ({config.loop_mode}, repeats={config.loop_repeats}) needs a looped forward wrapper.")
    if config.memory_aug != "none":
        custom_hooks.append(f"memory:{config.memory_aug}")
    if getattr(config, "use_mtp_heads", 0):
        custom_hooks.append(f"mtp:{getattr(config, 'mtp_mode', 'parallel_linear')}")

    return {
        "schema": "lmhub-megatron-compat-v1",
        "preset": config.name,
        "config_fingerprint": config.fingerprint,
        "mode": "native_core" if not custom_hooks else "requires_custom_layer_spec",
        "native_compatible": not custom_hooks,
        "custom_hooks": custom_hooks,
        "notes": notes,
    }


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def export_megatron_recipe(
    config: LMConfig,
    *,
    tp: int = 1,
    pp: int = 1,
    ep: int = 1,
    cp: int = 1,
    global_batch_tokens: int = 1_048_576,
    seq_len: int | None = None,
    bf16: bool = True,
    sequence_parallel: bool = True,
    recompute_granularity: str = "selective",
) -> dict[str, Any]:
    """Generate a validated Megatron-Core ``TransformerConfig`` and ``pretrain_gpt.py`` CLI recipe."""
    tp = _positive_int(tp, "tp")
    pp = _positive_int(pp, "pp")
    ep = _positive_int(ep, "ep")
    cp = _positive_int(cp, "cp")
    global_batch_tokens = _positive_int(global_batch_tokens, "global_batch_tokens")
    eff_seq = config.seq_len if seq_len is None else _positive_int(seq_len, "seq_len")

    if recompute_granularity not in ("selective", "full", "none"):
        raise ValueError("recompute_granularity must be 'selective', 'full', or 'none'")

    if config.n_heads % tp != 0:
        raise ValueError(f"n_heads ({config.n_heads}) must be divisible by tp ({tp})")
    if config.n_kv_heads >= tp and config.n_kv_heads % tp != 0:
        raise ValueError(f"n_kv_heads ({config.n_kv_heads}) must be divisible by tp ({tp})")
    if config.n_layers % pp != 0:
        raise ValueError(f"n_layers ({config.n_layers}) must be divisible by pp ({pp})")
    is_moe = config.ffn in ("moe", "latent_moe")
    if is_moe and config.moe_num_experts % ep != 0:
        raise ValueError(f"moe_num_experts ({config.moe_num_experts}) must be divisible by ep ({ep})")
    if not is_moe and ep != 1:
        raise ValueError(f"ep={ep} requested for non-MoE architecture {config.name!r}")
    if cp > 1 and eff_seq % (2 * cp) != 0:
        raise ValueError(f"seq_len ({eff_seq}) must be divisible by 2 * cp ({2 * cp}) for Context Parallelism")
    if global_batch_tokens % eff_seq != 0:
        raise ValueError(f"global_batch_tokens ({global_batch_tokens}) must be divisible by seq_len ({eff_seq})")

    global_batch_size = global_batch_tokens // eff_seq
    norm_name = "RMSNorm" if "rms" in config.norm else "LayerNorm"
    pos_type = "none" if config.pe == "nope" else "rope"
    activation_name = "relu_squared" if config.ffn == "relu2" else ("gegelu" if config.ffn == "geglu" else "swiglu")

    transformer_config: dict[str, Any] = {
        "num_layers": config.n_layers,
        "hidden_size": config.d_model,
        "ffn_hidden_size": config.d_ff,
        "num_attention_heads": config.n_heads,
        "num_query_groups": config.n_kv_heads,
        "kv_channels": config.head_dim,
        "seq_length": eff_seq,
        "normalization": norm_name,
        "activation_func": activation_name,
        "add_bias_linear": False,
        "position_embedding_type": pos_type,
        "rotary_base": float(config.rope_base),
        "bf16": bool(bf16),
        "tensor_model_parallel_size": tp,
        "pipeline_model_parallel_size": pp,
        "expert_model_parallel_size": ep,
        "context_parallel_size": cp,
        "sequence_parallel": bool(sequence_parallel and tp > 1),
        "recompute_granularity": None if recompute_granularity == "none" else recompute_granularity,
    }
    if config.mixer == "mla":
        transformer_config["multi_latent_attention"] = True
        transformer_config["kv_lora_rank"] = int(config.kv_lora_rank)
        transformer_config["q_lora_rank"] = int(config.q_lora_rank)
    if config.mixer == "swa":
        transformer_config["window_size"] = int(config.window_size)
    if is_moe:
        transformer_config["num_moe_experts"] = int(config.moe_num_experts)
        transformer_config["moe_router_topk"] = int(config.moe_top_k)
        transformer_config["moe_router_load_balancing_type"] = (
            "none" if config.moe_balance == "aux_free" else "aux_loss"
        )
        transformer_config["moe_ffn_hidden_size"] = int(config.moe_expert_dim or config.d_ff)

    cli_args: list[str] = [
        f"--num-layers {config.n_layers}",
        f"--hidden-size {config.d_model}",
        f"--ffn-hidden-size {config.d_ff}",
        f"--num-attention-heads {config.n_heads}",
        f"--group-query-attention --num-query-groups {config.n_kv_heads}" if config.n_kv_heads != config.n_heads else "",
        f"--kv-channels {config.head_dim}",
        f"--seq-length {eff_seq}",
        f"--max-position-embeddings {eff_seq}",
        f"--global-batch-size {global_batch_size}",
        f"--normalization {norm_name}",
        "--swiglu" if activation_name == "swiglu" else "",
        "--squared-relu" if activation_name == "relu_squared" else "",
        "--disable-bias-linear",
        "--use-rotary-position-embeddings" if pos_type == "rope" else "--no-position-embedding",
        f"--rotary-base {int(config.rope_base)}" if pos_type == "rope" else "",
        "--bf16" if bf16 else "",
        f"--tensor-model-parallel-size {tp}",
        f"--pipeline-model-parallel-size {pp}",
        f"--expert-model-parallel-size {ep}" if ep > 1 else "",
        f"--context-parallel-size {cp}" if cp > 1 else "",
        "--sequence-parallel" if (sequence_parallel and tp > 1) else "",
        "--multi-latent-attention" if config.mixer == "mla" else "",
        f"--num-experts {config.moe_num_experts} --moe-router-topk {config.moe_top_k}" if is_moe else "",
    ]
    cli_args = [flag for flag in cli_args if flag]

    return {
        "schema": "lmhub-megatron-recipe-v1",
        "preset": config.name,
        "config_fingerprint": config.fingerprint,
        "compatibility": validate_megatron_compatibility(config),
        "global_batch_size": global_batch_size,
        "global_batch_tokens": global_batch_tokens,
        "transformer_config": transformer_config,
        "cli_args": cli_args,
    }
