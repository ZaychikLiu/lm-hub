"""Local tokenization and streaming utilities with optional format dependencies."""
from .tokenizer import ByteTokenizer, audit_tokenizer, load_tokenizer
from .pipeline import ShardDataset, SplitManager, pack_sequences_varlen
from .eval import (
    compare_against_noise_floor,
    compute_pass_at_k_and_pass_pow_k,
    evaluate_bpb_and_cdf,
    evaluate_long_ppl_slope,
    evaluate_phonebook,
    evaluate_ruler_micro,
    evaluate_state_tracking_nc1,
    min_k_percent_pp,
    paired_clustered_bootstrap,
)
from .core_eval import CORE_22_TASKS, center_core_score, evaluate_core22, evaluate_long_context
from .diagnostics import MDS6_AXES, run_mds6_diagnostics

__all__ = [
    "ByteTokenizer",
    "CORE_22_TASKS",
    "MDS6_AXES",
    "ShardDataset",
    "SplitManager",
    "audit_tokenizer",
    "center_core_score",
    "compare_against_noise_floor",
    "compute_pass_at_k_and_pass_pow_k",
    "evaluate_bpb_and_cdf",
    "evaluate_core22",
    "evaluate_long_context",
    "evaluate_long_ppl_slope",
    "evaluate_phonebook",
    "evaluate_ruler_micro",
    "evaluate_state_tracking_nc1",
    "load_tokenizer",
    "min_k_percent_pp",
    "pack_sequences_varlen",
    "paired_clustered_bootstrap",
    "run_mds6_diagnostics",
]
