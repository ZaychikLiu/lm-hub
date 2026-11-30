"""Local tokenization and streaming utilities with optional format dependencies."""
from .tokenizer import ByteTokenizer, load_tokenizer
from .pipeline import ShardDataset, SplitManager, pack_sequences_varlen

__all__ = ["ByteTokenizer", "load_tokenizer", "ShardDataset", "SplitManager", "pack_sequences_varlen"]

from .eval import (
    compute_pass_at_k_and_pass_pow_k,
    evaluate_bpb_and_cdf,
    evaluate_long_ppl_slope,
    evaluate_phonebook,
    evaluate_ruler_micro,
    evaluate_state_tracking_nc1,
)

__all__ += [
    "compute_pass_at_k_and_pass_pow_k", "evaluate_bpb_and_cdf",
    "evaluate_long_ppl_slope", "evaluate_phonebook", "evaluate_ruler_micro",
    "evaluate_state_tracking_nc1",
]
