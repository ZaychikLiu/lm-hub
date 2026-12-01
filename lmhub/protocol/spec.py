"""Immutable, fingerprinted benchmark budgets (token counts are decimal)."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from collections.abc import Sequence
import hashlib
import json
import math
from numbers import Real
from typing import Any


@dataclass(frozen=True)
class Protocol:
    name: str
    version: str
    seq_len: int
    vocab_size: int
    global_batch_tokens: int
    total_tokens: int
    optimizer: str = "muon_hybrid"
    precision: str = "fp32"
    preflight_flops_tol: float = 0.01
    cumulative_flops_tol: float = 0.02
    seed: int = 42
    eval_metrics: tuple[str, ...] = ("loss", "perplexity", "bits_per_byte")
    lr: float = 1e-3
    lr_schedule: str = "constant"
    momentum_schedule: str = "fixed"
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    data_hash: str = ""
    eval_schedule: str = "periodic"

    def __post_init__(self):
        object.__setattr__(self, "eval_metrics", tuple(self.eval_metrics))
        object.__setattr__(self, "betas", tuple(self.betas))
        for key in ("seq_len", "vocab_size", "global_batch_tokens", "total_tokens"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if self.global_batch_tokens % self.seq_len:
            raise ValueError("global_batch_tokens must be divisible by seq_len")
        if not 0 <= self.preflight_flops_tol < 1 or not 0 <= self.cumulative_flops_tol < 1:
            raise ValueError("FLOPs tolerances must lie in [0, 1)")

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def cumulative_decay_exposure(lrs: Sequence[float], wds: Sequence[float] | float) -> float:
    """Return sum(lr * weight_decay); schedules must have matching lengths."""
    if isinstance(wds, Real):
        return math.fsum(lr * wds for lr in lrs)
    if len(lrs) != len(wds):
        raise ValueError("Learning-rate and weight-decay schedules must have matching lengths")
    return math.fsum(lr * wd for lr, wd in zip(lrs, wds))


# The scaling ladder applies this same per-rung token budget to widths
# 128, 256, 512, 1024; changing a rung's model still changes its config hash.
SCALING_LADDER_WIDTHS = (128, 256, 512, 1024)
PROTOCOLS: dict[str, Protocol] = {
    "local-micro-v1": Protocol("local-micro-v1", "1", 128, 256, 1024, 32768),
    "lab-mps-v1": Protocol("lab-mps-v1", "1", 512, 4096, 4096, 1_000_000),
    "formal-50b-v1": Protocol("formal-50b-v1", "1", 2048, 50304, 524288, 49_152_000_000, precision="bf16"),
    "longctx-32k-v1": Protocol("longctx-32k-v1", "1", 32768, 4096, 32768, 16_777_216, precision="bf16"),
    "scaling-ladder-v1": Protocol("scaling-ladder-v1", "1", 512, 4096, 4096, 1_000_000),
    "nextt-reference-50b-v1": Protocol("nextt-reference-50b-v1", "1", 2048, 32768, 1_048_576, 49_152_000_000, precision="bf16"),
    "nextt-scale-2k-v1": Protocol("nextt-scale-2k-v1", "1", 2048, 32768, 524_288, 10_000_000_000, precision="bf16"),
    "t3-isoflop-v1": Protocol("t3-isoflop-v1", "1", 2048, 32768, 524_288, 10_000_000_000, precision="bf16", lr_schedule="cosine"),
    # Fixed-TPP protocols: total_tokens encodes the 125M reference rung budget;
    # larger ladder rungs scale per-rung tokens as target_tpp_active * active_params_target.
    "fixed-tpp-20-v1": Protocol("fixed-tpp-20-v1", "1", 2048, 32768, 524_288, 2_500_000_000, precision="bf16", lr_schedule="cosine"),
    "fixed-tpp-100-v1": Protocol("fixed-tpp-100-v1", "1", 2048, 32768, 524_288, 12_500_000_000, precision="bf16", lr_schedule="wsd_linear"),
}

PROTOCOL_METADATA: dict[str, dict[str, Any]] = {
    "fixed-tpp-20-v1": {
        "token_budget_scope": "per_rung",
        "target_tpp_active": 20,
        "reference_rung": "125M",
        "reference_rung_total_tokens": 2_500_000_000,
        "per_rung_tokens": {
            "125M": 2_500_000_000,
            "350M": 7_000_000_000,
            "1B": 20_000_000_000,
            "2.5B": 50_000_000_000,
        },
        "description": "Fixed 20x active-parameter tokens-per-parameter per rung with cosine LR schedule.",
    },
    "fixed-tpp-100-v1": {
        "token_budget_scope": "per_rung",
        "target_tpp_active": 100,
        "reference_rung": "125M",
        "reference_rung_total_tokens": 12_500_000_000,
        "per_rung_tokens": {
            "125M": 12_500_000_000,
            "350M": 35_000_000_000,
            "1B": 100_000_000_000,
            "2.5B": 250_000_000_000,
        },
        "description": "Fixed 100x active-parameter tokens-per-parameter per rung with WSD-linear LR schedule.",
    },
}
