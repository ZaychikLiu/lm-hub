"""Composable token mixers with a uniform output/auxiliary/extras contract."""
from .attention import StandardAttentionMixer, MLAMixer, YOCOCrossAttentionMixer, flashbias_absorb
from .linear import LinearAttentionMixer, neumann_triangular_inverse
from .sparse import SparseAttentionMixer
from .hybrid import build_mixer
from .modifiers import DynamicShortConv1d, TiedKVShortConv, DiffAttnV2

__all__ = ["build_mixer", "StandardAttentionMixer", "MLAMixer",
           "YOCOCrossAttentionMixer", "LinearAttentionMixer", "SparseAttentionMixer",
           "HySparse2Mixer", "flashbias_absorb", "neumann_triangular_inverse",
           "DynamicShortConv1d", "TiedKVShortConv", "DiffAttnV2"]


def __getattr__(name):
    # Optional imports stay lazy while attention implementations are assembled.
    if name in {"HySparse2Mixer"}:
        from . import attention
        return getattr(attention, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
