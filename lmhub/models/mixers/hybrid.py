"""Mixer construction for explicit and hybrid layer schedules."""
from __future__ import annotations
from torch import nn
from ..config import LMConfig
from .attention import StandardAttentionMixer, MLAMixer, YOCOCrossAttentionMixer
from .linear import LinearAttentionMixer
from .sparse import SparseAttentionMixer


def build_mixer(config: LMConfig, layer_idx: int, mixer_type: str, pe_type: str) -> nn.Module:
    mixer_type = {"cobs_sparse": "cobs", "ham_lola": "ham", "mom_sse": "mom"}.get(mixer_type, mixer_type)
    if mixer_type in {"mha", "gqa", "mqa", "swa", "fox", "gva", "inkling_rel", "wall_attn", "multimax", "lfm2_conv", "fix", "entmax_attn", "gau_relu2", "row_l2_attn", "mova", "kv_mirror", "csa2", "ksa", "orthros", "maglev", "nha"}:
        return StandardAttentionMixer(config, layer_idx, mixer_type, pe_type)
    if mixer_type == "hysparse2":
        from .attention import HySparse2Mixer
        return HySparse2Mixer(config, layer_idx, pe_type)
    if mixer_type == "mla":
        return MLAMixer(config, layer_idx, pe_type)
    if mixer_type in {"yoco", "yoco_pp"}:
        return YOCOCrossAttentionMixer(
            config.with_updates(mixer=mixer_type, layer_mixers=(), hybrid_global_every=0),
            layer_idx, pe_type)
    if mixer_type in LinearAttentionMixer.TYPES:
        return LinearAttentionMixer(config, layer_idx, mixer_type)
    if mixer_type in {"nsa", "moba", "dsa", "qsa", "seer", "cobs"}:
        return SparseAttentionMixer(config, layer_idx, mixer_type, pe_type)
    raise ValueError(f"Unknown mixer type: {mixer_type}")
