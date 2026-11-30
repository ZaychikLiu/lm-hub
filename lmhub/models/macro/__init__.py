"""Composable macro-architecture primitives."""
from .residual import AttnResAggregator, HyperConnectionRouter, sinkhorn_knopp
from .moe import DenseFFN, MoEFFN, LatentMoE, build_ffn
from .looped import LoopController
from .memory import (EngramMemory, MemoryAttentionValueAug, XGramMemory,
                     ProductKeyMemory, PLEStemMemory, CartridgePrefix, OverEmbeddingMemory)

__all__ = ["AttnResAggregator", "HyperConnectionRouter", "sinkhorn_knopp", "DenseFFN",
           "MoEFFN", "LatentMoE", "build_ffn", "LoopController", "EngramMemory", "MemoryAttentionValueAug", "XGramMemory", "ProductKeyMemory", "PLEStemMemory",
           "CartridgePrefix", "OverEmbeddingMemory"]
