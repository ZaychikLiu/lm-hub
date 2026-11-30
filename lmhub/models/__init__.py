"""Composable language models and the curated micro-scale model registry."""
from __future__ import annotations

from typing import Any

from .config import LMConfig
from .registry import PRESETS, PRESET_META, build_model, get_preset, list_presets

__all__ = [
    "LMConfig", "ModularLM", "ModularBlock", "PRESETS", "PRESET_META",
    "get_preset", "build_model", "list_presets",
]


def __getattr__(name: str) -> Any:
    # Keep configuration/registry access usable without importing torch or mixers.
    if name in {"ModularLM", "ModularBlock"}:
        from .lm import ModularBlock, ModularLM

        return {"ModularLM": ModularLM, "ModularBlock": ModularBlock}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
