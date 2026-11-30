"""Deterministic, CPU-only scaling-law analysis."""
from .isoflop import (
    fit_chinchilla_power_law,
    fit_coupled_nd_law,
    moe_effective_params,
    verify_scaling_ladder,
)

from .mup import apply_mup_scaling, run_coordinate_check

__all__ = [
    "apply_mup_scaling", "run_coordinate_check",
    'fit_chinchilla_power_law', 'fit_coupled_nd_law',
    'moe_effective_params', 'verify_scaling_ladder',
]
