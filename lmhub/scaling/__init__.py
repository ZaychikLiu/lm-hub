"""Deterministic, CPU-only scaling-law analysis."""
from .batch_lr import (
    estimate_gradient_noise_scale,
    scale_lr_wd_for_batch_and_horizon,
)
from .isoflop import (
    effective_repeated_tokens,
    fit_chinchilla_power_law,
    fit_coupled_nd_law,
    fit_data_constrained_law,
    inference_optimal_allocation,
    moe_effective_params,
    verify_scaling_ladder,
)
from .mup import (
    apply_completep_scaling,
    apply_mup_scaling,
    run_coordinate_check,
    verify_hp_transfer_grid,
)

__all__ = [
    "apply_completep_scaling",
    "apply_mup_scaling",
    "effective_repeated_tokens",
    "estimate_gradient_noise_scale",
    "fit_chinchilla_power_law",
    "fit_coupled_nd_law",
    "fit_data_constrained_law",
    "inference_optimal_allocation",
    "moe_effective_params",
    "run_coordinate_check",
    "scale_lr_wd_for_batch_and_horizon",
    "verify_hp_transfer_grid",
    "verify_scaling_ladder",
]
