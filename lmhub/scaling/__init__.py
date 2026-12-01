"""Deterministic, CPU-only scaling-law analysis."""
from .batch_lr import (
    estimate_gradient_noise_scale,
    scale_lr_wd_for_batch_and_horizon,
)
from .megatron_bridge import (
    export_megatron_recipe,
    validate_megatron_compatibility,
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
from .universal import (
    closed_form_phi,
    fit_closed_form_phi,
    fit_universal_collapse,
    fit_universal_scaling_law,
    inverse_logit_accuracy,
    log_perplexity,
    logit_accuracy,
    make_synthetic_scaling_family,
    predict_early_stop_trajectory,
    schedule_shape,
    transform_downstream_trajectory,
)

__all__ = [
    "apply_completep_scaling",
    "apply_mup_scaling",
    "closed_form_phi",
    "effective_repeated_tokens",
    "estimate_gradient_noise_scale",
    "export_megatron_recipe",
    "fit_chinchilla_power_law",
    "fit_closed_form_phi",
    "fit_coupled_nd_law",
    "fit_data_constrained_law",
    "fit_universal_collapse",
    "fit_universal_scaling_law",
    "inference_optimal_allocation",
    "inverse_logit_accuracy",
    "log_perplexity",
    "logit_accuracy",
    "make_synthetic_scaling_family",
    "moe_effective_params",
    "predict_early_stop_trajectory",
    "run_coordinate_check",
    "scale_lr_wd_for_batch_and_horizon",
    "schedule_shape",
    "transform_downstream_trajectory",
    "validate_megatron_compatibility",
    "verify_hp_transfer_grid",
    "verify_scaling_ladder",
]
