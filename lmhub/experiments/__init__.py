"""Deterministic synthetic benchmarks and website data export."""
from .runner import (
    make_multitask_dataset, run_isoflop_shootout, run_optimizer_shootout,
    run_parity_matrix, run_scaling_ladder_demo, run_systems_sweeps, run_full_benchmark,
)

__all__ = ["make_multitask_dataset", "run_isoflop_shootout", "run_optimizer_shootout",
           "run_parity_matrix", "run_scaling_ladder_demo", "run_systems_sweeps", "run_full_benchmark"]


def __getattr__(name):
    # Keep benchmark imports usable while optional experiment modules are loaded lazily.
    if name in {"CONJECTURE_LABS", "run_conjecture", "run_all_conjectures"}:
        from . import conjectures
        return getattr(conjectures, name)
    if name in {"ABLATION_SUITES", "run_ablation_suite", "run_all_ablation_suites"}:
        from . import ablations
        return getattr(ablations, name)
    if name in {"export_observatory_data", "run_vertical_tracks", "run_gym_demo"}:
        from . import export_data
        return getattr(export_data, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ += ["CONJECTURE_LABS", "run_conjecture", "run_all_conjectures",
            "ABLATION_SUITES", "run_ablation_suite", "run_all_ablation_suites",
            "export_observatory_data", "run_vertical_tracks", "run_gym_demo"]
