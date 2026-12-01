"""Fair T0-v2 HPO sweep, multi-seed CRN evaluation, and ledger helpers.

Implements matched-budget Warmup-Stable-Decay Successive Halving (WSD-SH),
Common Random Numbers (CRN) multi-seed aggregation with clustered bootstrap
confidence intervals and noise-floor checks, plus MDS-6 + FairnessLedger wiring.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import statistics
from typing import Any

from lmhub.data.diagnostics import run_mds6_diagnostics
from lmhub.data.eval import compare_against_noise_floor, paired_clustered_bootstrap
from lmhub.protocol.fairness import _CRITICAL_ALERTS, FairnessLedger, evaluate_fairness_ledger


def _finite_rank_value(val: Any, lower_is_better: bool) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return float("inf") if lower_is_better else float("-inf")
    if not math.isfinite(num):
        return float("inf") if lower_is_better else float("-inf")
    return num if lower_is_better else -num


def _is_run_healthy(run: dict[str, Any]) -> bool:
    health = run.get("health") or {}
    alerts = list(health.get("alerts") or [])
    if bool(health.get("spike_detected")) or any(str(a) in _CRITICAL_ALERTS for a in alerts):
        return False

    for entry in run.get("health_curve") or ():
        if not isinstance(entry, dict):
            continue
        if bool(entry.get("spike_detected")) or any(str(a) in _CRITICAL_ALERTS for a in (entry.get("alerts") or ())):
            return False
        gn = entry.get("pre_clip_grad_norm")
        if gn is None:
            gn = entry.get("grad_norm")
        if gn is not None:
            try:
                gn_val = float(gn)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(gn_val) or gn_val > 100.0:
                return False

    for metric_key in ("final_loss", "val_loss", "val_bpb"):
        val = run.get(metric_key)
        if val is not None:
            try:
                fval = float(val)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(fval):
                return False

    curve_losses: list[float] = []
    for pt in run.get("learning_curve") or ():
        if isinstance(pt, dict) and pt.get("train_loss") is not None:
            try:
                lv = float(pt["train_loss"])
            except (TypeError, ValueError):
                return False
            if not math.isfinite(lv):
                return False
            curve_losses.append(lv)
    if len(curve_losses) >= 4:
        med = statistics.median(curve_losses)
        if max(curve_losses) > max(5.0 * abs(med), med + 10.0):
            return False

    return True


def select_anchored_lr(
    train_fn: Callable[[float, float, int, int], dict[str, Any]],
    *,
    lr_grid: Sequence[float] = (1.5e-3, 3.0e-3, 5.0e-3, 8.0e-3),
    wd_grid: Sequence[float] = (0.01,),
    total_steps: int = 16,
    rungs: Sequence[int] | None = None,
    eta: int = 2,
    seed: int = 42,
    metric_key: str = "val_bpb",
    lower_is_better: bool = True,
    step_flops: float | None = None,
) -> dict[str, Any]:
    """Run matched-budget WSD-SH hyperparameter tuning over an ``(lr, wd)`` grid.

    Every arm shares the exact same candidate grid, rung lengths, and halving
    factor ``eta``, guaranteeing identical HPO budgets (``wsd_sh_matched=True``).
    ``train_fn`` is invoked as ``train_fn(lr, weight_decay, steps, seed)``.
    """
    candidates = [(float(lr), float(wd)) for lr in lr_grid for wd in wd_grid]
    if not candidates:
        raise ValueError("lr_grid and wd_grid must produce at least one configuration")
    if rungs is None:
        if total_steps <= 4:
            rung_list = [int(total_steps)]
        elif total_steps <= 8:
            rung_list = sorted({max(2, total_steps // 2), int(total_steps)})
        else:
            rung_list = sorted({max(4, total_steps // 3), max(6, (2 * total_steps) // 3), int(total_steps)})
    else:
        rung_list = sorted({max(1, int(r)) for r in rungs})

    eta_val = max(2, int(eta))
    active = list(candidates)
    history: list[dict[str, Any]] = []
    rung_evals = 0
    total_hpo_steps = 0
    best_entry: tuple[float, float, float, dict[str, Any]] | None = None

    for rung_idx, steps in enumerate(rung_list):
        scored: list[tuple[tuple[int, float], float, float, dict[str, Any]]] = []
        for lr, wd in active:
            rung_evals += 1
            total_hpo_steps += int(steps)
            try:
                run = train_fn(lr, wd, steps, seed)
                metric_val = float(run.get(metric_key, float("inf") if lower_is_better else float("-inf")))
                rank_val = _finite_rank_value(metric_val, lower_is_better)
                unhealthy = 0 if _is_run_healthy(run) else 1
            except (FloatingPointError, RuntimeError) as exc:
                run = {"health": {"alerts": [type(exc).__name__]}}
                metric_val = float("nan")
                rank_val = float("inf")
                unhealthy = 1
            history.append(
                {
                    "rung": rung_idx,
                    "steps": int(steps),
                    "lr": lr,
                    "weight_decay": wd,
                    metric_key: metric_val if math.isfinite(metric_val) else None,
                    "healthy": unhealthy == 0,
                }
            )
            scored.append(((unhealthy, rank_val), lr, wd, run))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        top_rank, top_lr, top_wd, top_run = scored[0]
        top_metric = float(top_run.get(metric_key, float("nan")))
        best_entry = (top_lr, top_wd, top_metric, top_run)

        if rung_idx == len(rung_list) - 1 or len(scored) == 1:
            active = [(top_lr, top_wd)]
        else:
            keep = max(1, math.ceil(len(scored) / eta_val))
            active = [(lr, wd) for _, lr, wd, _ in scored[:keep]]

    assert best_entry is not None
    best_lr, best_wd, best_metric, best_run = best_entry
    hpo_flops = float(step_flops) * total_hpo_steps if step_flops is not None else None
    return {
        "best_lr": best_lr,
        "best_weight_decay": best_wd,
        "best_metric": best_metric,
        "best_run": best_run,
        "trials_evaluated": len(candidates),
        "rung_evaluations": rung_evals,
        "total_hpo_steps": total_hpo_steps,
        "total_hpo_flops": hpo_flops,
        "rungs": rung_list,
        "hpo_schedule": "wsd_sh",
        "wsd_sh_matched": True,
        "history": history,
    }


def _extract_sample_vector(
    runs: Sequence[dict[str, Any]],
    metric_key: str,
    seeds: Sequence[int],
) -> tuple[list[float], list[int]]:
    """Build evaluation vectors and cluster IDs across CRN seeds.

    Uses per-sequence validation BPB vectors when available (and matching
    ``metric_key == 'val_bpb'``) so clustered bootstrap and z-tests reflect
    intra-seed and inter-seed variance; otherwise falls back to scalar seed scores.
    """
    if metric_key == "val_bpb" and all(isinstance(r.get("val_bpb_samples"), Sequence) and len(r["val_bpb_samples"]) > 0 for r in runs):
        vals: list[float] = []
        clusters: list[int] = []
        for seed, r in zip(seeds, runs):
            for v in r["val_bpb_samples"]:
                vals.append(float(v))
                # Cluster at seed granularity so intra-seed validation batches are not treated as independent seeds.
                clusters.append(int(seed))
        return vals, clusters
    vals = [float(r[metric_key]) for r in runs]
    clusters = [int(s) for s in seeds[: len(vals)]]
    return vals, clusters


def run_multiseed_crn(
    run_seed_fn: Callable[[int], dict[str, Any]],
    *,
    seeds: Sequence[int] = (42, 137, 2026),
    baseline_runs: Sequence[dict[str, Any]] | None = None,
    baseline_scores: Sequence[float] | None = None,
    metric_key: str = "val_bpb",
    random_chance_floor: float | None = None,
    lower_is_better: bool = True,
    n_resamples: int = 500,
    alpha: float = 0.05,
    z_threshold: float = 2.0,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Execute ``run_seed_fn`` over CRN seeds and compute CRN uncertainty stats."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    runs = [run_seed_fn(seed) for seed in seed_list]
    seed_scores = [float(r[metric_key]) for r in runs]
    mean = sum(seed_scores) / len(seed_scores)
    std = statistics.stdev(seed_scores) if len(seed_scores) >= 2 else 0.0

    cand_samples, cand_clusters = _extract_sample_vector(runs, metric_key, seed_list)

    # Confidence interval of the candidate mean itself via paired bootstrap vs 0.
    zero_ref = [0.0] * len(cand_samples)
    self_boot = paired_clustered_bootstrap(
        cand_samples,
        zero_ref,
        cluster_ids=cand_clusters,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=bootstrap_seed,
    )

    paired_boot: dict[str, Any] | None = None
    base_samples: list[float] | None = None
    if baseline_runs is not None:
        base_runs_list = list(baseline_runs)
        if base_runs_list and all("seed" in br for br in base_runs_list):
            by_seed = {int(br["seed"]): br for br in base_runs_list}
            if all(s in by_seed for s in seed_list):
                base_runs_list = [by_seed[s] for s in seed_list]
        if len(base_runs_list) == len(runs):
            base_samples, _ = _extract_sample_vector(base_runs_list, metric_key, seed_list)
    elif baseline_scores is not None:
        base_list = [float(x) for x in baseline_scores]
        if len(base_list) == len(cand_samples):
            base_samples = base_list
        elif len(base_list) == len(seed_scores) and all(
            isinstance(r.get("val_bpb_samples"), Sequence) and len(r["val_bpb_samples"]) > 0 for r in runs
        ):
            expanded: list[float] = []
            for base_val, r in zip(base_list, runs):
                expanded.extend([base_val] * len(r["val_bpb_samples"]))
            base_samples = expanded

    if base_samples is not None and len(base_samples) == len(cand_samples):
        paired_boot = paired_clustered_bootstrap(
            cand_samples,
            base_samples,
            cluster_ids=cand_clusters,
            n_resamples=n_resamples,
            alpha=alpha,
            seed=bootstrap_seed + 1,
        )

    # Noise-floor comparison prefers explicit random-chance baseline when supplied,
    # otherwise compares against paired baseline scores if multi-sample.
    noise_ref: list[float] | None = None
    if random_chance_floor is not None and math.isfinite(float(random_chance_floor)):
        noise_ref = [float(random_chance_floor)] * len(cand_samples)
    elif base_samples is not None:
        noise_ref = base_samples

    noise_stats: dict[str, Any] | None = None
    above_noise_floor = False
    if noise_ref is not None and (len(cand_samples) >= 2 or len(noise_ref) >= 2):
        noise_stats = compare_against_noise_floor(
            cand_samples,
            noise_ref,
            lower_is_better=lower_is_better,
            z_threshold=z_threshold,
        )
        above_noise_floor = bool(noise_stats["clears_noise_floor"])

    # Compute per-metric seed standard deviations when present on all seed runs.
    metric_seed_stds: dict[str, float] = {metric_key: float(std)}
    for extra_key in (
        "val_loss",
        "mqar_acc",
        "induction_acc",
        "copy_induction",
        "state_tracking",
        "extrap_val_bpb",
        "extrap_mqar_acc",
    ):
        if all(extra_key in r and isinstance(r[extra_key], (int, float)) and math.isfinite(float(r[extra_key])) for r in runs):
            vals = [float(r[extra_key]) for r in runs]
            metric_seed_stds[extra_key] = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0

    # Pick representative seed run closest to the multi-seed mean (preferring seed 0 on ties).
    rep_idx = min(range(len(runs)), key=lambda i: abs(seed_scores[i] - mean))

    return {
        "seeds": seed_list,
        "runs": runs,
        "representative_run": runs[rep_idx],
        "mean": float(mean),
        "std": float(std),
        "seed_std": float(std),
        "metric_seed_stds": metric_seed_stds,
        "seed_scores": seed_scores,
        "sample_scores": cand_samples,
        "cluster_ids": cand_clusters,
        "ci_low": float(self_boot["ci_low"]),
        "ci_high": float(self_boot["ci_high"]),
        "ci_95": {
            "ci_low": float(self_boot["ci_low"]),
            "ci_high": float(self_boot["ci_high"]),
            "seed_std": float(std),
        },
        "paired_ci": paired_boot,
        "above_noise_floor": above_noise_floor,
        "noise_floor_stats": noise_stats,
        "noise_floor": (
            {
                "floor": float(random_chance_floor if random_chance_floor is not None else noise_stats["baseline_mean"]),
                "noise_floor": float(noise_stats["noise_floor"]),
                "delta_noise_band": (
                    float(paired_boot.get("std_error", 0.0)) * float(z_threshold)
                    if paired_boot is not None
                    else float(std) * float(z_threshold)
                ),
                "z_score": float(noise_stats["z_score"]),
                "above_noise_floor": above_noise_floor,
                "clears_noise_floor": bool(noise_stats["clears_noise_floor"]),
            }
            if noise_stats is not None
            else None
        ),
    }


def evaluate_run_fairness(
    model: Any | None,
    *,
    rel_flops_err: float | None = None,
    cumulative_flops_err: float | None = None,
    rel_tokens_err: float | None = None,
    rel_params_err: float | None = None,
    candidate_audit: dict[str, Any] | None = None,
    anchor_audit: dict[str, Any] | None = None,
    candidate_tokens: float | None = None,
    anchor_tokens: float | None = None,
    cumulative_flops: float | None = None,
    expected_cumulative_flops: float | None = None,
    cache_bytes_ratio: float | None = None,
    anchor_protocol_valid: bool = True,
    losses: Sequence[float] | None = None,
    final_loss: float | None = None,
    max_grad_norm: float | None = None,
    health_report: dict[str, Any] | None = None,
    health_curve: Sequence[dict[str, Any]] | None = None,
    candidate_scores: Sequence[float] | None = None,
    baseline_scores: Sequence[float] | None = None,
    random_chance_floor: float | None = None,
    cluster_ids: Sequence[Any] | None = None,
    lower_is_better: bool = True,
    lr_tuned: bool | None = None,
    anchor_lr_tuned: bool | None = None,
    candidate_hpo_trials: int | None = None,
    anchor_hpo_trials: int | None = None,
    candidate_hpo_flops: float | None = None,
    anchor_hpo_flops: float | None = None,
    wsd_sh_matched: bool | None = None,
    hpo_budget_matched: bool | None = None,
    hpo_schedule: str | None = None,
    eval_mode: str = "unweighted_bpb_probe",
    probe_loss_weight_eval: float = 1.0,
    is_anchor: bool = False,
    max_rel_flops_err: float = 0.01,
    max_rel_params_err: float | None = 0.15,
    seed: int = 42,
    mds6_trials: int = 8,
    mds6_bootstrap: int = 100,
    run_grad_probe: bool = True,
) -> dict[str, Any]:
    """Run MDS-6 diagnostics (when model provided) and evaluate FairnessLedger."""
    mds6: dict[str, Any] | None = None
    if model is not None:
        mds6 = run_mds6_diagnostics(
            model,
            eval_seed=seed,
            n_trials=mds6_trials,
            allow_extrapolation=True,
            telemetry_history=health_curve,
            run_grad_probe=run_grad_probe,
            n_bootstrap=mds6_bootstrap,
        )

    ledger: FairnessLedger = evaluate_fairness_ledger(
        rel_flops_err=rel_flops_err,
        cumulative_flops_err=cumulative_flops_err,
        rel_tokens_err=rel_tokens_err,
        rel_params_err=rel_params_err,
        candidate_audit=candidate_audit,
        anchor_audit=anchor_audit,
        candidate_tokens=candidate_tokens,
        anchor_tokens=anchor_tokens,
        cumulative_flops=cumulative_flops,
        expected_cumulative_flops=expected_cumulative_flops,
        cache_bytes_ratio=cache_bytes_ratio,
        anchor_protocol_valid=anchor_protocol_valid,
        losses=losses,
        final_loss=final_loss,
        max_grad_norm=max_grad_norm,
        health_report=health_report,
        health_curve=health_curve,
        candidate_scores=candidate_scores,
        baseline_scores=baseline_scores,
        random_chance_floor=random_chance_floor,
        cluster_ids=cluster_ids,
        lower_is_better=lower_is_better,
        seed=seed,
        lr_tuned=lr_tuned,
        anchor_lr_tuned=anchor_lr_tuned,
        candidate_hpo_trials=candidate_hpo_trials,
        anchor_hpo_trials=anchor_hpo_trials,
        candidate_hpo_flops=candidate_hpo_flops,
        anchor_hpo_flops=anchor_hpo_flops,
        wsd_sh_matched=wsd_sh_matched,
        hpo_budget_matched=hpo_budget_matched,
        hpo_schedule=hpo_schedule,
        eval_mode=eval_mode,
        probe_loss_weight_eval=probe_loss_weight_eval,
        is_anchor=is_anchor,
        max_rel_flops_err=max_rel_flops_err,
        max_rel_params_err=max_rel_params_err,
    )
    return {
        "mds6": mds6,
        "fairness": ledger.to_dict(),
    }
