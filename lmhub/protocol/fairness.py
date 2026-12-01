"""FairnessLedger: unified compute, health, statistical, HPO, and eval-mode admission."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import statistics
from typing import Any, Literal

from lmhub.data.eval import compare_against_noise_floor, paired_clustered_bootstrap

FAIRNESS_SCHEMA = "lmhub-fairness-ledger-v1"
EVAL_MODES = ("unweighted_bpb_probe", "oracle", "loss_only")

_CRITICAL_ALERTS = frozenset({
    "nonfinite_weights_gradients_or_telemetry",
    "gradient_explosion",
    "attention_logit_explosion",
    "hidden_state_explosion",
    "activation_outliers",
    "linear_attention_state_explosion",
    "excessive_effective_learning_rate",
    "attention_entropy_collapse",
    "loss_tail_spike",
})


@dataclass(frozen=True)
class FairnessLedger:
    """Immutable admission verdict combining compute, health, stats, HPO, and eval hygiene."""

    triple_aligned: bool
    rel_flops_err: float | None
    cumulative_flops_err: float | None
    rel_tokens_err: float | None
    rel_params_err: float | None
    health_passed: bool
    max_grad_norm: float | None
    statistically_significant: bool
    above_noise_floor: bool
    hpo_budget_matched: bool
    eval_mode: Literal["unweighted_bpb_probe", "oracle", "loss_only"]
    admitted: bool
    disqualification_reasons: list[str] = field(default_factory=list)
    badge: str = "DISQUALIFIED"
    protocol_valid: bool = False
    vs_anchor: Literal["anchor", "superior", "equivalent", "inferior", "unpaired"] = "unpaired"
    is_anchor: bool = False
    schema: str = FAIRNESS_SCHEMA
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "admitted": self.admitted,
            "protocol_valid": self.protocol_valid,
            "vs_anchor": self.vs_anchor,
            "is_anchor": self.is_anchor,
            "badge": self.badge,
            "eval_mode": self.eval_mode,
            "triple_aligned": self.triple_aligned,
            "rel_flops_err": self.rel_flops_err,
            "cumulative_flops_err": self.cumulative_flops_err,
            "rel_tokens_err": self.rel_tokens_err,
            "rel_params_err": self.rel_params_err,
            "health_passed": self.health_passed,
            "max_grad_norm": self.max_grad_norm,
            "statistically_significant": self.statistically_significant,
            "above_noise_floor": self.above_noise_floor,
            "hpo_budget_matched": self.hpo_budget_matched,
            "disqualification_reasons": list(self.disqualification_reasons),
            "details": dict(self.details),
        }


def _finite_nonneg(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return fval


def _audit_flops(audit: Mapping[str, Any]) -> float | None:
    if audit.get("cost_basis") == "algorithmic" and audit.get("algorithmic_flops_per_token") is not None:
        return _finite_nonneg(audit.get("algorithmic_flops_per_token"))
    for key in ("calibration_flops_per_token", "flops_per_token", "executed_reference_flops_per_token"):
        if audit.get(key) is not None:
            return _finite_nonneg(audit.get(key))
    return None


def _audit_active_params(audit: Mapping[str, Any]) -> float | None:
    for key in ("params_active", "params_total"):
        if audit.get(key) is not None:
            return _finite_nonneg(audit.get(key))
    return None


def evaluate_fairness_ledger(
    *,
    rel_flops_err: float | None = None,
    cumulative_flops_err: float | None = None,
    rel_tokens_err: float | None = None,
    rel_params_err: float | None = None,
    candidate_audit: Mapping[str, Any] | None = None,
    anchor_audit: Mapping[str, Any] | None = None,
    candidate_tokens: int | None = None,
    anchor_tokens: int | None = None,
    cumulative_flops: float | None = None,
    expected_cumulative_flops: float | None = None,
    cache_bytes_ratio: float | None = None,
    anchor_protocol_valid: bool = True,
    max_rel_flops_err: float = 0.01,
    max_cumulative_flops_err: float = 0.02,
    max_rel_tokens_err: float = 0.01,
    max_rel_params_err: float | None = 0.15,
    losses: Sequence[float] | None = None,
    final_loss: float | None = None,
    max_grad_norm: float | None = None,
    grad_norm_threshold: float = 100.0,
    spike_detected: bool = False,
    health_report: Mapping[str, Any] | None = None,
    health_curve: Sequence[Mapping[str, Any]] | None = None,
    candidate_scores: Sequence[float] | None = None,
    baseline_scores: Sequence[float] | None = None,
    random_chance_scores: Sequence[float] | None = None,
    random_chance_floor: float | None = None,
    cluster_ids: Sequence[Any] | None = None,
    lower_is_better: bool = True,
    alpha: float = 0.05,
    z_threshold: float = 2.0,
    bootstrap_resamples: int = 500,
    seed: int = 42,
    lr_tuned: bool | None = None,
    anchor_lr_tuned: bool | None = None,
    candidate_hpo_trials: int | None = None,
    anchor_hpo_trials: int | None = None,
    candidate_hpo_flops: float | None = None,
    anchor_hpo_flops: float | None = None,
    wsd_sh_matched: bool | None = None,
    hpo_budget_matched: bool | None = None,
    hpo_schedule: str | None = None,
    eval_mode: Literal["unweighted_bpb_probe", "oracle", "loss_only"] = "unweighted_bpb_probe",
    probe_loss_weight_eval: float = 1.0,
    circular_probe_detected: bool = False,
    is_anchor: bool = False,
) -> FairnessLedger:
    """Audit a run/comparison against all LM Hub fairness criteria and return a FairnessLedger."""
    if eval_mode not in EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {EVAL_MODES}, got {eval_mode!r}")
    if isinstance(probe_loss_weight_eval, bool) or not isinstance(probe_loss_weight_eval, (int, float)) or not math.isfinite(probe_loss_weight_eval):
        raise ValueError("probe_loss_weight_eval must be a finite number")

    reasons: list[str] = []

    # 1. Evaluation mode & anti-circular-probe-collapse
    if eval_mode == "loss_only":
        reasons.append("eval_mode_loss_only_circular_risk")
    if circular_probe_detected or not math.isclose(float(probe_loss_weight_eval), 1.0, rel_tol=0.0, abs_tol=1e-9):
        reasons.append("circular_probe_collapse")

    # 2. Triple-alignment & compute budget
    if rel_flops_err is None and candidate_audit is not None and anchor_audit is not None:
        cf, af = _audit_flops(candidate_audit), _audit_flops(anchor_audit)
        if cf is not None and af is not None and af > 0:
            rel_flops_err = abs(cf / af - 1.0)
    if rel_params_err is None and candidate_audit is not None and anchor_audit is not None:
        cp, ap = _audit_active_params(candidate_audit), _audit_active_params(anchor_audit)
        if cp is not None and ap is not None and ap > 0:
            rel_params_err = abs(cp / ap - 1.0)
    if rel_tokens_err is None and candidate_tokens is not None and anchor_tokens is not None:
        if not isinstance(candidate_tokens, bool) and not isinstance(anchor_tokens, bool) and anchor_tokens > 0 and candidate_tokens >= 0:
            rel_tokens_err = abs(float(candidate_tokens) / float(anchor_tokens) - 1.0)
    if cumulative_flops_err is None and cumulative_flops is not None and expected_cumulative_flops is not None:
        cf_v = _finite_nonneg(cumulative_flops)
        ef_v = _finite_nonneg(expected_cumulative_flops)
        if cf_v is not None and ef_v is not None and ef_v > 0:
            cumulative_flops_err = abs(cf_v / ef_v - 1.0)

    r_flops = _finite_nonneg(rel_flops_err)
    r_cum = _finite_nonneg(cumulative_flops_err)
    r_tok = _finite_nonneg(rel_tokens_err)
    r_par = _finite_nonneg(rel_params_err)

    alignment_ok = True
    for name, val, limit in (
        ("rel_flops_err", r_flops, max_rel_flops_err),
        ("cumulative_flops_err", r_cum, max_cumulative_flops_err),
        ("rel_tokens_err", r_tok, max_rel_tokens_err),
        ("rel_params_err", r_par, max_rel_params_err),
    ):
        if val is None:
            alignment_ok = False
            reasons.append(f"missing_or_invalid_{name}")
        elif limit is not None and val > limit:
            alignment_ok = False
            reasons.append(f"{name}_exceeded")

    # 3. Training health & spike forensics
    health_ok = True
    loss_vals: list[float] = []
    if final_loss is not None:
        if isinstance(final_loss, bool) or not isinstance(final_loss, (int, float)) or not math.isfinite(final_loss):
            health_ok = False
            reasons.append("nonfinite_loss")
        else:
            loss_vals.append(float(final_loss))
    if losses is not None:
        for lv in losses:
            if isinstance(lv, bool) or not isinstance(lv, (int, float)) or not math.isfinite(lv):
                health_ok = False
                if "nonfinite_loss" not in reasons:
                    reasons.append("nonfinite_loss")
            else:
                loss_vals.append(float(lv))

    health_entries: list[Mapping[str, Any]] = []
    if health_report is not None:
        health_entries.append(health_report)
    if health_curve is not None:
        health_entries.extend(health_curve)

    observed_grad_norms: list[float] = []
    if max_grad_norm is not None:
        if isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float)) or not math.isfinite(max_grad_norm) or max_grad_norm < 0:
            health_ok = False
            reasons.append("nonfinite_grad_norm")
        else:
            observed_grad_norms.append(float(max_grad_norm))

    alerts_seen: set[str] = set()
    spike_flag = bool(spike_detected)
    for entry in health_entries:
        for gk in ("max_grad_norm", "grad_norm"):
            gv = entry.get(gk)
            if gv is not None:
                if isinstance(gv, bool) or not isinstance(gv, (int, float)) or not math.isfinite(gv) or gv < 0:
                    health_ok = False
                    if "nonfinite_grad_norm" not in reasons:
                        reasons.append("nonfinite_grad_norm")
                else:
                    observed_grad_norms.append(float(gv))
        lv = entry.get("loss")
        if lv is not None:
            if isinstance(lv, bool) or not isinstance(lv, (int, float)) or not math.isfinite(lv):
                health_ok = False
                if "nonfinite_loss" not in reasons:
                    reasons.append("nonfinite_loss")
            else:
                loss_vals.append(float(lv))
        if entry.get("spike_detected"):
            spike_flag = True
        for a in entry.get("alerts") or ():
            alerts_seen.add(str(a))

    eff_grad = max(observed_grad_norms) if observed_grad_norms else None
    if eff_grad is None and not loss_vals:
        health_ok = False
        reasons.append("missing_health_telemetry")
    if eff_grad is not None and eff_grad > grad_norm_threshold:
        health_ok = False
        reasons.append("max_grad_norm_exceeded")
    if len(loss_vals) >= 4:
        med_loss = statistics.median(loss_vals)
        if max(loss_vals) > max(5.0 * abs(med_loss), med_loss + 10.0):
            spike_flag = True
    critical_alerts = sorted(a for a in alerts_seen if a in _CRITICAL_ALERTS)
    if spike_flag or critical_alerts:
        health_ok = False
        reasons.append("runaway_spike_detected")

    # 4. Statistical significance & random-chance floor
    paired_stats: dict[str, Any] | None = None
    noise_stats: dict[str, Any] | None = None
    chance_boot: dict[str, Any] | None = None
    stat_sig = False
    above_floor = False
    vs_anchor: Literal["anchor", "superior", "equivalent", "inferior", "unpaired"] = "anchor" if is_anchor else "unpaired"

    if candidate_scores is None:
        reasons.append("missing_candidate_scores")
    else:
        cand_list = list(candidate_scores)
        if not cand_list:
            reasons.append("missing_candidate_scores")
        else:
            if baseline_scores is not None:
                paired_stats = paired_clustered_bootstrap(
                    cand_list,
                    baseline_scores,
                    cluster_ids=cluster_ids,
                    n_resamples=bootstrap_resamples,
                    alpha=alpha,
                    seed=seed,
                )
                favorable = (paired_stats["ci_high"] < 0.0) if lower_is_better else (paired_stats["ci_low"] > 0.0)
                unfavorable = (paired_stats["ci_low"] > 0.0) if lower_is_better else (paired_stats["ci_high"] < 0.0)
                if is_anchor:
                    vs_anchor = "anchor"
                    stat_sig = False
                elif paired_stats["significant"] and favorable:
                    vs_anchor = "superior"
                    stat_sig = True
                elif paired_stats["significant"] and unfavorable:
                    vs_anchor = "inferior"
                    stat_sig = True
                    reasons.append("statistically_inferior_to_anchor")
                else:
                    vs_anchor = "equivalent"
                    stat_sig = False
                    reasons.append("not_statistically_significant")
            elif is_anchor:
                vs_anchor = "anchor"
            else:
                reasons.append("missing_paired_baseline_scores")

            chance_ref: Sequence[float] | None = None
            if random_chance_scores is not None:
                chance_ref = list(random_chance_scores)
            elif random_chance_floor is not None:
                if isinstance(random_chance_floor, bool) or not isinstance(random_chance_floor, (int, float)) or not math.isfinite(random_chance_floor):
                    raise ValueError("random_chance_floor must be finite")
                chance_ref = [float(random_chance_floor)] * len(cand_list)
            elif baseline_scores is not None:
                chance_ref = list(baseline_scores)

            if chance_ref is not None:
                noise_stats = compare_against_noise_floor(
                    cand_list,
                    chance_ref,
                    lower_is_better=lower_is_better,
                    z_threshold=z_threshold,
                )
                chance_boot = paired_clustered_bootstrap(
                    cand_list,
                    chance_ref,
                    cluster_ids=cluster_ids if len(chance_ref) == len(cand_list) else None,
                    n_resamples=bootstrap_resamples,
                    alpha=alpha,
                    seed=seed + 1,
                )
                chance_favorable = (chance_boot["ci_high"] < 0.0) if lower_is_better else (chance_boot["ci_low"] > 0.0)
                above_floor = bool(noise_stats["clears_noise_floor"] and chance_boot["significant"] and chance_favorable)
                if not above_floor:
                    reasons.append("within_random_chance_noise_floor")
            else:
                reasons.append("missing_random_chance_baseline")

    # 5. HPO budget parity (lr_tuned / WSD-SH)
    hpo_reasons: list[str] = []
    hpo_evidence_present = False
    if lr_tuned is not None:
        hpo_evidence_present = True
        if anchor_lr_tuned is not None and bool(lr_tuned) != bool(anchor_lr_tuned):
            hpo_reasons.append("hpo_lr_tuning_mismatch")
    if candidate_hpo_trials is not None and anchor_hpo_trials is not None:
        hpo_evidence_present = True
        if (
            isinstance(candidate_hpo_trials, bool)
            or isinstance(anchor_hpo_trials, bool)
            or candidate_hpo_trials < 1
            or anchor_hpo_trials < 1
            or candidate_hpo_trials > anchor_hpo_trials
        ):
            hpo_reasons.append("hpo_trial_budget_exceeded")
    if candidate_hpo_flops is not None and anchor_hpo_flops is not None:
        hpo_evidence_present = True
        cf_h = _finite_nonneg(candidate_hpo_flops)
        af_h = _finite_nonneg(anchor_hpo_flops)
        if cf_h is None or af_h is None or af_h <= 0.0 or cf_h > af_h * 1.02:
            hpo_reasons.append("hpo_flops_budget_exceeded")
    if wsd_sh_matched is not None:
        hpo_evidence_present = True
        if not wsd_sh_matched:
            hpo_reasons.append("wsd_sh_budget_mismatch")
    if hpo_budget_matched is not None:
        hpo_evidence_present = True
        if not hpo_budget_matched:
            hpo_reasons.append("hpo_budget_not_matched")
    if not hpo_evidence_present:
        hpo_reasons.append("hpo_budget_unverified")

    hpo_ok = len(hpo_reasons) == 0
    reasons.extend(hpo_reasons)

    circular_risk = "eval_mode_loss_only_circular_risk" in reasons or "circular_probe_collapse" in reasons
    if not is_anchor and not anchor_protocol_valid:
        reasons.append("anchor_disqualified")
    protocol_valid = bool(
        alignment_ok
        and health_ok
        and hpo_ok
        and eval_mode in ("unweighted_bpb_probe", "oracle")
        and not circular_risk
        and (is_anchor or anchor_protocol_valid)
    )
    if is_anchor:
        admitted = bool(protocol_valid and above_floor)
    else:
        admitted = bool(
            protocol_valid
            and stat_sig
            and vs_anchor == "superior"
            and above_floor
            and not reasons
        )

    if is_anchor and protocol_valid and above_floor:
        badge = "ANCHOR"
    elif admitted:
        badge = "ORACLE_VERIFIED" if eval_mode == "oracle" else "ADMITTED"
    elif circular_risk:
        badge = "CIRCULAR_RISK"
    elif protocol_valid and vs_anchor == "inferior":
        badge = "INFERIOR"
    elif protocol_valid and not (stat_sig and above_floor):
        badge = "WITHIN_NOISE"
    else:
        badge = "DISQUALIFIED"

    details: dict[str, Any] = {
        "thresholds": {
            "max_rel_flops_err": max_rel_flops_err,
            "max_cumulative_flops_err": max_cumulative_flops_err,
            "max_rel_tokens_err": max_rel_tokens_err,
            "max_rel_params_err": max_rel_params_err,
            "grad_norm_threshold": grad_norm_threshold,
            "alpha": alpha,
            "z_threshold": z_threshold,
        },
        "health": {
            "alerts": sorted(alerts_seen),
            "critical_alerts": critical_alerts,
            "spike_detected": spike_flag,
        },
        "statistics": {
            "paired_bootstrap": paired_stats,
            "noise_floor": noise_stats,
            "chance_bootstrap": chance_boot,
        },
        "hpo": {
            "lr_tuned": lr_tuned,
            "anchor_lr_tuned": anchor_lr_tuned,
            "candidate_hpo_trials": candidate_hpo_trials,
            "anchor_hpo_trials": anchor_hpo_trials,
            "candidate_hpo_flops": candidate_hpo_flops,
            "anchor_hpo_flops": anchor_hpo_flops,
            "wsd_sh_matched": wsd_sh_matched,
            "hpo_schedule": hpo_schedule,
        },
        "eval_policy": {
            "eval_mode": eval_mode,
            "probe_loss_weight_eval": float(probe_loss_weight_eval),
            "circular_probe_detected": bool(circular_probe_detected),
        },
    }

    r_cache = _finite_nonneg(cache_bytes_ratio)
    return FairnessLedger(
        triple_aligned=bool(
            alignment_ok
            and (r_par is not None and r_par <= 0.15)
            and (r_cache is None or r_cache <= 1.25)
        ),
        rel_flops_err=r_flops,
        cumulative_flops_err=r_cum,
        rel_tokens_err=r_tok,
        rel_params_err=r_par,
        health_passed=health_ok,
        max_grad_norm=eff_grad,
        statistically_significant=stat_sig,
        above_noise_floor=above_floor,
        hpo_budget_matched=hpo_ok,
        eval_mode=eval_mode,
        admitted=admitted,
        protocol_valid=protocol_valid,
        vs_anchor=vs_anchor,
        is_anchor=bool(is_anchor),
        disqualification_reasons=reasons,
        badge=badge,
        details=details,
    )
