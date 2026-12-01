"""Internal health diagnostics; unavailable observations are reported as None."""
from __future__ import annotations
from collections import deque
from collections.abc import Mapping, Sequence
import math
import statistics
from typing import Any
import torch
from torch import Tensor


def differentiable_lse_aux_loss(lse: Tensor, threshold: float = 20.0) -> Tensor:
    """Mean squared excess of attention logsumexp, accumulated in FP32.

    The returned scalar retains the graph so adding it to the training loss
    suppresses excessive attention logits; values below threshold cost zero.
    """
    if not lse.is_floating_point() or lse.numel() == 0:
        raise ValueError("lse must be a nonempty floating point tensor")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    return (lse.float() - threshold).clamp_min(0).square().mean()


def detect_softmax_collapse_and_cancellation(
        logits: Tensor, targets: Tensor, teacher_logits: Tensor | None = None) -> dict[str, float | None]:
    """Diagnose FP32 cross-entropy backward (arXiv:2610.31642).

    ``zero_grad_ratio`` counts zero target-logit gradients, the defining
    collapse symptom. Cancellation is the maximum error of actual soft-target
    CE backward against a FP64 reference, NOT simply student minus teacher
    probabilities (which hides the equal-logit cancellation bug). Inputs and
    their gradients are untouched; targets use the last vocabulary axis.
    """
    if logits.ndim < 1 or logits.numel() == 0 or logits.shape[-1] < 2:
        raise ValueError("logits need a nonempty vocabulary axis of size >= 2")
    if targets.shape != logits.shape[:-1] or targets.dtype != torch.long:
        raise ValueError("targets must be int64 with logits' leading shape")
    if not logits.is_floating_point() or not bool(torch.isfinite(logits).all()):
        raise ValueError("logits must be finite floating point values")
    if bool(((targets < 0) | (targets >= logits.shape[-1])).any()):
        raise ValueError("targets must be valid vocabulary indices")
    if teacher_logits is not None and (
            teacher_logits.shape != logits.shape or
            not teacher_logits.is_floating_point() or
            not bool(torch.isfinite(teacher_logits).all())):
        raise ValueError("teacher_logits must be finite and match logits")
    with torch.inference_mode(False), torch.enable_grad():
        student = logits.detach().float().clone().reshape(-1, logits.shape[-1]).requires_grad_(True)
        labels = targets.detach().to(student.device).clone().reshape(-1)
        loss = torch.nn.functional.cross_entropy(student, labels, reduction="sum")
        gradient, = torch.autograd.grad(loss, student)
        target_gradient = gradient.gather(-1, labels[:, None])
        result = {
            "zero_grad_ratio": float((target_gradient == 0).float().mean()),
            "all_zero_grad_ratio": float((gradient == 0).float().mean()),
            "gradient_sum_residual": float(gradient.sum(-1).abs().max()),
            "cancellation_residual": None,
            "distillation_grad_max_abs": None,
        }
        if teacher_logits is not None:
            teacher = teacher_logits.detach().to(device=student.device, dtype=torch.float32).clone().reshape_as(student)
            soft_loss = torch.nn.functional.cross_entropy(student, teacher.softmax(-1), reduction="sum")
            soft_gradient, = torch.autograd.grad(soft_loss, student)
            reference = student.detach().cpu().double().softmax(-1) - teacher.cpu().double().softmax(-1)
            result["cancellation_residual"] = float((soft_gradient.detach().cpu().double() - reference).abs().max())
            result["distillation_grad_max_abs"] = float(soft_gradient.abs().max())
    return result


@torch.no_grad()
def compute_effective_rank(weight: Tensor) -> float:
    """Entropy rank from singular *values*, not squared singular values."""
    if weight.ndim < 2:
        raise ValueError("effective rank requires a matrix")
    singular = torch.linalg.svdvals(weight.detach().float().reshape(weight.shape[0], -1).cpu())
    total = singular.sum()
    if total.item() == 0:
        return 0.0
    p = singular / total
    return float(torch.exp(-(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum()))


def _observations(value, result=None):
    result = {} if result is None else result
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (Tensor, int, float)):
                result.setdefault(key, []).append(item)
            elif isinstance(item, (list, tuple)):
                for entry in item:
                    if isinstance(entry, (Tensor, int, float)):
                        result.setdefault(key, []).append(entry)
                    else:
                        _observations(entry, result)
            elif isinstance(item, dict):
                if key == "routing_entropy_by_step":
                    result.setdefault(key, []).append(item)
                else:
                    _observations(item, result)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _observations(item, result)
    return result


def _values(observations, *names):
    values = []
    for name in names:
        for value in observations.get(name, []):
            tensor = value.detach().float() if isinstance(value, Tensor) else torch.tensor(float(value))
            if tensor.numel():
                values.append(tensor.reshape(-1).cpu())
    return torch.cat(values) if values else None


def _reduce(observations, names, method="max"):
    values = _values(observations, *names)
    if values is None:
        return None
    return float(values.mean() if method == "mean" else values.max())


def _local_tensor(t: Tensor) -> Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def _frobenius_norm(items: Sequence[tuple[str, Tensor]]) -> float:
    sq = 0.0
    has_distributed = False
    dist_device: torch.device | None = None
    for _, p in items:
        t = p.detach()
        if hasattr(t, "to_local"):
            has_distributed = True
            pl = t.to_local().float()
            dist_device = pl.device
        else:
            pl = t.float()
        sq += float(pl.square().sum())
    if (
        has_distributed
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        dev = dist_device if dist_device is not None else torch.device("cpu")
        sq_tensor = torch.tensor(sq, dtype=torch.float64, device=dev)
        torch.distributed.all_reduce(sq_tensor, op=torch.distributed.ReduceOp.SUM)
        sq = float(sq_tensor.item())
    return math.sqrt(max(0.0, sq))


def _is_moe_router_param(name: str, param: Tensor) -> bool:
    low = name.lower()
    if getattr(param, "_lmhub_role", None) == "router":
        return True
    if "router" in low:
        return True
    return (".moe." in low or low.startswith("moe.")) and ".gate." in low


class InternalHealthMonitor:
    """Snapshot before stepping, then collect gradients and post-step diagnostics.

    Scalar telemetry may be nested by layer in ``outputs``. Thresholds are
    diagnostic heuristics rather than universal mathematical failure bounds.
    """
    def __init__(self):
        self._weights: dict[str, Tensor] = {}
        self._init_role_norms: dict[str, float] | None = None
        self._tied_lm_head: bool = False

    def state_dict(self) -> dict[str, Any]:
        """Serialize persistent monitor anchors for checkpointing."""
        return {
            "init_role_norms": dict(self._init_role_norms) if self._init_role_norms is not None else None,
            "tied_lm_head": bool(self._tied_lm_head),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore persistent monitor anchors from a checkpoint state dict."""
        if not isinstance(state, Mapping):
            raise ValueError("state must be a mapping")
        raw_norms = state.get("init_role_norms")
        if raw_norms is None:
            self._init_role_norms = None
        elif isinstance(raw_norms, Mapping):
            restored: dict[str, float] = {}
            for k, v in raw_norms.items():
                val = float(v)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(f"Invalid role norm anchor for {k!r}: {v!r}")
                restored[str(k)] = val
            self._init_role_norms = restored
        else:
            raise ValueError("init_role_norms must be a mapping or None")
        self._tied_lm_head = bool(state.get("tied_lm_head", False))

    def _role_param_map(self, model) -> dict[str, list[tuple[str, Tensor]]]:
        from lmhub.optim.optimizers import _infer_roles_from_named_parameters

        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        id_to_name = {id(p): name for name, p in named}
        raw_roles = (
            model.parameter_groups_by_role()
            if hasattr(model, "parameter_groups_by_role")
            else _infer_roles_from_named_parameters(model)
        )
        role_map: dict[str, list[tuple[str, Tensor]]] = {}
        assigned_ids: set[int] = set()
        for role, params in raw_roles.items():
            seen_role: set[int] = set()
            items: list[tuple[str, Tensor]] = []
            for idx, p in enumerate(params):
                if not p.requires_grad:
                    continue
                pid = id(p)
                if pid in seen_role:
                    continue
                seen_role.add(pid)
                assigned_ids.add(pid)
                items.append((id_to_name.get(pid, f"{role}_{idx}"), p))
            if items:
                role_map[role] = items

        # Expose lm_head explicitly even when tie_embeddings=True shares token_embedding.weight,
        # while keeping total deduplicated by id(p).
        lm_head_mod = getattr(model, "lm_head", None)
        tok_emb_mod = getattr(model, "token_embedding", None)
        tied = False
        if isinstance(lm_head_mod, torch.nn.Module):
            lm_w = getattr(lm_head_mod, "weight", None)
            tok_w = getattr(tok_emb_mod, "weight", None) if isinstance(tok_emb_mod, torch.nn.Module) else None
            if lm_w is not None and tok_w is not None and lm_w is tok_w:
                tied = True
            head_items = [
                (f"lm_head.{n}" if n else "lm_head", p)
                for n, p in lm_head_mod.named_parameters()
                if p.requires_grad
            ]
            if head_items:
                emb_ids = {id(p) for _, p in role_map.get("embedding", ())}
                if any(id(p) in emb_ids for _, p in head_items):
                    tied = True
                if "lm_head" not in role_map or not role_map["lm_head"]:
                    role_map["lm_head"] = head_items
        self._tied_lm_head = tied

        qknorm_items: list[tuple[str, Tensor]] = []
        moe_router_items: list[tuple[str, Tensor]] = []
        total_items: list[tuple[str, Tensor]] = []
        seen_total: set[int] = set()
        seen_qknorm: set[int] = set()
        seen_router: set[int] = set()
        for name, p in named:
            pid = id(p)
            if pid not in seen_total:
                seen_total.add(pid)
                total_items.append((name, p))
            low = name.lower()
            if pid not in seen_qknorm and ("q_norm" in low or "k_norm" in low):
                seen_qknorm.add(pid)
                qknorm_items.append((name, p))
            if pid not in seen_router and _is_moe_router_param(name, p):
                seen_router.add(pid)
                moe_router_items.append((name, p))
        for items in role_map.values():
            for name, p in items:
                pid = id(p)
                if pid not in seen_total:
                    seen_total.add(pid)
                    total_items.append((name, p))
                low = name.lower()
                if pid not in seen_qknorm and ("q_norm" in low or "k_norm" in low):
                    seen_qknorm.add(pid)
                    qknorm_items.append((name, p))
                if pid not in seen_router and _is_moe_router_param(name, p):
                    seen_router.add(pid)
                    moe_router_items.append((name, p))
        if qknorm_items:
            role_map["q_norm_k_norm"] = qknorm_items
        if moe_router_items:
            role_map["moe_router"] = moe_router_items
        if total_items:
            role_map["total"] = total_items
        return role_map

    @torch.no_grad()
    def record_initial_anchors(self, model) -> dict[str, float]:
        """Compute and cache initial per-role Frobenius norms ||W_r(0)||_F."""
        role_map = self._role_param_map(model)
        anchors = {role: _frobenius_norm(items) for role, items in role_map.items()}
        self._init_role_norms = anchors
        return dict(anchors)

    @torch.no_grad()
    def snapshot_weights(self, model):
        if self._init_role_norms is None:
            self.record_initial_anchors(model)
        self._weights = {name: _local_tensor(p.detach()).clone() for name, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def collect_step(
        self,
        model,
        outputs,
        step,
        compute_svd=False,
        *,
        pre_clip_grad_norm: float | None = None,
        loss: float | None = None,
    ) -> dict[str, Any]:
        if self._init_role_norms is None:
            self.record_initial_anchors(model)
        role_map = self._role_param_map(model)
        current_by_role = {role: _frobenius_norm(items) for role, items in role_map.items()}
        init_by_role = dict(self._init_role_norms or {})
        delta_by_role = {
            role: norm - init_by_role.get(role, norm)
            for role, norm in current_by_role.items()
        }
        observations = _observations(outputs)
        grad_sq, head_sq, delta_sq, weight_sq = 0.0, 0.0, 0.0, 0.0
        updated = False
        params = dict(model.named_parameters())
        head_ids = {id(p) for p in getattr(model, "lm_head", torch.nn.Identity()).parameters()}
        nonfinite = False
        for name, p in params.items():
            pl = _local_tensor(p.detach())
            if p.grad is not None:
                g = _local_tensor(p.grad.detach())
                if g.is_sparse:
                    g = g.coalesce().values()
                sq = float(g.float().square().sum())
                grad_sq += sq
                if "lm_head" in name or id(p) in head_ids:
                    head_sq += sq
                nonfinite |= not math.isfinite(sq)
            if name in self._weights:
                before = self._weights[name].to(pl.device)
                delta_sq += float((pl.float() - before.float()).square().sum())
                weight_sq += float(before.float().square().sum())
                updated = True
            nonfinite |= not bool(torch.isfinite(pl).all())
        result = {
            "step": int(step), "grad_norm": math.sqrt(grad_sq),
            "lm_head_grad_norm": math.sqrt(head_sq),
            "update_to_weight_rms": math.sqrt(delta_sq / max(weight_sq, 1e-30)) if updated else None,
            "max_attn_logit": _reduce(observations, ("max_attn_logit", "max_attn_logits", "attn_logit_max", "max_logit")),
            "attn_entropy": _reduce(observations, ("attn_entropy", "attention_entropy"), "mean"),
            "hidden_rms_max": _reduce(observations, ("hidden_rms_max", "hidden_rms")),
            "absmax_to_rms": _reduce(observations, ("absmax_to_rms", "hidden_absmax_to_rms")),
            "moe_max_vio": _reduce(observations, ("moe_max_vio", "max_vio")),
            "moe_load_cv": _reduce(observations, ("moe_load_cv", "load_cv")),
            "moe_dead_frac": _reduce(observations, ("moe_dead_frac", "dead_frac", "dead_expert_frac")),
            "moe_tie_ratio": _reduce(observations, ("moe_tie_ratio", "tie_ratio")),
            "cross_loop_jaccard": _reduce(observations, ("cross_loop_jaccard",), "mean"),
            "routing_entropy_by_step": observations.get("routing_entropy_by_step", []),
            "weight_frobenius_total": float(current_by_role.get("total", 0.0)),
            "weight_frobenius_by_role": current_by_role,
            "weight_frobenius_init_by_role": init_by_role,
            "weight_frobenius_delta_by_role": delta_by_role,
            "tied_lm_head": bool(self._tied_lm_head),
            "effective_rank": None, "nll_p99": None, "alerts": [],
        }
        if pre_clip_grad_norm is not None:
            result["pre_clip_grad_norm"] = float(pre_clip_grad_norm)
        if loss is not None:
            result["loss"] = float(loss)
        # Pre-normalization/residual observations expose outliers that a later
        # normalization can hide. Keep per-observation ratios before reducing.
        activation_names = ("pre_norm", "pre_norm_activations", "prenorm_activations",
                            "pre_norm_hidden_states", "residual", "residual_activations",
                            "residual_stream", "residual_states")
        activation_ratios = []
        for name in activation_names:
            for value in observations.get(name, []):
                if isinstance(value, Tensor) and value.numel():
                    activation = value.detach().float()
                    rms = activation.square().mean().sqrt().clamp_min(1e-30)
                    activation_ratios.append(float(activation.abs().max() / rms))
        if activation_ratios:
            reported = result["absmax_to_rms"]
            result["absmax_to_rms"] = max(activation_ratios + ([] if reported is None else [reported]))
        hidden = _values(observations, "hidden_states", "hidden", "last_hidden_state")
        if hidden is not None:
            rms = float(hidden.square().mean().sqrt())
            if result["hidden_rms_max"] is None:
                result["hidden_rms_max"] = rms
            if result["absmax_to_rms"] is None:
                result["absmax_to_rms"] = float(hidden.abs().max()) / max(rms, 1e-30)
        if result["absmax_to_rms"] is None:
            logits = _values(observations, "logits")
            if logits is not None:
                rms = logits.square().mean().sqrt().clamp_min(1e-30)
                result["absmax_to_rms"] = float(logits.abs().max() / rms)
                result["absmax_to_rms_source"] = "logits"
        loads = _values(observations, "expert_load", "expert_loads", "moe_load", "moe_loads", "expert_counts")
        if loads is not None:
            mean = float(loads.mean())
            derived = {"moe_max_vio": float(loads.max()) / max(mean, 1e-30) - 1,
                       "moe_load_cv": float(loads.std(unbiased=False)) / max(mean, 1e-30),
                       "moe_dead_frac": float((loads == 0).float().mean())}
            for key, value in derived.items():
                if result[key] is None:
                    result[key] = value
        nll = _values(observations, "nll", "token_nll", "per_token_loss", "nll_per_token")
        if nll is not None:
            result["nll_p99"] = float(torch.quantile(nll, .99))
        else:
            result["nll_p99"] = _reduce(observations, ("nll_p99",))
        if compute_svd:
            ranks = {name: compute_effective_rank(_local_tensor(p)) for name, p in params.items()
                     if p.ndim >= 2 and bool(torch.isfinite(_local_tensor(p)).all())}
            result["effective_rank"] = sum(ranks.values()) / len(ranks) if ranks else None
            result["effective_rank_by_parameter"] = ranks
            from lmhub.models.macro.residual import HyperConnectionRouter
            intentional_zero = {id(module.dynamic.weight) for module in model.modules()
                                if isinstance(module, HyperConnectionRouter)}
            intentional_zero.update(id(parameter) for name, parameter in params.items()
                                    if name.endswith("depth_queries"))
            if any(rank < 1.5 and min(params[name].shape) > 2
                   and id(params[name]) not in intentional_zero for name, rank in ranks.items()):
                result["alerts"].append("rank_collapse")
        thresholds = {"grad_norm": (1e3, "gradient_explosion"),
                      "update_to_weight_rms": (.1, "excessive_effective_learning_rate"),
                      "max_attn_logit": (100, "attention_logit_explosion"),
                      "hidden_rms_max": (100, "hidden_state_explosion"),
                      "absmax_to_rms": (100, "activation_outliers"),
                      "moe_max_vio": (1, "moe_load_imbalance"),
                      "moe_load_cv": (1, "moe_load_variation"),
                      "moe_dead_frac": (.2, "dead_experts"),
                      "moe_tie_ratio": (.1, "router_ties"),
                      "nll_p99": (50, "loss_tail_spike")}
        for key, (threshold, alert) in thresholds.items():
            value = result[key]
            if value is not None and value > threshold:
                result["alerts"].append(alert)
        if result["attn_entropy"] is not None and result["attn_entropy"] < .01:
            result["alerts"].append("attention_entropy_collapse")
        state_norm = _reduce(observations, ("state_norm",))
        beta_max = _reduce(observations, ("beta_max", "beta_mean"))
        if state_norm is not None and state_norm > 1e6:
            result["alerts"].append("linear_attention_state_explosion")
        if beta_max is not None and beta_max >= 1.95:
            result["alerts"].append("delta_rule_beta_near_two")
        nonfinite |= any(isinstance(v, float) and not math.isfinite(v) for v in result.values())
        nonfinite |= any(v is not None and not math.isfinite(v) for v in (state_norm, beta_max))
        if nonfinite:
            result["alerts"].append("nonfinite_weights_gradients_or_telemetry")
        result["missing_metrics"] = [key for key, value in result.items() if value is None]
        self._weights.clear()
        return result


def _extract_role_norm_series(
    history: Sequence[Mapping[str, Any]],
) -> tuple[list[str], dict[str, list[float]], dict[str, float]]:
    roles: list[str] = []
    seen_roles: set[str] = set()
    for entry in history:
        by_role = entry.get("weight_frobenius_by_role")
        if isinstance(by_role, Mapping):
            for role in by_role:
                rname = str(role)
                if rname not in seen_roles:
                    seen_roles.add(rname)
                    roles.append(rname)

    role_series: dict[str, list[float]] = {}
    role_inits: dict[str, float] = {}
    for role in roles:
        series: list[float] = []
        init_val: float | None = None
        last_val: float | None = None
        for entry in history:
            init_map = entry.get("weight_frobenius_init_by_role")
            if init_val is None and isinstance(init_map, Mapping) and role in init_map:
                init_val = float(init_map[role])
            by_role = entry.get("weight_frobenius_by_role")
            if isinstance(by_role, Mapping) and role in by_role:
                val = float(by_role[role])
                last_val = val
                series.append(val)
            elif last_val is not None:
                series.append(last_val)
            elif init_val is not None:
                series.append(init_val)
        if not series:
            continue
        role_series[role] = series
        role_inits[role] = series[0] if init_val is None else init_val
    return roles, role_series, role_inits


def _is_norm_invariant(series: Sequence[float], init_val: float) -> bool:
    if not series or not math.isfinite(init_val):
        return False
    end_val = series[-1]
    if not all(math.isfinite(v) for v in series):
        return False
    end_tol = max(1e-6, 1e-3 * max(abs(init_val), 1.0))
    flat_tol = 5e-3 * max(abs(init_val), 1e-6)
    max_dev = max(abs(v - init_val) for v in series)
    return abs(end_val - init_val) <= end_tol and max_dev <= flat_tol


def normalized_weight_norm_trajectories(history: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    """Compute (M_r(t) - M_r(0)) / (M_r(T) - M_r(0)) for each role in telemetry history."""
    if not history:
        return {}
    roles, role_series, role_inits = _extract_role_norm_series(history)
    trajectories: dict[str, list[float]] = {}
    for role in roles:
        series = role_series.get(role)
        if not series:
            continue
        m0 = role_inits[role]
        mt = series[-1]
        denom = mt - m0
        if _is_norm_invariant(series, m0) or not math.isfinite(denom) or abs(denom) <= 1e-12:
            trajectories[role] = [0.0] * len(series)
        else:
            trajectories[role] = [float((v - m0) / denom) for v in series]
    return trajectories


def detect_role_norm_anomalies(
    history: Sequence[Mapping[str, Any]],
    *,
    threshold: float = 0.25,
    spike_thresh: float = 0.5,
    max_rel_growth: float = 10.0,
    min_rel_floor: float = 0.25,
) -> dict[str, Any]:
    """Detect norm-trajectory shape divergence, mid-training spikes, explosions, and collapses.

    Norm-preserving roles whose norms remain flat within tolerance around their
    initial anchors are marked ``status="invariant"`` and are not flagged for
    shape deviation against growing roles.
    """
    if isinstance(threshold, bool) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if isinstance(spike_thresh, bool) or not math.isfinite(spike_thresh) or spike_thresh <= 0:
        raise ValueError("spike_thresh must be finite and positive")
    if isinstance(max_rel_growth, bool) or not math.isfinite(max_rel_growth) or max_rel_growth <= 1.0:
        raise ValueError("max_rel_growth must be finite and > 1.0")
    if isinstance(min_rel_floor, bool) or not math.isfinite(min_rel_floor) or not 0.0 <= min_rel_floor < 1.0:
        raise ValueError("min_rel_floor must lie in [0.0, 1.0)")

    roles, role_series, role_inits = _extract_role_norm_series(history)
    trajectories = normalized_weight_norm_trajectories(history)
    ref = trajectories.get("total")
    if not ref:
        return {
            "deviations": {},
            "anomalous_roles": [],
            "invariant_roles": [],
            "role_statuses": {},
            "failure_modes": {},
            "threshold": float(threshold),
        }

    deviations: dict[str, float] = {}
    anomalous_roles: list[str] = []
    invariant_roles: list[str] = []
    role_statuses: dict[str, str] = {}
    failure_modes: dict[str, list[str]] = {}
    n_steps = len(ref)

    for role in roles:
        series = role_series.get(role)
        traj = trajectories.get(role)
        if not series or traj is None or len(traj) != n_steps:
            continue
        m0 = role_inits[role]
        mt = series[-1]
        if _is_norm_invariant(series, m0):
            invariant_roles.append(role)
            role_statuses[role] = "invariant"
            if role != "total":
                deviations[role] = 0.0
            continue

        reasons: list[str] = []
        base = max(abs(m0), 1e-6)
        max_abs_dev = max(abs(v - m0) for v in series)
        end_abs_diff = abs(mt - m0)
        near_zero_endpoint = end_abs_diff <= max(1e-6, 1e-3 * max(abs(m0), 1.0))
        if (max_abs_dev / base) > spike_thresh and (near_zero_endpoint or max_abs_dev > 1.5 * end_abs_diff):
            reasons.append("mid_training_reversion_spike")
        if (max(series) / base) > max_rel_growth:
            reasons.append("relative_magnitude_explosion")
        if abs(m0) > 1e-6 and (mt / abs(m0)) < min_rel_floor:
            reasons.append("monotone_norm_collapse")

        if role != "total":
            rms = math.sqrt(sum((a - b) ** 2 for a, b in zip(traj, ref)) / n_steps)
            deviations[role] = float(rms)
            if rms > threshold:
                reasons.append("trajectory_shape_deviation")

        if reasons:
            failure_modes[role] = reasons
            role_statuses[role] = "anomalous"
            if role != "total":
                anomalous_roles.append(role)
        else:
            role_statuses[role] = "healthy"

    return {
        "deviations": deviations,
        "anomalous_roles": anomalous_roles,
        "invariant_roles": invariant_roles,
        "role_statuses": role_statuses,
        "failure_modes": failure_modes,
        "threshold": float(threshold),
    }


def accumulate_varlen_token_loss(losses_per_microbatch, valid_tokens_per_microbatch) -> Tensor:
    """Combine scalar microbatch mean losses using exact valid-token weights.

    Zero-token microbatches contribute nothing (their mean may be NaN). An
    entirely empty accumulation is rejected; gradients retain token weighting.
    """
    losses, counts = list(losses_per_microbatch), list(valid_tokens_per_microbatch)
    if not losses or len(losses) != len(counts):
        raise ValueError("Expected equally sized nonempty loss/count lists")
    terms, total = [], 0
    for loss, count in zip(losses, counts):
        if not isinstance(loss, Tensor) or loss.numel() != 1:
            raise ValueError("Each loss must be a scalar mean tensor")
        count_value = float(count)
        if not math.isfinite(count_value) or count_value < 0 or count_value != int(count_value):
            raise ValueError("Valid token counts must be nonnegative integers")
        count = int(count_value)
        if count:
            terms.append(loss.float().reshape(()) * count)
            total += count
    if not total:
        raise ValueError("At least one valid token is required")
    return torch.stack(terms).sum() / total


def check_attention_key_shift_invariance(q: Tensor, k: Tensor, v: Tensor,
                                         shift_vec: Tensor,
                                         dtype=torch.bfloat16) -> dict[str, float]:
    """Measure K-shift forward and gradient invariance in FP32 and ``dtype``.

    Uses noncausal scaled attention and a squared-output scalar objective.
    Low-precision operands are rounded before FP32 reductions. Inputs and
    their existing gradients are unchanged, including inside no_grad contexts.
    """
    if min(q.ndim, k.ndim, v.ndim) < 2 or q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Incompatible attention dimensions")
    shift = torch.as_tensor(shift_vec, device=k.device)
    if shift.shape != (k.shape[-1],):
        raise ValueError("shift_vec must have the key feature width")
    result = {}
    with torch.inference_mode(False), torch.enable_grad():
        for label, precision in (('fp32', torch.float32), ('low_precision', dtype)):
            outputs, gradients = [], []
            for shifted in (False, True):
                key = (k.detach().float() + (shift.float() if shifted else 0)).to(precision).float().clone().requires_grad_(True)
                query = q.detach().to(precision).float().clone()
                value = v.detach().to(precision).float().clone()
                output = (query @ key.mT / math.sqrt(q.shape[-1])).softmax(-1) @ value
                grad, = torch.autograd.grad(output.square().sum(), key)
                outputs.append(output.detach())
                gradients.append(grad.detach())
            result[label + '_forward_max_abs_diff'] = float((outputs[0] - outputs[1]).abs().max())
            result[label + '_key_grad_sum_max_abs'] = max(float(g.sum(-2).abs().max()) for g in gradients)
            result[label + '_gradient_max_abs_diff'] = float((gradients[0] - gradients[1]).abs().max())
    return result


class _StableDistillCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, teacher):
        s, t = student.float(), teacher.detach().float()
        teacher_prob = t.softmax(-1)
        ctx.save_for_backward(s, t, teacher_prob)
        ctx.student_dtype = student.dtype
        return -(teacher_prob * s.log_softmax(-1)).sum(-1).mean()

    @staticmethod
    def backward(ctx, grad_output):
        s, t, teacher_prob = ctx.saved_tensors
        # expm1 preserves small differences that subtracting two softmaxes loses.
        difference = s - t
        difference = difference - difference.mean(-1, keepdim=True)
        nearby = difference.abs().amax(-1, keepdim=True) < .5
        residual = torch.expm1(torch.where(nearby, difference, torch.zeros_like(difference)))
        mean_residual = (teacher_prob * residual).sum(-1, keepdim=True)
        stable = teacher_prob * (residual - mean_residual) / (1 + mean_residual)
        gradient = torch.where(nearby, stable, s.softmax(-1) - teacher_prob)
        # Recover the dominant coordinate from the zero-sum identity.
        index = teacher_prob.argmax(-1, keepdim=True)
        others = gradient.scatter(-1, index, 0.)
        gradient = others.scatter(-1, index, -others.sum(-1, keepdim=True))
        count = s.numel() // s.shape[-1]
        return (gradient * (grad_output / count)).to(ctx.student_dtype), None


def stable_distill_ce_loss(student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
    """Mean soft-target CE with cancellation-safe first-order student gradients.

    Teacher targets are detached. The expm1 identity avoids subtracting nearly
    equal softmax probabilities (arXiv:2610.31642); equal logits give zero
    gradient exactly. This reference custom backward does not support Hessians.
    """
    if student_logits.shape != teacher_logits.shape or student_logits.ndim < 1 or student_logits.numel() == 0:
        raise ValueError("Student/teacher need matching nonempty vocabulary tensors")
    if any(not x.is_floating_point() or not bool(torch.isfinite(x).all()) for x in (student_logits, teacher_logits)):
        raise ValueError("Distillation logits must be finite floating point values")
    if student_logits.device != teacher_logits.device:
        raise ValueError("Student and teacher must share a device")
    return _StableDistillCE.apply(student_logits, teacher_logits)


def _mad_zscore(history: deque[float], value: float) -> float | None:
    if len(history) < 3 or not math.isfinite(value):
        return None
    med = statistics.median(history)
    mad = statistics.median(abs(x - med) for x in history)
    scale = max(1.4826 * mad, abs(med) * 1e-4, 1e-8)
    return (value - med) / scale


def _role_groups(model) -> dict[str, list[Tensor]]:
    if hasattr(model, "parameter_groups_by_role"):
        return {k: list(v) for k, v in model.parameter_groups_by_role().items() if v}
    groups: dict[str, list[Tensor]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lm_head" in name:
            role = "lm_head"
        elif "embed" in name:
            role = "embedding"
        elif "norm" in name:
            role = "norm_1d"
        elif "router" in name or "gate" in name:
            role = "router" if p.ndim == 2 else "gate_1d"
        elif p.ndim == 2:
            role = "matrix_muon"
        else:
            role = "norm_1d"
        groups.setdefault(role, []).append(p)
    return groups


class SpikeForensicsTracker:
    """Rolling EMA/MAD spike detector and per-role root-cause classifier.

    Tracks per-role ``w_rms``, ``g_rms``, and ``gw_prod = mean(w * g)`` to distinguish
    ``nonfinite_corruption``, ``attention_logit_explosion``,
    ``activation_outlier_cascade``, ``benign_wd_end_of_training_grad_rise``,
    and ``bad_batch_data_outlier``.
    """

    def __init__(
        self,
        *,
        window_size: int = 50,
        ema_beta: float = 0.9,
        mad_z_thresh: float = 5.0,
        min_history: int = 5,
        attn_logit_thresh: float = 80.0,
        absmax_thresh: float = 50.0,
    ):
        if isinstance(window_size, bool) or window_size < 3:
            raise ValueError("window_size must be an integer >= 3")
        if isinstance(min_history, bool) or min_history < 3:
            raise ValueError("min_history must be an integer >= 3")
        if not math.isfinite(ema_beta) or not 0.0 <= ema_beta < 1.0:
            raise ValueError("ema_beta must lie in [0, 1)")
        if not math.isfinite(mad_z_thresh) or mad_z_thresh <= 0:
            raise ValueError("mad_z_thresh must be positive")
        self.window_size = window_size
        self.ema_beta = ema_beta
        self.mad_z_thresh = mad_z_thresh
        self.min_history = min_history
        self.attn_logit_thresh = attn_logit_thresh
        self.absmax_thresh = absmax_thresh
        self._loss_hist: deque[float] = deque(maxlen=window_size)
        self._grad_hist: deque[float] = deque(maxlen=window_size)
        self._attn_hist: deque[float] = deque(maxlen=window_size)
        self._absmax_hist: deque[float] = deque(maxlen=window_size)
        self._loss_ema: float | None = None
        self._grad_ema: float | None = None
        self._max_lr_seen: float | None = None
        self._initial_role_w_rms: dict[str, float] = {}

    @torch.no_grad()
    def observe_step(
        self,
        model,
        step: int,
        loss: float | Tensor,
        *,
        outputs: dict[str, Any] | None = None,
        lr: float | None = None,
        max_lr: float | None = None,
        max_attn_logit: float | None = None,
        absmax_to_rms: float | None = None,
    ) -> dict[str, Any]:
        loss_val = float(loss.detach()) if isinstance(loss, Tensor) else float(loss)
        observations = _observations(outputs) if outputs is not None else {}
        if max_attn_logit is None:
            max_attn_logit = _reduce(observations, ("max_attn_logit", "max_attn_logits", "attn_logit_max", "max_logit"))
        if absmax_to_rms is None:
            absmax_to_rms = _reduce(observations, ("absmax_to_rms", "hidden_absmax_to_rms"))
        if absmax_to_rms is None and outputs is not None:
            act_names = ("pre_norm", "pre_norm_activations", "prenorm_activations",
                         "pre_norm_hidden_states", "residual", "residual_activations",
                         "residual_stream", "residual_states")
            act_ratios = []
            for aname in act_names:
                for val in observations.get(aname, []):
                    if isinstance(val, Tensor) and val.numel():
                        act = val.detach().float()
                        act_rms = act.square().mean().sqrt().clamp_min(1e-30)
                        act_ratios.append(float(act.abs().max() / act_rms))
            if act_ratios:
                absmax_to_rms = max(act_ratios)
            else:
                hidden = _values(observations, "hidden_states", "hidden", "last_hidden_state", "logits")
                if hidden is not None:
                    rms = float(hidden.square().mean().sqrt())
                    absmax_to_rms = float(hidden.abs().max()) / max(rms, 1e-30)

        nonfinite = not math.isfinite(loss_val)
        if max_attn_logit is not None and not math.isfinite(max_attn_logit):
            nonfinite = True
        if absmax_to_rms is not None and not math.isfinite(absmax_to_rms):
            nonfinite = True

        roles = _role_groups(model)
        per_role: dict[str, dict[str, float | int | None]] = {}
        total_grad_sq = 0.0
        for role, params in roles.items():
            w_sq = 0.0
            g_sq = 0.0
            gw_sum = 0.0
            numel = 0
            has_grad = False
            for p in params:
                pf = _local_tensor(p.detach()).float()
                if not bool(torch.isfinite(pf).all()):
                    nonfinite = True
                w_sq += float(pf.square().sum())
                numel += pf.numel()
                if p.grad is not None:
                    has_grad = True
                    g = _local_tensor(p.grad.detach())
                    if g.is_sparse:
                        g = g.coalesce().values()
                        gf = g.float()
                        if not bool(torch.isfinite(gf).all()):
                            nonfinite = True
                        g_sq += float(gf.square().sum())
                    else:
                        gf = g.float()
                        if not bool(torch.isfinite(gf).all()):
                            nonfinite = True
                        g_sq += float(gf.square().sum())
                        gw_sum += float((pf * gf).sum())
            total_grad_sq += g_sq
            w_rms = math.sqrt(w_sq / max(1, numel)) if numel else 0.0
            g_rms = math.sqrt(g_sq / max(1, numel)) if (has_grad and numel) else None
            gw_prod = (gw_sum / max(1, numel)) if has_grad and numel else None
            if role not in self._initial_role_w_rms and math.isfinite(w_rms):
                self._initial_role_w_rms[role] = w_rms
            per_role[role] = {
                "w_rms": w_rms,
                "g_rms": g_rms,
                "gw_prod": gw_prod,
                "numel": numel,
            }

        grad_norm = math.sqrt(total_grad_sq) if math.isfinite(total_grad_sq) else float("nan")
        if not math.isfinite(grad_norm):
            nonfinite = True

        if lr is not None and math.isfinite(lr) and lr > 0:
            self._max_lr_seen = lr if self._max_lr_seen is None else max(self._max_lr_seen, lr)
        ref_max_lr = max_lr if max_lr is not None else self._max_lr_seen

        loss_z = _mad_zscore(self._loss_hist, loss_val) if len(self._loss_hist) >= self.min_history else None
        grad_z = _mad_zscore(self._grad_hist, grad_norm) if len(self._grad_hist) >= self.min_history else None
        attn_z = (
            _mad_zscore(self._attn_hist, max_attn_logit)
            if max_attn_logit is not None and len(self._attn_hist) >= self.min_history
            else None
        )
        absmax_z = (
            _mad_zscore(self._absmax_hist, absmax_to_rms)
            if absmax_to_rms is not None and len(self._absmax_hist) >= self.min_history
            else None
        )

        loss_spike = (
            (loss_z is not None and loss_z >= self.mad_z_thresh)
            or (self._loss_ema is not None and math.isfinite(loss_val) and loss_val > max(1.5 * self._loss_ema, self._loss_ema + 0.5))
        )
        grad_spike = (
            (grad_z is not None and grad_z >= self.mad_z_thresh)
            or (self._grad_ema is not None and math.isfinite(grad_norm) and grad_norm > 1.8 * self._grad_ema)
        )
        grad_rise = grad_spike or (
            (grad_z is not None and grad_z >= 2.5)
            or (self._grad_ema is not None and math.isfinite(grad_norm) and grad_norm > 1.25 * self._grad_ema)
        )
        attn_exploded = (
            max_attn_logit is not None
            and math.isfinite(max_attn_logit)
            and (
                max_attn_logit > self.attn_logit_thresh
                or (attn_z is not None and attn_z >= self.mad_z_thresh and max_attn_logit > 25.0)
            )
        )
        activation_exploded = (
            absmax_to_rms is not None
            and math.isfinite(absmax_to_rms)
            and (
                absmax_to_rms > self.absmax_thresh
                or (absmax_z is not None and absmax_z >= self.mad_z_thresh and absmax_to_rms > 15.0)
            )
        )
        lr_decayed = (
            lr is not None
            and ref_max_lr is not None
            and ref_max_lr > 0
            and (lr / ref_max_lr) <= 0.4
        )
        matrix_shrunk = any(
            role in self._initial_role_w_rms
            and per_role[role]["w_rms"] < self._initial_role_w_rms[role] * 0.98
            for role in ("matrix_muon",)
            if role in per_role
        )
        benign_wd_rise = (
            not nonfinite
            and not attn_exploded
            and not activation_exploded
            and not loss_spike
            and grad_rise
            and (lr_decayed or matrix_shrunk)
        )

        candidates: list[str] = []
        if nonfinite:
            candidates.append("nonfinite_corruption")
        if attn_exploded:
            candidates.append("attention_logit_explosion")
        if activation_exploded:
            candidates.append("activation_outlier_cascade")
        if benign_wd_rise:
            candidates.append("benign_wd_end_of_training_grad_rise")
        if (loss_spike or grad_spike) and not (nonfinite or attn_exploded or activation_exploded or benign_wd_rise):
            candidates.append("bad_batch_data_outlier")

        root_cause = candidates[0] if candidates else "healthy"
        spike_detected = root_cause in {
            "nonfinite_corruption",
            "attention_logit_explosion",
            "activation_outlier_cascade",
            "bad_batch_data_outlier",
        }
        benign = root_cause == "benign_wd_end_of_training_grad_rise"

        recommendations: list[str] = []
        if root_cause == "nonfinite_corruption":
            recommendations.append("Rollback to last finite checkpoint; inspect precision/overflow.")
        elif root_cause == "attention_logit_explosion":
            recommendations.append("Enable QK-Norm, MuonClip/QK-Clip, or logit softcapping.")
        elif root_cause == "activation_outlier_cascade":
            recommendations.append("Inspect pre-norm residuals, SwiGLU clamp, or RHT/quantization scale.")
        elif root_cause == "benign_wd_end_of_training_grad_rise":
            recommendations.append("No action needed: expected grad-norm rise under LR decay + weight decay without loss spike.")
        elif root_cause == "bad_batch_data_outlier":
            recommendations.append("Skip or replay batch; inspect token NLL tail for corrupted document.")

        # Update rolling baselines only when state is finite and not a catastrophic loss spike.
        if not nonfinite and not spike_detected:
            self._loss_hist.append(loss_val)
            self._grad_hist.append(grad_norm)
            self._loss_ema = loss_val if self._loss_ema is None else self.ema_beta * self._loss_ema + (1.0 - self.ema_beta) * loss_val
            self._grad_ema = grad_norm if self._grad_ema is None else self.ema_beta * self._grad_ema + (1.0 - self.ema_beta) * grad_norm
            if max_attn_logit is not None:
                self._attn_hist.append(max_attn_logit)
            if absmax_to_rms is not None:
                self._absmax_hist.append(absmax_to_rms)

        return {
            "step": int(step),
            "loss": loss_val,
            "grad_norm": grad_norm,
            "lr": lr,
            "loss_ema": self._loss_ema,
            "grad_ema": self._grad_ema,
            "loss_mad_z": loss_z,
            "grad_mad_z": grad_z,
            "max_attn_logit": max_attn_logit,
            "absmax_to_rms": absmax_to_rms,
            "per_role": per_role,
            "spike_detected": spike_detected,
            "benign": benign,
            "root_cause": root_cause,
            "candidates": candidates,
            "recommendations": recommendations,
        }

    def state_dict(self) -> dict[str, Any]:
        """Return JSON-safe rolling baseline and history state for checkpointing."""
        return {
            "version": 1,
            "window_size": self.window_size,
            "ema_beta": self.ema_beta,
            "mad_z_thresh": self.mad_z_thresh,
            "min_history": self.min_history,
            "attn_logit_thresh": self.attn_logit_thresh,
            "absmax_thresh": self.absmax_thresh,
            "loss_hist": list(self._loss_hist),
            "grad_hist": list(self._grad_hist),
            "attn_hist": list(self._attn_hist),
            "absmax_hist": list(self._absmax_hist),
            "loss_ema": self._loss_ema,
            "grad_ema": self._grad_ema,
            "max_lr_seen": self._max_lr_seen,
            "initial_role_w_rms": dict(self._initial_role_w_rms),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore rolling baselines, histories, and initial role RMS references."""
        if not isinstance(state, dict):
            raise ValueError("SpikeForensicsTracker state must be a mapping")
        self._loss_hist = deque((float(x) for x in state.get("loss_hist", ())), maxlen=self.window_size)
        self._grad_hist = deque((float(x) for x in state.get("grad_hist", ())), maxlen=self.window_size)
        self._attn_hist = deque((float(x) for x in state.get("attn_hist", ())), maxlen=self.window_size)
        self._absmax_hist = deque((float(x) for x in state.get("absmax_hist", ())), maxlen=self.window_size)
        loss_ema = state.get("loss_ema")
        grad_ema = state.get("grad_ema")
        max_lr_seen = state.get("max_lr_seen")
        self._loss_ema = None if loss_ema is None else float(loss_ema)
        self._grad_ema = None if grad_ema is None else float(grad_ema)
        self._max_lr_seen = None if max_lr_seen is None else float(max_lr_seen)
        init_rms = state.get("initial_role_w_rms", {})
        if not isinstance(init_rms, dict):
            raise ValueError("initial_role_w_rms must be a mapping")
        self._initial_role_w_rms = {str(k): float(v) for k, v in init_rms.items()}
