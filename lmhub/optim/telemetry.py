"""Internal health diagnostics; unavailable observations are reported as None."""
from __future__ import annotations
import math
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


class InternalHealthMonitor:
    """Snapshot before stepping, then collect gradients and post-step diagnostics.

    Scalar telemetry may be nested by layer in ``outputs``. Thresholds are
    diagnostic heuristics rather than universal mathematical failure bounds.
    """
    def __init__(self):
        self._weights: dict[str, Tensor] = {}

    @torch.no_grad()
    def snapshot_weights(self, model):
        self._weights = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def collect_step(self, model, outputs, step, compute_svd=False) -> dict[str, Any]:
        observations = _observations(outputs)
        grad_sq, head_sq, delta_sq, weight_sq = 0.0, 0.0, 0.0, 0.0
        updated = False
        params = dict(model.named_parameters())
        head_ids = {id(p) for p in getattr(model, "lm_head", torch.nn.Identity()).parameters()}
        nonfinite = False
        for name, p in params.items():
            if p.grad is not None:
                g = p.grad.detach()
                if g.is_sparse:
                    g = g.coalesce().values()
                sq = float(g.float().square().sum())
                grad_sq += sq
                if "lm_head" in name or id(p) in head_ids:
                    head_sq += sq
                nonfinite |= not math.isfinite(sq)
            if name in self._weights:
                before = self._weights[name].to(p.device)
                delta_sq += float((p.float() - before.float()).square().sum())
                weight_sq += float(before.float().square().sum())
                updated = True
            nonfinite |= not bool(torch.isfinite(p).all())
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
            "effective_rank": None, "nll_p99": None, "alerts": [],
        }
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
            ranks = {name: compute_effective_rank(p) for name, p in params.items()
                     if p.ndim >= 2 and bool(torch.isfinite(p).all())}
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
