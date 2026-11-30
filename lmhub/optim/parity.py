"""Train/inference parity metrics with margin and recurrent-state diagnostics."""
from __future__ import annotations

from typing import Any
import torch
from torch import Tensor
from torch.nn import functional as F


def compute_logit_parity(logits_ref: Tensor, logits_cand: Tensor) -> dict[str, Any]:
    if logits_ref.shape != logits_cand.shape or logits_ref.ndim < 1:
        raise ValueError("Logits must have matching shapes and a vocabulary dimension")
    if logits_ref.numel() == 0 or logits_ref.shape[-1] == 0:
        raise ValueError("Logits must be nonempty")
    ref, cand = logits_ref.detach().float(), logits_cand.detach().float()
    diff = ref - cand
    k = min(20, ref.shape[-1])
    indices = ref.topk(k, dim=-1).indices
    logp = ref.gather(-1, indices).log_softmax(-1)
    logq = cand.gather(-1, indices).log_softmax(-1)
    kl = (logp.exp() * (logp - logq)).sum(-1).mean().clamp_min(0)
    flips = ref.argmax(-1) != cand.argmax(-1)
    best = ref.topk(min(2, ref.shape[-1]), dim=-1).values
    margins = best[..., 0] - best[..., 1] if best.shape[-1] == 2 else torch.full_like(best[..., 0], float("inf"))
    masks = {"<0.1": margins < .1, "0.1-0.5": (margins >= .1) & (margins < .5),
             "0.5-2.0": (margins >= .5) & (margins <= 2.), ">2.0": margins > 2.}
    buckets = {name: {"count": int(mask.sum()),
                      "top1_flip_rate": float(flips[mask].float().mean()) if bool(mask.any()) else None}
               for name, mask in masks.items()}
    r, c = ref.reshape(-1, ref.shape[-1]), cand.reshape(-1, cand.shape[-1])
    cosine = F.cosine_similarity(r, c, dim=-1)
    cosine = torch.where((r.norm(dim=-1) == 0) & (c.norm(dim=-1) == 0), 1., cosine)
    return {"max_abs_diff": float(diff.abs().max()), "mae": float(diff.abs().mean()),
            "cosine_sim": float(cosine.mean()), "top20_kl": float(kl),
            "top1_flip_rate": float(flips.float().mean()), "margin_buckets": buckets,
            "margin_bucketed_top1_flip_rate": {key: value["top1_flip_rate"] for key, value in buckets.items()},
            "finite": bool(torch.isfinite(ref).all() & torch.isfinite(cand).all())}


def _logits(output):
    return output["logits"] if isinstance(output, dict) else output


def _tensor_tree(value, prefix=""):
    if isinstance(value, Tensor):
        return {prefix: value}
    if isinstance(value, dict):
        return {k: t for name, child in value.items() for k, t in _tensor_tree(child, prefix + "/" + str(name)).items()}
    if isinstance(value, (tuple, list)):
        return {k: t for index, child in enumerate(value) for k, t in _tensor_tree(child, prefix + "/" + str(index)).items()}
    return {}


def _states(output):
    if not isinstance(output, dict):
        return {}
    for key in ("final_states", "final_state", "states", "state", "recurrent_states"):
        if key in output:
            return _tensor_tree(output[key])
    return {}


def _eval_pair(model, first, second):
    training = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            return first(), second()
    finally:
        for module, flag in training:
            module.training = flag


def check_chunk_vs_recurrent_parity(model, input_ids) -> dict[str, Any]:
    chunk, recurrent = _eval_pair(model,
        lambda: model(input_ids, exec_mode="chunkwise"),
        lambda: model(input_ids, exec_mode="recurrent"))
    result = compute_logit_parity(_logits(recurrent), _logits(chunk))
    a, b = _states(chunk), _states(recurrent)
    result["relative_final_state_drift"] = None
    if not a or not b:
        result["state_drift_available"] = False
        result["state_drift_reason"] = "Model did not expose final recurrent states"
    elif a.keys() != b.keys() or any(a[k].shape != b[k].shape for k in a):
        result["state_drift_available"] = False
        result["state_drift_reason"] = "Final-state structures differ between execution modes"
    else:
        numerator = sum(float((a[k].float() - b[k].float()).square().sum()) for k in a)
        denominator = sum(float(b[k].float().square().sum()) for k in b)
        result["relative_final_state_drift"] = (numerator / denominator) ** .5 if denominator else (0. if numerator == 0 else float("inf"))
        result["state_drift_available"] = True
    return result


def check_batch_invariance(model, input_ids) -> dict[str, Any]:
    if input_ids.shape[0] < 1:
        raise ValueError("Batch must contain at least one example")
    single, batched = _eval_pair(model, lambda: model(input_ids[:1]), lambda: model(input_ids))
    result = compute_logit_parity(_logits(single), _logits(batched)[:1])
    result["batch_size"] = input_ids.shape[0]
    result["nontrivial"] = input_ids.shape[0] > 1
    return result


def run_parity_suite(model, input_ids) -> dict[str, Any]:
    from .precision import measure_precision_distortion
    config = getattr(model, "config", getattr(model, "cfg", None))
    linear = {"fox", "retnet", "gla", "deltanet", "gdn", "kda", "gdn2", "stable_gdn2", "mamba2", "ttt_linear", "titans"}
    mixers = config.resolved_layer_mixers() if config is not None and hasattr(config, "resolved_layer_mixers") else ()
    applicable = bool(linear.intersection(mixers)) or getattr(config, "family", "") in ("linear", "hybrid")
    return {"chunk_vs_recurrent": check_chunk_vs_recurrent_parity(model, input_ids) if applicable else
            {"skipped": True, "reason": "No linear/recurrent mixer configured"},
            "batch_invariance": check_batch_invariance(model, input_ids),
            "precision": measure_precision_distortion(model, input_ids)}
