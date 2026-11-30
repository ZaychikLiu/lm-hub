"""Train/inference parity metrics with margin and recurrent-state diagnostics."""
from __future__ import annotations

import inspect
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
    from lmhub.models.mixers.linear import LINEAR_MIXER_TYPES
    config = getattr(model, "config", getattr(model, "cfg", None))
    mixers = config.resolved_layer_mixers() if config is not None and hasattr(config, "resolved_layer_mixers") else ()
    applicable = bool(set(LINEAR_MIXER_TYPES).intersection(mixers)) or getattr(config, "family", "") in ("linear", "hybrid")
    return {"chunk_vs_recurrent": check_chunk_vs_recurrent_parity(model, input_ids) if applicable else
            {"skipped": True, "reason": "No linear/recurrent mixer configured"},
            "batch_invariance": check_batch_invariance(model, input_ids),
            "precision": measure_precision_distortion(model, input_ids)}


def check_doc_boundary_isolation(model, doc_a: Tensor, doc_b: Tensor) -> dict[str, Any]:
    """Verify packed ``cu_seqlens`` execution isolates documents across boundaries.

    Compares ``model(cat([doc_a, doc_b]), cu_seqlens=[0, Ta, Ta+Tb])`` against
    standalone ``model(doc_a)`` and ``model(doc_b)``, and measures naive
    unpacked concatenation cross-document leakage as a control reference.
    """
    if not isinstance(doc_a, Tensor) or not isinstance(doc_b, Tensor):
        raise TypeError("doc_a and doc_b must be Tensors")
    if doc_a.dtype not in (torch.int32, torch.int64) or doc_b.dtype not in (torch.int32, torch.int64):
        raise TypeError("doc_a and doc_b must contain integer token IDs")
    a = doc_a.unsqueeze(0) if doc_a.ndim == 1 else doc_a
    b = doc_b.unsqueeze(0) if doc_b.ndim == 1 else doc_b
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0] or a.shape[1] < 1 or b.shape[1] < 1:
        raise ValueError("doc_a and doc_b must be nonempty 1-D or matching-batch 2-D token tensors")
    if "cu_seqlens" not in inspect.signature(model.forward).parameters:
        raise ValueError("Model forward() does not support packed cu_seqlens boundaries")

    len_a = a.shape[1]
    combined = torch.cat((a, b), dim=1)
    cu_seqlens = torch.tensor([0, len_a, len_a + b.shape[1]], dtype=torch.long, device=a.device)

    training = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            alone_a = _logits(model(a))
            alone_b = _logits(model(b))
            packed = _logits(model(combined, cu_seqlens=cu_seqlens))
            unpacked = _logits(model(combined))
    finally:
        for module, flag in training:
            module.training = flag

    packed_a = packed[:, :len_a]
    packed_b = packed[:, len_a:]
    naive_b = unpacked[:, len_a:]

    parity_a = compute_logit_parity(alone_a, packed_a)
    parity_b = compute_logit_parity(alone_b, packed_b)
    naive_leak = float((alone_b.float() - naive_b.float()).abs().max())
    isolated = (
        parity_a["finite"]
        and parity_b["finite"]
        and parity_a["max_abs_diff"] < 1e-5
        and parity_b["max_abs_diff"] < 1e-5
    )
    return {
        "isolated": isolated,
        "doc_a_parity": parity_a,
        "doc_b_parity": parity_b,
        "doc_a_max_abs_diff": parity_a["max_abs_diff"],
        "doc_b_max_abs_diff": parity_b["max_abs_diff"],
        "naive_concat_leak_max_abs_diff": naive_leak,
        "naive_leaks": naive_leak > 1e-6,
        "cu_seqlens": [0, int(len_a), int(len_a + b.shape[1])],
    }


def check_bitwise_and_reduction_invariance(
    model,
    input_ids: Tensor,
    targets: Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Check repeated-run bitwise determinism, microbatch reduction invariance, and dtype parity."""
    if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
        raise ValueError("input_ids must be a nonempty 2-D tensor")
    if targets is not None and targets.shape != input_ids.shape:
        raise ValueError("targets must match input_ids shape")

    training = [(module, module.training) for module in model.modules()]
    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        model.eval()
        with torch.no_grad():
            logits_1 = _logits(model(input_ids)).detach().clone()
            logits_2 = _logits(model(input_ids)).detach().clone()
            with torch.autocast(device_type=input_ids.device.type, dtype=dtype):
                lowp_logits = _logits(model(input_ids)).detach().clone()

            batch_size = input_ids.shape[0]
            batch_reduction_max_abs_diff = 0.0
            batch_reduction_bitwise = True
            if batch_size >= 2:
                per_item = torch.cat(
                    [_logits(model(input_ids[i:i + 1])) for i in range(batch_size)],
                    dim=0,
                )
                batch_reduction_max_abs_diff = float((logits_1.float() - per_item.float()).abs().max())
                batch_reduction_bitwise = bool(torch.equal(logits_1, per_item))

        bitwise_identical = bool(torch.equal(logits_1, logits_2))
        repeat_max_abs_diff = float((logits_1.float() - logits_2.float()).abs().max())
        dtype_parity = compute_logit_parity(logits_1, lowp_logits)

        grad_bitwise_identical = None
        grad_repeat_max_abs_diff = None
        grad_reduction_max_abs_diff = None
        loss_reduction_max_abs_diff = None
        if targets is not None and trainable:
            def run_grads(ids_arg: Tensor, tgt_arg: Tensor):
                out = model(ids_arg, targets=tgt_arg)
                loss = out["loss"] if isinstance(out, dict) and out.get("loss") is not None else F.cross_entropy(
                    _logits(out).float().reshape(-1, _logits(out).shape[-1]), tgt_arg.reshape(-1),
                )
                grads = torch.autograd.grad(loss, trainable, allow_unused=True)
                return loss.detach(), grads

            with torch.inference_mode(False), torch.enable_grad():
                loss_1, grads_1 = run_grads(input_ids, targets)
                loss_2, grads_2 = run_grads(input_ids, targets)
                diffs = [
                    float((g1.float() - g2.float()).abs().max())
                    for g1, g2 in zip(grads_1, grads_2)
                    if g1 is not None and g2 is not None
                ]
                grad_repeat_max_abs_diff = max(diffs, default=0.0)
                grad_bitwise_identical = all(
                    (g1 is None and g2 is None) or (g1 is not None and g2 is not None and torch.equal(g1, g2))
                    for g1, g2 in zip(grads_1, grads_2)
                )
                if batch_size >= 2:
                    micro_losses = []
                    micro_weights = []
                    acc_grads = [torch.zeros_like(p, dtype=torch.float32) for p in trainable]
                    total_valid = int(targets.ne(-100).sum())
                    for i in range(batch_size):
                        t_i = targets[i:i + 1]
                        valid_i = int(t_i.ne(-100).sum())
                        if valid_i == 0:
                            continue
                        l_i, g_i = run_grads(input_ids[i:i + 1], t_i)
                        weight = valid_i / max(1, total_valid)
                        micro_losses.append(float(l_i) * weight)
                        micro_weights.append(valid_i)
                        for idx, g in enumerate(g_i):
                            if g is not None:
                                acc_grads[idx] += g.float() * weight
                    if micro_weights:
                        loss_reduction_max_abs_diff = abs(float(loss_1) - sum(micro_losses))
                        grad_reduction_max_abs_diff = max(
                            (
                                float((g1.float() - ag).abs().max())
                                for g1, ag in zip(grads_1, acc_grads)
                                if g1 is not None
                            ),
                            default=0.0,
                        )
    finally:
        for module, flag in training:
            module.training = flag

    return {
        "bitwise_identical": bitwise_identical,
        "repeat_max_abs_diff": repeat_max_abs_diff,
        "batch_reduction_tested": input_ids.shape[0] >= 2,
        "batch_reduction_bitwise_identical": batch_reduction_bitwise,
        "batch_reduction_max_abs_diff": batch_reduction_max_abs_diff,
        "dtype": str(dtype).replace("torch.", ""),
        "dtype_parity": dtype_parity,
        "dtype_max_abs_diff": dtype_parity["max_abs_diff"],
        "grad_bitwise_identical": grad_bitwise_identical,
        "grad_repeat_max_abs_diff": grad_repeat_max_abs_diff,
        "loss_reduction_max_abs_diff": loss_reduction_max_abs_diff,
        "grad_reduction_max_abs_diff": grad_reduction_max_abs_diff,
    }
