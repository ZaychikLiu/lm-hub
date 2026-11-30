"""Token-weighted language evaluation and deterministic, synthetic micro probes.

These probes measure next-token exact match on explicitly encoded tasks; they are
not the full RULER benchmark or a proof of a model's circuit complexity class.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import itertools
import math
import random

import torch
import torch.nn.functional as F


def _device(model):
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cpu")


@contextmanager
def _evaluation(model):
    # Restore every submodule's flag, including intentionally frozen/eval layers.
    flags = [(module, module.training) for module in model.modules()] if hasattr(model, "modules") else []
    if hasattr(model, "eval"):
        model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        for module, training in flags:
            module.training = training


def _logits(model, inputs):
    output = model(inputs)
    if isinstance(output, Mapping):
        output = output["logits"]
    elif hasattr(output, "logits"):
        output = output.logits
    elif isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor) or output.ndim != 3:
        raise ValueError("model must return logits of shape [batch, sequence, vocabulary]")
    return output.float()


def _batch(batch, device, pad_id=-100):
    meta = batch if isinstance(batch, Mapping) else {}
    inputs = torch.as_tensor(meta.get("input_ids", batch), dtype=torch.long, device=device)
    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(0)
    if inputs.ndim != 2:
        raise ValueError("input_ids must have one or two dimensions")
    explicit = "targets" in meta or "labels" in meta
    if "cu_seqlens" in meta and not explicit:
        raise ValueError("packed batches require explicitly aligned targets or labels")
    if explicit:
        targets = torch.as_tensor(meta.get("targets", meta.get("labels")), dtype=torch.long, device=device)
        if targets.ndim == 1:
            targets = targets.unsqueeze(0)
    else:
        targets, inputs = inputs[:, 1:], inputs[:, :-1]
    if inputs.shape != targets.shape or inputs.numel() == 0:
        raise ValueError("inputs and targets must have matching, nonempty shapes")
    valid = (targets != pad_id) & (targets != -100)
    if "loss_mask" in meta:
        mask = torch.as_tensor(meta["loss_mask"], dtype=torch.bool, device=device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != targets.shape:
            raise ValueError("loss_mask must align with targets")
        valid &= mask
    return inputs, targets, valid, meta


def _segments(meta, inputs):
    """Validate flat packed boundaries; each segment is an independent sequence."""
    if "cu_seqlens" not in meta:
        return [(0, inputs.shape[1])]
    boundaries = torch.as_tensor(meta["cu_seqlens"])
    if (inputs.shape[0] != 1 or boundaries.ndim != 1 or boundaries.numel() < 2
            or boundaries.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise ValueError("cu_seqlens requires one flat sequence and a 1D integer boundary array")
    values = boundaries.tolist()
    if values[0] != 0 or values[-1] != inputs.shape[1] or any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("cu_seqlens must increase strictly from 0 to the packed token count")
    segments = list(zip(values, values[1:]))
    if "max_seqlen" in meta and int(meta["max_seqlen"]) != max(b - a for a, b in segments):
        raise ValueError("max_seqlen does not match cu_seqlens")
    return segments


def _nll(model, inputs, targets, valid, meta):
    # Reference-safe varlen evaluation: separate calls reset attention/recurrent
    # context and positions, without assuming a model implements packed kernels.
    losses = []
    for start, end in _segments(meta, inputs):
        logits = _logits(model, inputs[:, start:end])
        segment_targets = targets[:, start:end]
        segment_valid = valid[:, start:end]
        if logits.shape[:2] != segment_targets.shape:
            raise ValueError("logits do not align with targets")
        safe_targets = segment_targets.masked_fill(~segment_valid, -100)
        loss = F.cross_entropy(logits.flatten(0, 1), safe_targets.flatten(), reduction="none", ignore_index=-100).reshape(segment_targets.shape)
        if not torch.isfinite(loss[segment_valid]).all():
            raise ValueError("non-finite NLL encountered on scored targets")
        losses.append(loss)
    return torch.cat(losses, dim=1)


def _positions(meta, inputs):
    positions = [torch.arange(1, end - start + 1, device=inputs.device)
                 for start, end in _segments(meta, inputs)]
    return torch.cat(positions).expand_as(inputs)


def _byte_count(meta, targets, valid):
    """Count only scored target bytes; never infer byte length from token IDs."""
    if "num_bytes" in meta:
        count = float(meta["num_bytes"])
    else:
        lengths = meta.get("target_byte_lengths", meta.get("bytes_per_token"))
        if lengths is None and "tokenizer" in meta:
            tokenizer = meta["tokenizer"]
            ids = targets[valid].tolist()
            lengths = tokenizer.bytes_per_token(ids)
            lengths = torch.as_tensor(lengths).detach().cpu().to(torch.float64)
            if lengths.ndim != 1 or lengths.numel() != len(ids):
                raise ValueError("tokenizer must return one byte length per scored token")
            count = float(lengths.sum())
            if not torch.isfinite(lengths).all() or (lengths < 0).any():
                raise ValueError("byte lengths must be finite and nonnegative")
            return count
        if lengths is None:
            raise ValueError("exact BPB requires num_bytes (scored targets only), target_byte_lengths, or tokenizer metadata")
        lengths = torch.as_tensor(lengths).detach().cpu().to(torch.float64)
        if lengths.ndim == 1 and targets.shape[0] == 1:
            lengths = lengths.unsqueeze(0)
        if lengths.shape != targets.shape:
            raise ValueError("target_byte_lengths must align with targets")
        if not torch.isfinite(lengths).all() or (lengths < 0).any():
            raise ValueError("byte lengths must be finite and nonnegative")
        count = float(lengths[valid.detach().cpu()].sum())
    if not math.isfinite(count) or count < 0:
        raise ValueError("num_bytes must be finite and nonnegative")
    return count


def evaluate_bpb_and_cdf(model, token_batches, pad_id=-100) -> dict:
    """Compute FP32 NLL, exact BPB, and empirical token NLL quantiles.

    Batches may be mappings with aligned input_ids/targets (or labels), or raw
    sequences shifted internally. Exact BPB requires mapping metadata:
    ``num_bytes`` for scored targets, aligned ``target_byte_lengths``, or a
    ``tokenizer`` exposing bytes_per_token(ids). Special tokens carry zero bytes.
    Packed cu_seqlens are evaluated as independent model calls. Quantiles retain
    all scored token NLLs in CPU memory.
    """
    losses, total_bytes = [], 0.0
    with _evaluation(model):
        for batch in token_batches:
            x, y, valid, meta = _batch(batch, _device(model), pad_id)
            total_bytes += _byte_count(meta, y, valid)
            losses.append(_nll(model, x, y, valid, meta)[valid].cpu())
    values = torch.cat(losses) if losses else torch.empty(0)
    if not values.numel() or total_bytes <= 0:
        raise ValueError("evaluation requires scored tokens and positive target byte count")
    quantiles = dict(zip(("p50", "p90", "p95", "p99", "p99.9"), torch.quantile(values, torch.tensor([.5, .9, .95, .99, .999])).tolist()))
    return {"val_loss": float(values.double().mean()), "val_bpb": float(values.double().sum()) / (total_bytes * math.log(2)), "nll_quantiles": quantiles, "num_tokens": values.numel(), "num_bytes": total_bytes, **quantiles}


def evaluate_long_ppl_slope(model, long_batches, bucket_edges=(16, 32, 64, 128)) -> dict:
    """Fit mean token loss vs log target position, using inclusive bucket ends.

    Targets are at positions 1..T (zero-based source-token positions after a
    next-token shift), reset at each packed segment. Overflow is retained. The slope is descriptive evidence,
    not proof of causal use of distant context; compare controlled baselines.
    """
    edges = tuple(bucket_edges)
    if not edges or any(int(e) != e or e <= 0 for e in edges) or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("bucket_edges must be strictly increasing positive integers")
    sums, log_sums, counts = [0.] * (len(edges) + 1), [0.] * (len(edges) + 1), [0] * (len(edges) + 1)
    with _evaluation(model):
        for batch in long_batches:
            x, y, valid, meta = _batch(batch, _device(model))
            nll = _nll(model, x, y, valid, meta)
            positions = _positions(meta, x)
            buckets = torch.bucketize(positions.contiguous(), torch.tensor(edges, device=y.device), right=False)
            for idx in range(len(counts)):
                mask = valid & (buckets == idx)
                counts[idx] += int(mask.sum())
                sums[idx] += float(nll[mask].detach().cpu().double().sum())
                log_sums[idx] += float(positions[mask].detach().cpu().double().log().sum())
    if not sum(counts):
        raise ValueError("evaluation requires scored tokens")
    labels = [f"1-{edges[0]}"] + [f"{a + 1}-{b}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1] + 1}+"]
    xs = [s / n for s, n in zip(log_sums, counts) if n]
    ys = [s / n for s, n in zip(sums, counts) if n]
    xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
    denominator = sum((x - xm) ** 2 for x in xs)
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / denominator if denominator else None
    return {"loss_by_bucket": {key: s / n if n else None for key, s, n in zip(labels, sums, counts)}, "tokens_by_bucket": dict(zip(labels, counts)), "slope": slope, "slope_vs_log_t": slope}


def _validate_probe(vocab_size, seq_len):
    if vocab_size < 16 or seq_len < 8:
        raise ValueError("micro probes require vocab_size >= 16 and seq_len >= 8")


def _score(model, prompts, answers):
    # Prompts always have equal length, so no padding changes recurrent states.
    with _evaluation(model):
        x = torch.tensor(prompts, dtype=torch.long, device=_device(model))
        targets = torch.tensor(answers, dtype=torch.long, device=x.device)
        logits = _logits(model, x)[:, -1]
        correct = int((logits.argmax(-1) == targets).sum())
        loss = float(F.cross_entropy(logits, targets))
    return {"accuracy": correct / len(answers), "correct": correct, "trials": len(answers), "loss": loss}


def evaluate_phonebook(model, vocab_size, seq_len, n_pairs_list=(4, 8, 16), seed=42) -> dict:
    """Retrieve a value after [key,value] records followed by [query,key].

    Keys/values use separate vocabulary ranges; each key is queried across four
    independently drawn books. Noise token 0 and query marker 1 are reserved.
    """
    _validate_probe(vocab_size, seq_len)
    rng, results = random.Random(seed), {}
    midpoint = (vocab_size + 2) // 2
    for n_pairs in n_pairs_list:
        if not isinstance(n_pairs, int) or n_pairs <= 0 or n_pairs > midpoint - 2 or 2 * n_pairs + 2 > seq_len:
            raise ValueError("pair count must fit unique keys and sequence length")
        prompts, answers = [], []
        for _ in range(4):
            keys = rng.sample(range(2, midpoint), n_pairs)
            values = [rng.randrange(midpoint, vocab_size) for _ in keys]
            records = list(itertools.chain.from_iterable(zip(keys, values)))
            for key, value in zip(keys, values):
                prompts.append(records + [0] * (seq_len - len(records) - 2) + [1, key])
                answers.append(value)
        results[n_pairs] = _score(model, prompts, answers)
    if not results:
        raise ValueError("n_pairs_list cannot be empty")
    return {"by_n_pairs": results, "seed": seed, "task": "phonebook_exact_match"}


def evaluate_ruler_micro(model, vocab_size, seq_len, seed=42) -> dict:
    """Three token-coded retrieval tasks, not official RULER scores.

    niah: [1,value] amid zero noise, query 1. variable_tracking: repeated
    [variable,value] assignments, query [1,variable], return latest value.
    freq_aggregation: count a stream over tokens 4..7, query 1, return mode.
    """
    _validate_probe(vocab_size, seq_len)
    rng, result = random.Random(seed), {}
    for task in ("niah", "variable_tracking", "freq_aggregation"):
        prompts, answers = [], []
        for _ in range(32):
            if task == "niah":
                answer = rng.randrange(4, vocab_size)
                prompt = [0] * (seq_len - 1) + [1]
                position = rng.randrange(seq_len - 2)
                prompt[position:position + 2] = [1, answer]
            elif task == "variable_tracking":
                records, state = [], {}
                # Both variables assigned initially, then overwritten randomly.
                for i in range((seq_len - 2) // 2):
                    key = 2 + i if i < 2 else rng.choice((2, 3))
                    value = rng.randrange(4, vocab_size)
                    records.extend((key, value))
                    state[key] = value
                key = rng.choice((2, 3))
                prompt = records + [0] * (seq_len - len(records) - 2) + [1, key]
                answer = state[key]
            else:
                # Force a unique mode without a positional answer shortcut.
                answer = rng.randrange(4, 8)
                others = [x for x in range(4, 8) if x != answer]
                stream = [answer] * ((seq_len - 1) // 2 + 1)
                stream += [rng.choice(others) for _ in range(seq_len - 1 - len(stream))]
                rng.shuffle(stream)
                prompt = stream + [1]
            prompts.append(prompt)
            answers.append(answer)
        result[task] = _score(model, prompts, answers)
    return {**result, "seed": seed, "benchmark": "ruler_inspired_micro"}


def evaluate_state_tracking_nc1(model, vocab_size, seq_len, depth=8, seed=42) -> dict:
    """Token-coded parity, sum mod 5, and noncommutative S5 tracking.

    Operation tokens 2/3 encode a transposition (0 1) and a 5-cycle. The
    Queries [1,2] and [1,3] select parity and sum mod 5 respectively. The
    permutation query [1,point] asks for the image of a point (tokens 4..8).
    These finite micro probes do not establish NC1/TC0 class separation.
    """
    _validate_probe(vocab_size, seq_len)
    if not isinstance(depth, int) or depth < 1 or depth + 2 > seq_len:
        raise ValueError("depth must be positive and leave room for a two-token query")
    rng, results = random.Random(seed), {}
    for task in ("parity", "modular_sum", "permutation_group"):
        prompts, answers = [], []
        for _ in range(32):
            if task == "parity":
                values = [rng.randrange(2) for _ in range(depth)]
                operations, answer, query = [v + 4 for v in values], sum(values) % 2 + 4, [1, 2]
            elif task == "modular_sum":
                values = [rng.randrange(5) for _ in range(depth)]
                operations, answer, query = [v + 4 for v in values], sum(values) % 5 + 4, [1, 3]
            else:
                operations = [rng.choice((2, 3)) for _ in range(depth)]
                point = rng.randrange(5)
                state = point
                for op in operations:
                    state = (1 - state if state < 2 else state) if op == 2 else (state + 1) % 5
                answer, query = state + 4, [1, point + 4]
            prompts.append(operations + [0] * (seq_len - depth - 2) + query)
            answers.append(answer)
        results[task] = _score(model, prompts, answers)
    return {**results, "depth": depth, "seed": seed}


def compute_pass_at_k_and_pass_pow_k(trial_successes: list[list[bool]], k: int) -> dict:
    """Average unbiased pass@k and plug-in reliability (c/n)**k across tasks.

    pass^k assumes independent repeated trials and is not an unbiased estimator
    or an adversarial worst-case guarantee. Every task must supply at least k
    boolean trials; tasks receive equal weight regardless of sample count.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1 or not trial_successes:
        raise ValueError("k must be a positive integer and tasks cannot be empty")
    per_task = []
    for trials in trial_successes:
        if len(trials) < k or any(not isinstance(value, bool) for value in trials):
            raise ValueError("each task needs at least k boolean trials")
        n, c = len(trials), sum(trials)
        # Product form avoids huge binomial coefficients for long trial lists.
        failure = 0.0 if n - c < k else math.prod((n - c - i) / (n - i) for i in range(k))
        per_task.append({"n": n, "c": c, "pass@k": 1 - failure, "pass^k": (c / n) ** k})
    return {"k": k, "pass@k": sum(x["pass@k"] for x in per_task) / len(per_task), "pass^k": sum(x["pass^k"] for x in per_task) / len(per_task), "per_task": per_task}
