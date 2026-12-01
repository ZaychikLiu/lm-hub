"""CORE-22 downstream evaluation harness and long-context retrieval checks.

Supports both JSONL task evaluation from ``tasks_dir`` and deterministic
CPU synthetic smoke checks (``smoke=True``) to verify all 22 task pipelines
without claiming pretraining benchmark scores.
"""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import random
from typing import Any

import torch
import torch.nn.functional as F

from .eval import _device, _evaluation, _logits
from .tokenizer import ByteTokenizer
from ..scaling.universal import transform_downstream_trajectory

CORE_22_TASKS: tuple[dict[str, Any], ...] = (
    # Commonsense reasoning
    {"id": "piqa", "category": "commonsense", "metric": "acc", "random_baseline": 0.5},
    {"id": "winogrande", "category": "commonsense", "metric": "acc", "random_baseline": 0.5},
    {"id": "hellaswag", "category": "commonsense", "metric": "acc_norm", "random_baseline": 0.25},
    {"id": "arc_easy", "category": "commonsense", "metric": "acc", "random_baseline": 0.25},
    {"id": "arc_challenge", "category": "commonsense", "metric": "acc_norm", "random_baseline": 0.25},
    {"id": "boolq", "category": "commonsense", "metric": "acc", "random_baseline": 0.5},
    {"id": "openbook_qa", "category": "commonsense", "metric": "acc_norm", "random_baseline": 0.25},
    {"id": "social_iqa", "category": "commonsense", "metric": "acc", "random_baseline": 1.0 / 3.0},
    {"id": "commonsense_qa", "category": "commonsense", "metric": "acc", "random_baseline": 0.2},
    # World & factual knowledge
    {"id": "mmlu", "category": "knowledge", "metric": "acc", "random_baseline": 0.25},
    {"id": "triviaqa", "category": "knowledge", "metric": "em", "random_baseline": 0.0},
    {"id": "nq", "category": "knowledge", "metric": "em", "random_baseline": 0.0},
    {"id": "jeopardy", "category": "knowledge", "metric": "em", "random_baseline": 0.0},
    # Language understanding & reading
    {"id": "lambada", "category": "language", "metric": "acc", "random_baseline": 0.0},
    {"id": "squad", "category": "language", "metric": "em", "random_baseline": 0.0},
    {"id": "coqa", "category": "language", "metric": "em", "random_baseline": 0.0},
    {"id": "copa", "category": "language", "metric": "acc", "random_baseline": 0.5},
    {"id": "winograd", "category": "language", "metric": "acc", "random_baseline": 0.5},
    # Symbolic, math & structured comprehension
    {"id": "gsm8k", "category": "symbolic", "metric": "em", "random_baseline": 0.0},
    {"id": "bbh", "category": "symbolic", "metric": "acc", "random_baseline": 0.25},
    {"id": "agi_eval", "category": "symbolic", "metric": "acc", "random_baseline": 0.25},
    {"id": "race", "category": "symbolic", "metric": "acc", "random_baseline": 0.25},
)


_CORE_22_BY_ID: dict[str, dict[str, Any]] = {task["id"]: task for task in CORE_22_TASKS}


def center_core_score(raw_acc: float, random_baseline: float) -> float:
    """Normalize raw accuracy relative to the task's random-guess baseline."""
    if not math.isfinite(raw_acc) or not math.isfinite(random_baseline):
        raise ValueError("raw_acc and random_baseline must be finite")
    if not 0.0 <= random_baseline < 1.0:
        raise ValueError("random_baseline must lie in [0.0, 1.0)")
    return float((raw_acc - random_baseline) / (1.0 - random_baseline))


def compute_core_logit_trajectory(
    task_id: str,
    steps: Sequence[float],
    accuracies: Sequence[float],
) -> dict[str, Any]:
    """Convert raw CORE-22 task accuracies along training steps into logit trajectories."""
    if task_id not in _CORE_22_BY_ID:
        raise ValueError(f"Unknown CORE-22 task_id {task_id!r}")
    task = _CORE_22_BY_ID[task_id]
    floor = float(task["random_baseline"])
    traj = transform_downstream_trajectory(
        steps,
        accuracies,
        metric="acc",
        random_chance_floor=floor,
        offset=0.0,
    )
    return {
        "task_id": task_id,
        "category": task["category"],
        "metric": task["metric"],
        "random_baseline": floor,
        "offset": traj["offset"],
        "shift": traj["shift"],
        "steps": traj["steps"],
        "accuracies": [float(a) for a in accuracies],
        "logit_accuracies": traj["transformed"],
        "losses": traj["losses"],
    }


def _valid_token_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Token ID must be a nonnegative integer, got {value!r}")
    return value


def _encode_item(record: dict[str, Any], tokenizer: ByteTokenizer, vocab_size: int) -> tuple[list[int], list[list[int]], int]:
    if not isinstance(record, dict):
        raise ValueError("Task record must be a JSON object")
    if vocab_size < 2:
        raise ValueError("vocab_size must be >= 2")
    raw_label = record.get("label")
    if isinstance(raw_label, bool) or not isinstance(raw_label, int):
        raise ValueError(f"Choice label must be an integer, got {raw_label!r}")
    label = raw_label
    if "prompt_ids" in record and "choices" in record:
        raw_prompt = record["prompt_ids"]
        raw_choices = record["choices"]
        if not isinstance(raw_prompt, list) or not raw_prompt or not isinstance(raw_choices, list) or not raw_choices:
            raise ValueError("Record requires nonempty prompt_ids and choices")
        prompt_ids = [_valid_token_id(t) % vocab_size for t in raw_prompt]
        if all(isinstance(c, list) for c in raw_choices):
            choices = [[_valid_token_id(t) % vocab_size for t in c] for c in raw_choices]
        elif any(isinstance(c, list) for c in raw_choices):
            raise ValueError("Choices cannot mix token-ID lists and strings")
        else:
            choices = [tokenizer.encode(str(c)) or [0] for c in raw_choices]
            choices = [[t % vocab_size for t in c] for c in choices]
    elif ("prompt" in record or "context" in record) and "choices" in record:
        raw_choices = record["choices"]
        if not isinstance(raw_choices, list) or not raw_choices:
            raise ValueError("Record requires nonempty choices list")
        text = str(record.get("prompt", record.get("context", "")))
        prompt_ids = [t % vocab_size for t in (tokenizer.encode(text) or [0])]
        choices = [[t % vocab_size for t in (tokenizer.encode(str(c)) or [0])] for c in raw_choices]
    else:
        raise ValueError("Task record requires prompt_ids/prompt/context, choices, and label")
    if not 0 <= label < len(choices) or any(not c for c in choices):
        raise ValueError("Invalid choice label or empty choice continuation")
    return prompt_ids, choices, label


def _score_choice_example(model, prompt_ids: list[int], choices: list[list[int]], *, normalize_by_length: bool) -> int:
    if not prompt_ids:
        raise ValueError("prompt_ids cannot be empty")
    if not choices or any(not c for c in choices):
        raise ValueError("choices must be nonempty with nonempty continuations")
    device = _device(model)
    max_seq = getattr(getattr(model, "config", None), "seq_len", None)
    if max_seq is not None:
        max_seq = int(max_seq)
        if max_seq < 2:
            raise ValueError(f"model seq_len must be >= 2, got {max_seq}")
    scores: list[float] = []
    for choice in choices:
        full = prompt_ids + choice
        if max_seq is not None and len(full) > max_seq:
            keep_prompt = max(1, max_seq - len(choice))
            prompt_slice = prompt_ids[-keep_prompt:]
            full = (prompt_slice + choice)[-max_seq:]
            c_len = min(len(choice), len(full) - 1)
        else:
            c_len = len(choice)
        p_len = len(full) - c_len
        if p_len < 1 or c_len < 1:
            raise ValueError("Choice scoring requires at least one prompt token and one continuation token")
        x = torch.tensor([full], dtype=torch.long, device=device)
        logits = _logits(model, x)
        pred_logits = logits[0, p_len - 1 : p_len + c_len - 1]
        targets = x[0, p_len : p_len + c_len]
        nll = F.cross_entropy(pred_logits, targets, reduction="mean" if normalize_by_length else "sum")
        val = float(nll.item())
        if not math.isfinite(val):
            raise ValueError("Non-finite cross-entropy encountered during CORE evaluation")
        scores.append(val)
    return min(range(len(scores)), key=scores.__getitem__)


def _synthetic_smoke_examples(task_idx: int, *, vocab_size: int, max_seq: int, seed: int) -> list[tuple[list[int], list[list[int]], int]]:
    rng = random.Random(seed + task_idx * 97)
    seq_cap = min(16, max(4, max_seq))
    p_len = max(2, min(8, seq_cap - 4))
    c_len = max(1, min(4, seq_cap - p_len))
    examples = []
    for _ in range(2):
        prompt = [rng.randrange(vocab_size) for _ in range(p_len)]
        choices = [[rng.randrange(vocab_size) for _ in range(c_len)] for _ in range(4)]
        label = rng.randrange(4)
        examples.append((prompt, choices, label))
    return examples


def evaluate_core22(model, *, tasks_dir: Path | None = None, smoke: bool = False, seed: int = 42) -> dict:
    """Evaluate a model on the 22 CORE tasks from JSONL files or synthetic smoke prompts."""
    if tasks_dir is None and not smoke:
        raise ValueError("Pass tasks_dir or smoke=True")

    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 259))
    max_seq = int(getattr(getattr(model, "config", None), "seq_len", 16))
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    if max_seq < 2:
        raise ValueError(f"model seq_len must be >= 2, got {max_seq}")
    tokenizer = ByteTokenizer()
    root = Path(tasks_dir) if tasks_dir is not None else None
    if root is not None and not root.is_dir():
        raise FileNotFoundError(f"tasks_dir does not exist: {root}")

    threads = torch.get_num_threads()
    task_results: dict[str, dict[str, Any]] = {}
    centered_scores: list[float] = []
    raw_accs: list[float] = []

    try:
        torch.set_num_threads(1)
        with _evaluation(model):
            for idx, task in enumerate(CORE_22_TASKS):
                tid = task["id"]
                normalize = task["metric"] == "acc_norm"
                task_path = root / f"{tid}.jsonl" if root is not None else None

                examples: list[tuple[list[int], list[list[int]], int]] = []
                source = "synthetic_smoke"
                if task_path is not None and task_path.is_file():
                    source = "jsonl"
                    for line in task_path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            examples.append(_encode_item(json.loads(line), tokenizer, vocab_size))
                elif smoke:
                    examples = _synthetic_smoke_examples(idx, vocab_size=vocab_size, max_seq=max_seq, seed=seed)
                else:
                    continue

                if not examples:
                    raise ValueError(f"Task {tid} has zero examples")
                correct = sum(
                    int(_score_choice_example(model, prompt, choices, normalize_by_length=normalize) == label)
                    for prompt, choices, label in examples
                )
                raw_acc = correct / len(examples)
                centered = center_core_score(raw_acc, float(task["random_baseline"]))
                task_results[tid] = {
                    "category": task["category"],
                    "metric": task["metric"],
                    "random_baseline": float(task["random_baseline"]),
                    "raw_acc": raw_acc,
                    "centered_score": centered,
                    "num_examples": len(examples),
                    "source": source,
                }
                raw_accs.append(raw_acc)
                centered_scores.append(centered)
    finally:
        torch.set_num_threads(threads)

    if not task_results:
        raise ValueError("No CORE-22 task files found in tasks_dir")

    mean_raw = sum(raw_accs) / len(raw_accs)
    mean_centered = sum(centered_scores) / len(centered_scores)
    if not (math.isfinite(mean_raw) and math.isfinite(mean_centered)):
        raise ValueError("CORE-22 aggregation produced non-finite metrics")

    is_smoke_only = smoke and all(entry["source"] == "synthetic_smoke" for entry in task_results.values())
    payload: dict[str, Any] = {
        "schema": "lmhub-core22-v1",
        "mode": "smoke_synthetic" if is_smoke_only else ("mixed_smoke" if smoke else "tasks_dir"),
        "status": "scaffold_only" if is_smoke_only else "evaluated",
        "seed": seed,
        "num_tasks_evaluated": len(task_results),
        "raw_mean_acc": mean_raw,
        "core_score": mean_centered,
        "tasks": task_results,
    }
    if is_smoke_only:
        payload["note"] = "Synthetic smoke pipeline check only; never treat as real pretraining CORE scores."
    return payload


def evaluate_long_context(
    model,
    *,
    seq_lengths: tuple[int, ...] = (32, 64),
    seed: int = 42,
    strict_length: bool = False,
) -> dict:
    """Evaluate causal NLL/BPB and synthetic needle retrieval across in-window and extrapolated lengths."""
    if not seq_lengths:
        raise ValueError("seq_lengths cannot be empty")
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 259))
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    model_seq_len = getattr(getattr(model, "config", None), "seq_len", None)
    if model_seq_len is not None:
        model_seq_len = int(model_seq_len)
        if model_seq_len < 4:
            raise ValueError(f"model seq_len must be >= 4 for long-context evaluation, got {model_seq_len}")

    device = _device(model)
    threads = torch.get_num_threads()
    results: dict[str, dict[str, Any]] = {}

    try:
        torch.set_num_threads(1)
        with _evaluation(model):
            for length in seq_lengths:
                if not isinstance(length, int) or isinstance(length, bool) or length < 8:
                    raise ValueError(f"Each seq_length must be an integer >= 8, got {length!r}")
                gen = torch.Generator(device="cpu").manual_seed(seed + length)
                stream = torch.randint(0, vocab_size, (1, length + 1), generator=gen, dtype=torch.long).to(device)
                is_extrapolated = model_seq_len is not None and length > model_seq_len
                context_regime = "extrapolated" if is_extrapolated else "in_window"

                def _run_at_length(eval_len: int) -> tuple[float, float, float, float]:
                    if eval_len < 4:
                        raise ValueError(f"Effective evaluation window must be >= 4, got {eval_len}")
                    total_nll = 0.0
                    total_tokens = 0
                    for start in range(0, length, eval_len):
                        end = min(start + eval_len, length)
                        x = stream[:, start:end]
                        y = stream[:, start + 1 : end + 1]
                        logits = _logits(model, x)
                        nll = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
                        total_nll += float(nll.item())
                        total_tokens += int(y.numel())

                    mean_nll = total_nll / max(1, total_tokens)
                    bpb = mean_nll / math.log(2.0)

                    rng = random.Random(seed + length * 13)
                    needle_low = min(4, max(0, vocab_size - 2))
                    prompts: list[list[int]] = []
                    answers: list[int] = []
                    for idx in range(8):
                        ans = rng.randrange(needle_low, vocab_size) if vocab_size > needle_low else 0
                        prompt = [0] * (eval_len - 1) + [1]
                        pos = (idx * max(1, (eval_len - 3) // 8)) % max(1, eval_len - 2)
                        prompt[pos : pos + 2] = [1 % vocab_size, ans]
                        prompts.append(prompt)
                        answers.append(ans)
                    nx = torch.tensor(prompts, dtype=torch.long, device=device)
                    ny = torch.tensor(answers, dtype=torch.long, device=device)
                    nlogits = _logits(model, nx)[:, -1]
                    needle_acc = float((nlogits.argmax(-1) == ny).float().mean().item())
                    needle_loss = float(F.cross_entropy(nlogits, ny).item())
                    return mean_nll, bpb, needle_acc, needle_loss

                fallback_reason: str | None = None
                try:
                    mean_nll, bpb, needle_acc, needle_loss = _run_at_length(length)
                    eff_len = length
                    windowed = False
                    clamped = False
                    evaluation_mode = "extrapolated_full" if is_extrapolated else "in_window"
                except (RuntimeError, ValueError, IndexError) as exc:
                    if not (is_extrapolated and not strict_length and model_seq_len is not None):
                        raise
                    eff_len = model_seq_len
                    mean_nll, bpb, needle_acc, needle_loss = _run_at_length(eff_len)
                    windowed = True
                    clamped = True
                    evaluation_mode = "windowed_fallback"
                    fallback_reason = type(exc).__name__

                if not all(math.isfinite(v) for v in (mean_nll, bpb, needle_acc, needle_loss)):
                    raise ValueError("Non-finite long-context metric encountered")

                results[str(length)] = {
                    "requested_seq_len": length,
                    "effective_window": eff_len,
                    "context_regime": context_regime,
                    "in_window": not is_extrapolated,
                    "extrapolated": is_extrapolated,
                    "extrapolation_ratio": float(length / model_seq_len) if model_seq_len else 1.0,
                    "evaluation_mode": evaluation_mode,
                    "windowed": windowed,
                    "clamped": clamped,
                    "fallback_reason": fallback_reason,
                    "causal_nll": mean_nll,
                    "causal_bpb": bpb,
                    "needle_acc": needle_acc,
                    "needle_loss": needle_loss,
                }
    finally:
        torch.set_num_threads(threads)

    return {
        "schema": "lmhub-long-context-v1",
        "seed": seed,
        "model_seq_len": model_seq_len,
        "in_window_lengths": [l for l in seq_lengths if model_seq_len is None or l <= model_seq_len],
        "extrapolated_lengths": [l for l in seq_lengths if model_seq_len is not None and l > model_seq_len],
        "clamped_lengths": [l for l in seq_lengths if results[str(l)]["clamped"]],
        "results": results,
    }
