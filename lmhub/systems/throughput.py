"""Local-host synthetic micro-throughput harness for LM Hub models."""
from __future__ import annotations

import inspect
import time
import tracemalloc
from typing import Any

import torch
import torch.nn.functional as F

from lmhub.models.config import LMConfig
from lmhub.models.registry import build_model, get_preset
from lmhub.protocol.compute import audit_model_cost


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_nonnegative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _extract_step_state(result: Any) -> Any:
    if isinstance(result, tuple) and len(result) >= 2:
        return result[1]
    if isinstance(result, dict):
        for key in ("state", "cache", "past_key_values", "past_kv", "final_states"):
            if key in result:
                return result[key]
    return None


def _measure_kv_decode(
    model: torch.nn.Module,
    *,
    vocab_size: int,
    batch_size: int,
    decode_steps: int,
    device: torch.device,
) -> tuple[float | None, bool, float | None]:
    forward_step = getattr(model, "forward_step", None)
    if not callable(forward_step):
        return None, False, None

    try:
        sig = inspect.signature(forward_step)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        takes_state = len(params) >= 2 or any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        takes_state = False

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            step_tok = torch.randint(0, vocab_size, (batch_size, 1), device=device, dtype=torch.long)
            state: Any = None
            out = forward_step(step_tok, state) if takes_state else forward_step(step_tok)
            if takes_state:
                state = _extract_step_state(out)
            _sync_device(device)
            t0 = time.perf_counter()
            for _ in range(decode_steps):
                out = forward_step(step_tok, state) if takes_state else forward_step(step_tok)
                if takes_state:
                    state = _extract_step_state(out)
            _sync_device(device)
            elapsed_s = max(time.perf_counter() - t0, 1e-12)
            decode_tok_s = (batch_size * decode_steps) / elapsed_s
            return float(decode_tok_s), True, float(elapsed_s)
    except (NotImplementedError, ValueError, TypeError, AttributeError):
        return None, False, None
    finally:
        model.train(was_training)


def benchmark_model_throughput(
    config_or_preset: LMConfig | str,
    *,
    batch_size: int = 2,
    seq_len: int | None = None,
    warmup_steps: int = 1,
    measure_steps: int = 3,
    include_backward: bool = True,
    include_kv_decode: bool = True,
    decode_steps: int = 4,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Measure local-host synthetic prefill, backward, and optional step-decode throughput."""
    batch_size = _validate_positive_int("batch_size", batch_size)
    warmup_steps = _validate_nonnegative_int("warmup_steps", warmup_steps)
    measure_steps = _validate_positive_int("measure_steps", measure_steps)
    decode_steps = _validate_positive_int("decode_steps", decode_steps)

    preset_name: str | None = None
    if isinstance(config_or_preset, str):
        preset_name = config_or_preset
        overrides = {"seq_len": _validate_positive_int("seq_len", seq_len)} if seq_len is not None else {}
        config = get_preset(config_or_preset, **overrides)
    elif isinstance(config_or_preset, LMConfig):
        if seq_len is not None:
            config = config_or_preset.with_updates(seq_len=_validate_positive_int("seq_len", seq_len))
        else:
            config = config_or_preset
        preset_name = config.name
    else:
        raise TypeError("config_or_preset must be a preset name str or LMConfig")

    config.validate()
    length = int(config.seq_len)
    dev = torch.device(device)

    train_cost = audit_model_cost(
        config,
        seq_len=length,
        batch_size=batch_size,
        optimizer_step_tokens=batch_size * length,
    )
    has_mtp_heads = bool(getattr(config, "use_mtp_heads", 0))
    eval_cost = (
        audit_model_cost(
            config.with_updates(use_mtp_heads=0),
            seq_len=length,
            batch_size=batch_size,
            optimizer_step_tokens=batch_size * length,
        )
        if has_mtp_heads
        else train_cost
    )

    was_tracing = False
    peak_bytes = 0
    memory_scope = "cuda_device" if dev.type == "cuda" else "python_heap_only"
    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        model = build_model(config).to(dev)
        tokens = torch.randint(0, config.vocab_size, (batch_size, length), device=dev, dtype=torch.long)
        targets = tokens.roll(-1, dims=1)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        else:
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()

        try:
            model.eval()
            with torch.no_grad():
                for _ in range(warmup_steps):
                    model(tokens, collect_telemetry=False)
                _sync_device(dev)
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                elif tracemalloc.is_tracing():
                    tracemalloc.reset_peak()
                t0 = time.perf_counter()
                for _ in range(measure_steps):
                    model(tokens, collect_telemetry=False)
                _sync_device(dev)
                prefill_elapsed_s = max(time.perf_counter() - t0, 1e-12)

            prefill_tok_s = float((batch_size * length * measure_steps) / prefill_elapsed_s)
            forward_flops_per_token = float(eval_cost["forward_flops_per_token"])
            achieved_gflops_s = float(prefill_tok_s * forward_flops_per_token / 1e9)

            forward_backward_elapsed_s: float | None = None
            forward_backward_tok_s: float | None = None
            achieved_train_gflops_s: float | None = None
            if include_backward:
                model.train()
                for _ in range(warmup_steps):
                    model.zero_grad(set_to_none=True)
                    out = model(tokens, targets=targets, collect_telemetry=False)
                    loss = out.get("loss")
                    if loss is None:
                        loss = F.cross_entropy(out["logits"].flatten(0, 1), targets.flatten())
                    loss.backward()
                fb_elapsed = 0.0
                for _ in range(measure_steps):
                    model.zero_grad(set_to_none=True)
                    _sync_device(dev)
                    t_step0 = time.perf_counter()
                    out = model(tokens, targets=targets, collect_telemetry=False)
                    loss = out.get("loss")
                    if loss is None:
                        loss = F.cross_entropy(out["logits"].flatten(0, 1), targets.flatten())
                    loss.backward()
                    _sync_device(dev)
                    fb_elapsed += time.perf_counter() - t_step0
                model.zero_grad(set_to_none=True)
                forward_backward_elapsed_s = float(max(fb_elapsed, 1e-12))
                forward_backward_tok_s = float((batch_size * length * measure_steps) / forward_backward_elapsed_s)
                fb_flops_per_token = float(train_cost["forward_flops_per_token"]) + float(train_cost["backward_flops_per_token"])
                achieved_train_gflops_s = float(forward_backward_tok_s * fb_flops_per_token / 1e9)

            decode_tok_s: float | None = None
            decode_supported = False
            decode_elapsed_s: float | None = None
            if include_kv_decode:
                decode_tok_s, decode_supported, decode_elapsed_s = _measure_kv_decode(
                    model,
                    vocab_size=config.vocab_size,
                    batch_size=batch_size,
                    decode_steps=decode_steps,
                    device=dev,
                )

            if dev.type == "cuda":
                peak_bytes = int(torch.cuda.max_memory_allocated(dev))
            else:
                _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if dev.type != "cuda" and not was_tracing and tracemalloc.is_tracing():
                tracemalloc.stop()

    peak_memory_mb = float(peak_bytes / (1024.0 * 1024.0))
    python_heap_peak_mb = None if dev.type == "cuda" else peak_memory_mb

    return {
        "schema": "lmhub-throughput-v1",
        "scope_note": "Local host micro-measurement on synthetic tokens; not cluster GPU/TPU wallclock.",
        "preset": preset_name,
        "config_fingerprint": config.fingerprint,
        "device": str(dev),
        "batch_size": int(batch_size),
        "seq_len": int(length),
        "tokens_per_step": int(batch_size * length),
        "warmup_steps": int(warmup_steps),
        "measure_steps": int(measure_steps),
        "include_backward": bool(include_backward),
        "include_kv_decode": bool(include_kv_decode),
        "params_total": int(train_cost["params_total"]),
        "params_active": int(train_cost["params_active"]),
        "audited_flops_per_token": float(train_cost["flops_per_token"]),
        "forward_flops_per_token": forward_flops_per_token,
        "train_forward_flops_per_token": float(train_cost["forward_flops_per_token"]),
        "backward_flops_per_token": float(train_cost["backward_flops_per_token"]),
        "audit_basis": "eval_no_mtp_heads" if has_mtp_heads else "matched",
        "prefill_elapsed_s": float(prefill_elapsed_s),
        "prefill_tok_s": prefill_tok_s,
        "achieved_gflops_s": achieved_gflops_s,
        "forward_backward_elapsed_s": forward_backward_elapsed_s,
        "forward_backward_tok_s": forward_backward_tok_s,
        "achieved_train_gflops_s": achieved_train_gflops_s,
        "decode_supported": bool(decode_supported),
        "decode_steps": int(decode_steps) if include_kv_decode else 0,
        "decode_elapsed_s": decode_elapsed_s,
        "decode_tok_s": decode_tok_s,
        "memory_scope": memory_scope,
        "peak_memory_bytes": int(peak_bytes),
        "peak_memory_mb": peak_memory_mb,
        "python_heap_peak_mb": python_heap_peak_mb,
    }
