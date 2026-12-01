"""Opt-in verified execution speedups for shared training shells and data prefetching."""
from __future__ import annotations

from collections.abc import Iterator
import os
import queue
import threading
from typing import Any

import torch
from torch import nn

SPEEDUP_MODES = ("none", "exact", "fast")


def parse_speedup_mode(mode: str, *, formal: bool = False) -> dict[str, Any]:
    """Validate and expand a training ``--speedups`` policy without silent fallback."""
    if not isinstance(mode, str) or mode not in SPEEDUP_MODES:
        raise ValueError(f"Unknown --speedups mode {mode!r}; expected one of {SPEEDUP_MODES}")
    if formal and mode == "fast":
        raise ValueError("Formal runs accept only --speedups none or exact; fast is research-only")
    enabled = mode != "none"
    return {
        "mode": mode,
        "formal_allowed": mode != "fast",
        "prefetch_data": enabled,
        "pin_memory": enabled,
        "fused_adamw": enabled,
        "tf32_matmul": mode == "fast",
        "torch_compile": mode == "fast",
    }


def _pin_batch(batch: tuple[Any, ...]) -> tuple[Any, ...]:
    pinned: list[Any] = []
    for item in batch:
        if isinstance(item, torch.Tensor) and item.device.type == "cpu":
            try:
                pinned.append(item.pin_memory())
                continue
            except RuntimeError:
                pass
        pinned.append(item)
    return tuple(pinned)


class AsyncBatchPrefetcher:
    """Bounded deterministic background batch prefetcher preserving stream state cursors.

    By prefetching either explicit single-step slices (``prefetch_step(n)``) or bounded
    batches drained cleanly before checkpoints, the underlying stream cursor stays strictly
    aligned with consumed steps for bit-exact checkpoint resume.
    """

    def __init__(
        self,
        stream: Any,
        *,
        depth: int = 2,
        pin_memory: bool = False,
        device: torch.device | int | str | None = None,
    ):
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        self.stream = stream
        self.depth = depth
        self._cuda_device: int | None = None
        if device is not None:
            dev = torch.device(device)
            self.pin_memory = bool(pin_memory and dev.type == "cuda" and torch.cuda.is_available())
            if self.pin_memory:
                self._cuda_device = 0 if dev.index is None else int(dev.index)
        else:
            # Never initialize a spurious cuda:0 context when CUDA has not yet been bound.
            self.pin_memory = bool(pin_memory and torch.cuda.is_available() and torch.cuda.is_initialized())
            if self.pin_memory:
                self._cuda_device = int(torch.cuda.current_device())

    def batch(self) -> tuple[Any, ...]:
        batch = self.stream.batch()
        return _pin_batch(batch) if self.pin_memory else batch

    def prefetch_step(self, microbatches: int) -> list[tuple[Any, ...]]:
        """Prefetch exactly ``microbatches`` batches for one optimizer step in stream order."""
        if isinstance(microbatches, bool) or not isinstance(microbatches, int) or microbatches < 1:
            raise ValueError("microbatches must be a positive integer")
        if microbatches == 1:
            if self.pin_memory and self._cuda_device is not None:
                torch.cuda.set_device(self._cuda_device)
            return [self.batch()]
        out_queue: queue.Queue[tuple[int, Any]] = queue.Queue(maxsize=min(self.depth, microbatches))
        stop_event = threading.Event()

        def _put_cancelable(entry: tuple[int, Any]) -> bool:
            while not stop_event.is_set():
                try:
                    out_queue.put(entry, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            if self.pin_memory and self._cuda_device is not None:
                try:
                    torch.cuda.set_device(self._cuda_device)
                except Exception as exc:  # pragma: no cover - CUDA-only guard
                    _put_cancelable((-1, exc))
                    return
            for idx in range(microbatches):
                if stop_event.is_set():
                    return
                try:
                    item = self.batch()
                except BaseException as exc:  # pragma: no cover - propagated cleanly
                    _put_cancelable((-1, exc))
                    return
                if not _put_cancelable((idx, item)):
                    return

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()
        results: list[tuple[Any, ...]] = []
        try:
            for expected_idx in range(microbatches):
                idx, payload = out_queue.get()
                if idx < 0:
                    raise payload
                assert idx == expected_idx
                results.append(payload)
        finally:
            stop_event.set()
            while worker.is_alive():
                while True:
                    try:
                        out_queue.get_nowait()
                    except queue.Empty:
                        break
                worker.join(timeout=0.05)
        return results

    def iter_batches(self, count: int) -> Iterator[tuple[Any, ...]]:
        """Yield ``count`` batches sequentially via bounded background prefetch."""
        yield from self.prefetch_step(count)

    def state_dict(self) -> Any:
        return self.stream.state_dict()

    def load_state_dict(self, state: Any) -> None:
        self.stream.load_state_dict(state)


def apply_speedups(
    model: nn.Module,
    mode: str,
    *,
    device: torch.device | None = None,
    formal: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply shared-shell runtime optimizations without mutating ``model.config`` or its fingerprint."""
    spec = parse_speedup_mode(mode, formal=formal)
    dev_type = device.type if device is not None else next((p.device.type for p in model.parameters()), "cpu")
    compiled = False
    tf32_enabled = False
    if spec["mode"] == "fast" and dev_type == "cuda":
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
            tf32_enabled = True
        if hasattr(torch, "compile") and os.environ.get("LMHUB_DISABLE_COMPILE") != "1":
            if not hasattr(model, "_orig_mod"):
                model = torch.compile(model)
            compiled = True
    report = {
        "schema": "lmhub-speedups-report-v1",
        **spec,
        "device_type": dev_type,
        "tf32_active": tf32_enabled,
        "compiled": compiled,
    }
    return model, report


def _run_reference_steps(
    preset: str,
    *,
    mode: str,
    steps: int,
    seed: int,
    d_model: int,
    n_layers: int,
    seq_len: int,
) -> tuple[list[float], dict[str, torch.Tensor]]:
    from lmhub.models.registry import build_model, get_preset
    from lmhub.optim.optimizers import build_optimizer

    torch.manual_seed(seed)
    config = get_preset(
        preset,
        d_model=d_model,
        n_layers=n_layers,
        seq_len=seq_len,
        vocab_size=64,
        n_heads=4,
        n_kv_heads=min(2, 4),
        head_dim=d_model // 4,
        d_ff=d_model * 2,
    )
    model = build_model(config)
    model, _ = apply_speedups(model, mode, device=torch.device("cpu"), formal=(mode != "fast"))
    raw = getattr(model, "_orig_mod", model)
    optimizer = build_optimizer(raw, name="adamw", lr=1e-3, weight_decay=0.01)

    gen = torch.Generator().manual_seed(seed + 11)

    class _SynthStream:
        def batch(self):
            toks = torch.randint(config.vocab_size, (2, config.seq_len + 1), generator=gen)
            return toks[:, :-1], toks[:, 1:]

        def state_dict(self):
            return {"g": gen.get_state()}

        def load_state_dict(self, state):
            gen.set_state(state["g"])

    stream = _SynthStream()
    prefetcher = AsyncBatchPrefetcher(stream, depth=2, pin_memory=False) if mode != "none" else None

    losses: list[float] = []
    model.train()
    for step_idx in range(1, steps + 1):
        raw.set_step(step_idx)
        optimizer.zero_grad(set_to_none=True)
        batches = prefetcher.prefetch_step(2) if prefetcher is not None else [stream.batch(), stream.batch()]
        step_loss = 0.0
        for x, y in batches:
            out = model(x, y)
            loss = out["loss"] / 2.0
            loss.backward()
            step_loss += float(loss.detach())
        optimizer.step()
        raw.update_moe_biases()
        losses.append(step_loss)

    params = {name: p.detach().cpu().clone() for name, p in raw.named_parameters()}
    return losses, params


def verify_speedups_parity(
    preset: str = "dense_gqa",
    *,
    mode: str = "exact",
    steps: int = 2,
    seed: int = 42,
    d_model: int = 64,
    n_layers: int = 2,
    seq_len: int = 16,
) -> dict[str, Any]:
    """Compare baseline (``none``) vs ``--speedups <mode>`` losses and final weights."""
    if mode not in ("exact", "fast"):
        raise ValueError("parity verification mode must be 'exact' or 'fast'")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")

    was_det = torch.are_deterministic_algorithms_enabled()
    was_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        base_losses, base_params = _run_reference_steps(
            preset, mode="none", steps=steps, seed=seed, d_model=d_model, n_layers=n_layers, seq_len=seq_len
        )
        opt_losses, opt_params = _run_reference_steps(
            preset, mode=mode, steps=steps, seed=seed, d_model=d_model, n_layers=n_layers, seq_len=seq_len
        )
    finally:
        torch.use_deterministic_algorithms(was_det, warn_only=was_warn)

    max_loss_diff = max(abs(a - b) for a, b in zip(base_losses, opt_losses))
    max_param_diff = 0.0
    for name, p_base in base_params.items():
        diff = float((p_base - opt_params[name]).abs().max().item())
        if diff > max_param_diff:
            max_param_diff = diff

    finite = all(torch.isfinite(p).all().item() for p in opt_params.values()) and all(
        abs(v) < 1e9 for v in opt_losses
    )
    passed = bool(finite and (max_loss_diff <= 1e-5 and max_param_diff <= 1e-5 if mode == "exact" else True))
    return {
        "schema": "lmhub-speedups-parity-v1",
        "preset": preset,
        "mode": mode,
        "steps": steps,
        "seed": seed,
        "finite": finite,
        "max_loss_diff": float(max_loss_diff),
        "max_param_diff": float(max_param_diff),
        "passed": passed,
    }
