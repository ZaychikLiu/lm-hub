"""Width/depth parameterization and measured coordinate checks.

The readout is untied: a shared embedding/readout cannot simultaneously have
O(1) embedding initialization and O(1/width) readout initialization. Depth
scaling acts on residual outputs, preserving the existing recurrence policy.
Coordinate checks report measured slopes, never manufacture a passing verdict.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from ..models.registry import build_model, get_preset
from ..optim.parity import check_chunk_vs_recurrent_parity
from ..optim.optimizers import (build_optimizer, HybridOptimizer, Muon, HyperballOptimizer,
                                SUPPORTED_OPTIMIZERS, SSO, MuonR, Scion, Anvil, StreamingMuon,
                                ScheduledMuon, TransportMuon, Dion, Echelon, PolarAdamW)


def apply_mup_scaling(
    model: nn.Module, base_width: int = 128, base_lr: float = 1e-3,
    optimizer_name: str = "adamw", weight_decay: float = 0.01,
) -> tuple[nn.Module, Optimizer]:
    """Reinitialize a ModularLM and construct role-safe width-scaled groups.

    This MUST precede training. Tied readouts are explicitly untied. Router and
    gate initializers are retained, since zero gates carry architectural meaning.
    The returned hybrid optimizers expose the repository's optimizer facade.
    """
    if (not all(math.isfinite(v) for v in (base_width, base_lr, weight_decay))
            or base_width <= 0 or base_lr <= 0 or weight_decay < 0):
        raise ValueError("base_width/base_lr must be positive; decay nonnegative")
    supported = SUPPORTED_OPTIMIZERS
    if optimizer_name not in supported:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    width, depth = model.config.d_model, model.config.n_layers
    if model.lm_head.weight is model.token_embedding.weight:
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
    model.config = model.config.with_updates(tie_embeddings=False, mup_enabled=True,
                                             mup_base_width=base_width)
    roles = model.parameter_groups_by_role()
    with torch.no_grad():
        for p in roles["embedding"]:
            nn.init.normal_(p, std=0.25)
        for p in roles["matrix_muon"]:
            if p.ndim == 2:
                nn.init.normal_(p, std=p.shape[1] ** -0.5)
        for p in roles["lm_head"]:
            nn.init.normal_(p, std=math.sqrt(base_width) / width)
    if not hasattr(model.loop, "_mup_original_residual_scale"):
        model.loop._mup_original_residual_scale = model.loop.residual_scale
    model.loop.residual_scale = model.loop._mup_original_residual_scale / math.sqrt(depth)
    optimizer = build_optimizer(model, name=optimizer_name, lr=base_lr,
                                weight_decay=weight_decay, scale_mode="spectral_mup")
    role_by_id = {id(p): role for role, params in roles.items() for p in params}
    children = optimizer.optimizers if isinstance(optimizer, HybridOptimizer) else [optimizer]
    # Convolution kernels are not hidden 2D linear matrices; keep them on AdamW.
    if isinstance(optimizer, HybridOptimizer):
        nonmatrix = []
        for child in list(children):
            if isinstance(child, (Muon, Anvil, StreamingMuon, HyperballOptimizer)):
                for group in child.param_groups:
                    moved = [p for p in group["params"] if p.ndim != 2]
                    nonmatrix.extend(moved)
                    for p in moved:
                        child.state.pop(p, None)
                    group["params"] = [p for p in group["params"] if p.ndim == 2]
        if nonmatrix:
            children.append(torch.optim.AdamW(nonmatrix, lr=base_lr, weight_decay=weight_decay))
    # Separate shapes because spectral scaling depends on both matrix dimensions.
    for child in children:
        groups = []
        for original in child.param_groups:
            for p in original["params"]:
                role = role_by_id.get(id(p), original.get("role", "unclassified"))
                group = {**original, "params": [p], "role": role}
                lr, decay = base_lr, weight_decay
                if role in {"norm_1d", "gate_1d", "memory_no_wd"} or p.ndim < 2:
                    decay = 0.0
                elif role in {"matrix_muon", "lm_head"}:
                    lr *= base_width / width
                    decay *= math.sqrt(width / base_width)
                if isinstance(child, (Muon, Anvil, StreamingMuon)):
                    ratio = p.shape[0] / p.reshape(p.shape[0], -1).shape[1]
                    # Muon already multiplies by sqrt(max(1, ratio)).
                    lr = base_lr * math.sqrt(ratio / max(1.0, ratio))
                if isinstance(child, (Muon, Anvil, StreamingMuon, ScheduledMuon, TransportMuon, Dion, Echelon, PolarAdamW)):
                    # Polar steps carry their own matrix scaling. Their decay
                    # must not acquire the Adam-specific sqrt(width) factor.
                    decay = weight_decay
                if isinstance(child, (HyperballOptimizer, SSO, MuonR, Scion)):
                    decay = 0.0
                group.update(lr=lr, weight_decay=decay)
                groups.append(group)
        child.param_groups[:] = groups
    return model, optimizer


def _slope(widths: tuple[int, ...], values: list[float]) -> float | None:
    if any(v <= 0 for v in values):
        return None
    x, y = [math.log(w) for w in widths], [math.log(v) for v in values]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


def run_coordinate_check(
    preset: str = "dense_gqa", widths: tuple[int, ...] = (64, 128, 256, 512),
    steps: int = 10, seed: int = 42,
) -> dict[str, Any]:
    """Compare SP and μP on identical deterministic tokens and probe inputs.

    Activations are captured BEFORE final normalization; measuring normalized
    activations would trivially make every width look stable. Slopes are ordinary
    least-squares log(metric) versus log(width), with zero differences undefined.
    """
    from ..models.mixers.linear import LINEAR_MIXER_TYPES

    if steps < 1 or len(widths) < 2 or len(set(widths)) != len(widths):
        raise ValueError("Require positive steps and at least two distinct widths")
    if any(w < 16 or w % 8 for w in widths):
        raise ValueError("Widths must be multiples of 8 and at least 16")
    base = get_preset(preset)
    metrics = ("act_rms", "delta_h_rms", "logit_rms", "final_loss")
    results: dict[str, Any] = {}
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator().manual_seed(seed)
            tokens = torch.randint(base.vocab_size, (steps + 1, 2, 33), generator=generator)
            # A predictable transition makes feature learning observable at tiny budgets.
            for t in range(1, 33):
                tokens[:, :, t] = (tokens[:, :, t - 1] + 1) % base.vocab_size
            for scheme in ("SP", "muP"):
                rows = []
                for width in widths:
                    torch.manual_seed(seed)
                    config = base.with_updates(d_model=width, n_heads=4, n_kv_heads=base.n_kv_heads,
                        head_dim=width // 4, d_ff=max(16, round(2.75 * width / 16) * 16),
                        seq_len=32, tie_embeddings=False, dropout=0.0,
                        kv_lora_rank=max(8, width // 4), q_lora_rank=max(8, width // 2),
                        rope_head_dim=min(16, width // 4), mup_enabled=False)
                    model = build_model(config)
                    if scheme == "muP":
                        model, optimizer = apply_mup_scaling(model)
                    else:
                        with torch.no_grad():
                            nn.init.normal_(model.token_embedding.weight, std=0.25)
                            nn.init.normal_(model.lm_head.weight, std=width ** -0.5)
                            for p in model.parameter_groups_by_role()["matrix_muon"]:
                                if p.ndim == 2:
                                    nn.init.normal_(p, std=p.shape[1] ** -0.5)
                        optimizer = build_optimizer(model, name="adamw", lr=1e-3)
                        for group in optimizer.param_groups:
                            if group.get("role") in {"norm_1d", "gate_1d", "memory_no_wd"}:
                                group["weight_decay"] = 0.0
                    applicable = (bool(set(LINEAR_MIXER_TYPES).intersection(config.resolved_layer_mixers()))
                                  or config.family in {"linear", "hybrid"})
                    parity = {"skipped": True, "reason": "No linear/recurrent mixer configured"}
                    if applicable:
                        parity = check_chunk_vs_recurrent_parity(model, tokens[-1, :, :-1])
                        error = parity["max_abs_diff"]
                        if not parity["finite"] or not math.isfinite(error) or error >= 1e-4:
                            raise FloatingPointError(
                                f"FP32 parity failed before coordinate training: {scheme}, "
                                f"width={width}, max_abs_diff={error}")
                        parity["passed"] = True
                        parity["threshold"] = 1e-4
                    captured = []
                    handle = model.final_norm.register_forward_pre_hook(
                        lambda module, args: captured.append(args[0].detach().clone()))
                    probe = tokens[-1]
                    try:
                        model.eval()
                        with torch.no_grad():
                            model(probe[:, :-1])
                            initial = captured[-1]
                        captured.clear()
                        handle.remove()
                        model.train()
                        for step in range(steps):
                            batch = tokens[step]
                            optimizer.zero_grad(set_to_none=True)
                            output = model(batch[:, :-1], batch[:, 1:])
                            output["loss"].backward()
                            optimizer.step()
                            model.update_moe_biases()
                        handle = model.final_norm.register_forward_pre_hook(
                            lambda module, args: captured.append(args[0].detach().clone()))
                        model.eval()
                        with torch.no_grad():
                            output = model(probe[:, :-1], probe[:, 1:])
                            hidden = captured[-1]
                            row = {"width": width, "config_fingerprint": model.config.fingerprint,
                                "parity_preflight": parity,
                                "act_rms": float(hidden.float().square().mean().sqrt()),
                                "delta_h_rms": float((hidden - initial).float().square().mean().sqrt()),
                                "logit_rms": float(output["logits"].float().square().mean().sqrt()),
                                "final_loss": float(output["ce_loss"])}
                            if not all(math.isfinite(row[key]) for key in metrics):
                                raise FloatingPointError(f"Nonfinite coordinate check: {scheme}, width={width}")
                            rows.append(row)
                    finally:
                        handle.remove()
                results[scheme] = {"widths": rows, "slopes": {
                    metric: _slope(widths, [row[metric] for row in rows]) for metric in metrics}}
    finally:
        torch.set_num_threads(old_threads)
    comparisons = {}
    for metric in metrics:
        sp, mup = results["SP"]["slopes"][metric], results["muP"]["slopes"][metric]
        comparisons[metric] = {"mup_flatter": None if sp is None or mup is None else abs(mup) < abs(sp),
                               "mup_near_constant": None if mup is None else abs(mup) < 0.25}
    return {"preset": preset, "steps": steps, "seed": seed, "base_width": 128,
            "parameterizations": results, "comparison": comparisons,
            "measurement": "pre-final-norm hidden on a fixed held-out probe; untied readout",
            "scope": "Small synthetic diagnostic; slope checks are empirical, not guarantees."}
