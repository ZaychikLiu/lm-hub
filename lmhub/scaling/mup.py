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
                                SUPPORTED_OPTIMIZERS, SSO, MuonR, MuonH, Pion, Scion, Anvil,
                                StreamingMuon, ScheduledMuon, TransportMuon, Dion, Echelon,
                                PolarAdamW, PSGDKron, Shampoo, NewtonMuon, SOAP,
                                GaLoreOptimizer, ScheduleFreeAdamW)


_MATRIX_ONLY_OPTIMIZERS = (
    Muon, Anvil, StreamingMuon, HyperballOptimizer, PSGDKron, Shampoo, NewtonMuon,
    SOAP, Dion, SSO, GaLoreOptimizer, ScheduledMuon, TransportMuon, MuonR, MuonH, Pion,
    PolarAdamW, Scion, Echelon,
)
_PRE_SCALED_SPECTRAL_OPTIMIZERS = (Muon, Anvil, StreamingMuon, PSGDKron, Shampoo, NewtonMuon)
_UNIT_SPECTRAL_REFERENCE_OPTIMIZERS = (ScheduledMuon, TransportMuon, Dion, Echelon, PolarAdamW, SSO)
_DIRECT_SPECTRAL_REFERENCE_OPTIMIZERS = (Scion, MuonR, MuonH, Pion, HyperballOptimizer)


def _apply_parameterized_mup(
    model: nn.Module,
    *,
    base_width: int,
    base_depth: int,
    base_lr: float,
    optimizer_name: str,
    weight_decay: float,
    alpha_depth: float,
    base_eps: float | None,
) -> tuple[nn.Module, Optimizer]:
    if (not all(math.isfinite(v) for v in (base_width, base_depth, base_lr, weight_decay, alpha_depth))
            or isinstance(base_width, bool) or isinstance(base_depth, bool)
            or base_width <= 0 or base_depth < 1 or base_lr <= 0 or weight_decay < 0
            or not 0.5 <= alpha_depth <= 1.0):
        raise ValueError("Invalid muP/CompleteP hyperparameters")
    if base_eps is not None and (not math.isfinite(base_eps) or base_eps <= 0):
        raise ValueError("base_eps must be finite and positive")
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
    depth_ratio = depth / base_depth
    res_mult = (base_depth / depth) ** alpha_depth
    model.loop.residual_scale = model.loop._mup_original_residual_scale * res_mult
    optimizer = build_optimizer(model, name=optimizer_name, lr=base_lr,
                                weight_decay=weight_decay, scale_mode="spectral_mup")
    role_by_id = {id(p): role for role, params in roles.items() for p in params}
    children = optimizer.optimizers if isinstance(optimizer, HybridOptimizer) else [optimizer]
    # Convolution kernels are not hidden 2D linear matrices; keep them on AdamW.
    if isinstance(optimizer, HybridOptimizer):
        nonmatrix = []
        for child in list(children):
            if isinstance(child, _MATRIX_ONLY_OPTIMIZERS) and not isinstance(child, MuonH):
                for group in child.param_groups:
                    moved = [p for p in group["params"] if p.ndim != 2]
                    nonmatrix.extend(moved)
                    for p in moved:
                        child.state.pop(p, None)
                    group["params"] = [p for p in group["params"] if p.ndim == 2]
        if nonmatrix:
            children.append(torch.optim.AdamW(nonmatrix, lr=base_lr, weight_decay=weight_decay))
    depth_lr_mult = depth_ratio ** (alpha_depth - 1.0) if base_eps is not None else 1.0
    # Separate shapes because spectral scaling depends on both matrix dimensions.
    for child in children:
        groups = []
        for original in child.param_groups:
            for p in original["params"]:
                role = role_by_id.get(id(p), original.get("role", "unclassified"))
                group = {**original, "params": [p], "role": role}
                lr, decay = base_lr, weight_decay
                if (role in {"norm_1d", "gate_1d", "memory_no_wd"} or p.ndim < 2) and not getattr(p, "_lmhub_allow_wd", False):
                    decay = 0.0
                    if base_eps is not None and role in {"norm_1d", "gate_1d", "router"}:
                        lr *= depth_lr_mult
                elif role in {"norm_1d", "norm_1d_wd"} and getattr(p, "_lmhub_allow_wd", False):
                    if base_eps is not None:
                        lr *= depth_lr_mult
                elif role in {"matrix_muon", "lm_head", "router"}:
                    # 2D router/gate projections have width fan-in and scale LR as 1/width under Adam.
                    lr *= base_width / width
                    if role in {"matrix_muon", "router"}:
                        lr *= depth_lr_mult
                    decay *= math.sqrt(width / base_width)
                if isinstance(child, _PRE_SCALED_SPECTRAL_OPTIMIZERS):
                    ratio = p.shape[0] / p.reshape(p.shape[0], -1).shape[1]
                    # These optimizers already multiply by sqrt(max(1, ratio)) under spectral_mup.
                    lr = base_lr * depth_lr_mult * math.sqrt(ratio / max(1.0, ratio))
                    decay = weight_decay
                elif isinstance(child, _UNIT_SPECTRAL_REFERENCE_OPTIMIZERS):
                    ratio = p.shape[0] / p.reshape(p.shape[0], -1).shape[1]
                    # Unit spectral-norm references need the full sqrt(out/in) width-transfer factor.
                    lr = base_lr * depth_lr_mult * math.sqrt(ratio)
                    decay = 0.0 if isinstance(child, SSO) else weight_decay
                elif isinstance(child, _DIRECT_SPECTRAL_REFERENCE_OPTIMIZERS):
                    if not isinstance(child, MuonH) or original.get("group_type") == "muonh":
                        # Scion applies sqrt(out/in) internally; MuonR/Pion/Hyperball/MuonH matrix groups keep O(1) LR.
                        lr = base_lr * depth_lr_mult
                        decay = 0.0
                    elif original.get("group_type") == "adamh":
                        decay = 0.0
                if (
                    base_eps is not None
                    and "eps" in group
                    and not isinstance(child, Pion)
                    and not (isinstance(child, MuonH) and original.get("group_type") == "muonh")
                ):
                    if role == "matrix_muon":
                        group["eps"] = max(1e-12, base_eps * res_mult * (base_width / width))
                    elif role in {"norm_1d", "norm_1d_wd", "gate_1d", "router"}:
                        group["eps"] = max(1e-12, base_eps * res_mult)
                    else:
                        group["eps"] = base_eps
                group.update(lr=lr, weight_decay=decay)
                groups.append(group)
        child.param_groups[:] = groups
    return model, optimizer


def apply_mup_scaling(
    model: nn.Module, base_width: int = 128, base_lr: float = 1e-3,
    optimizer_name: str = "adamw", weight_decay: float = 0.01,
) -> tuple[nn.Module, Optimizer]:
    """Reinitialize a ModularLM and construct role-safe width-scaled groups.

    This MUST precede training. Tied readouts are explicitly untied. Router and
    gate initializers are retained, since zero gates carry architectural meaning.
    The returned hybrid optimizers expose the repository's optimizer facade.
    """
    return _apply_parameterized_mup(
        model, base_width=base_width, base_depth=1, base_lr=base_lr,
        optimizer_name=optimizer_name, weight_decay=weight_decay,
        alpha_depth=0.5, base_eps=None,
    )


def apply_completep_scaling(
    model: nn.Module,
    base_width: int = 128,
    base_depth: int = 1,
    base_lr: float = 1e-3,
    optimizer_name: str = "adamw",
    weight_decay: float = 0.01,
    *,
    alpha_depth: float = 1.0,
    base_eps: float = 1e-8,
) -> tuple[nn.Module, Optimizer]:
    """Reinitialize a ModularLM under CompleteP width+depth scaling (arXiv:2505.01618).

    Scales residual branches by ``(base_depth / depth) ** alpha_depth`` (default 1/L),
    block-internal learning rates by ``(depth / base_depth) ** (alpha_depth - 1)``,
    and AdamW ``eps`` inside residual blocks to prevent underflow-dominated steps.
    """
    return _apply_parameterized_mup(
        model, base_width=base_width, base_depth=base_depth, base_lr=base_lr,
        optimizer_name=optimizer_name, weight_decay=weight_decay,
        alpha_depth=alpha_depth, base_eps=base_eps,
    )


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


def verify_hp_transfer_grid(
    preset: str = "dense_gqa",
    widths: tuple[int, ...] = (64, 128, 256),
    depths: tuple[int, ...] = (2,),
    lrs: tuple[float, ...] = (3e-4, 1e-3, 3e-3, 1e-2),
    *,
    parameterization: str = "mup",
    optimizer_name: str = "adamw",
    steps: int = 8,
    seed: int = 42,
    base_width: int | None = None,
    base_depth: int | None = None,
    alpha_depth: float = 1.0,
) -> dict[str, Any]:
    """Sweep base learning rates across width x depth scales to verify HP transfer."""
    scheme = parameterization.lower()
    if scheme not in {"sp", "mup", "completep"}:
        raise ValueError("parameterization must be 'sp', 'mup', or 'completep'")
    if optimizer_name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    if isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not widths or any(isinstance(w, bool) or w < 16 or w % 8 for w in widths):
        raise ValueError("widths must be nonempty multiples of 8 >= 16")
    if not depths or any(isinstance(d, bool) or d < 1 for d in depths):
        raise ValueError("depths must be nonempty positive integers")
    if len(widths) * len(depths) < 2:
        raise ValueError("At least two (depth, width) cells are required to test transfer")
    if len(lrs) < 2 or any(isinstance(x, bool) or not math.isfinite(x) or x <= 0 for x in lrs):
        raise ValueError("lrs must contain at least two positive finite learning rates")

    b_width = widths[0] if base_width is None else base_width
    b_depth = depths[0] if base_depth is None else base_depth
    if isinstance(b_width, bool) or b_width <= 0 or isinstance(b_depth, bool) or b_depth < 1:
        raise ValueError("base_width and base_depth must be positive integers")
    base = get_preset(preset)
    n_kv_heads = (
        base.n_kv_heads
        if base.n_kv_heads <= 4 and 4 % base.n_kv_heads == 0
        else (4 if base.mixer == "mha" else 2)
    )
    grid_rows: list[dict[str, Any]] = []
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator().manual_seed(seed)
            tokens = torch.randint(base.vocab_size, (steps + 1, 2, 33), generator=generator)
            for t in range(1, 33):
                tokens[:, :, t] = (tokens[:, :, t - 1] + 1) % base.vocab_size
            probe = tokens[-1]
            for depth in depths:
                for width in widths:
                    config = base.with_updates(
                        d_model=width, n_layers=depth, n_heads=4,
                        n_kv_heads=n_kv_heads, head_dim=width // 4,
                        d_ff=max(16, round(2.75 * width / 16) * 16),
                        seq_len=32, tie_embeddings=False, dropout=0.0,
                        kv_lora_rank=max(8, width // 4), q_lora_rank=max(8, width // 2),
                        rope_head_dim=min(16, width // 4), mup_enabled=False,
                    )
                    lr_results: list[dict[str, Any]] = []
                    for lr in lrs:
                        torch.manual_seed(seed)
                        model = build_model(config)
                        if scheme == "completep":
                            model, optimizer = apply_completep_scaling(
                                model, base_width=b_width, base_depth=b_depth,
                                base_lr=lr, optimizer_name=optimizer_name, alpha_depth=alpha_depth,
                            )
                        elif scheme == "mup":
                            model, optimizer = apply_mup_scaling(
                                model, base_width=b_width, base_lr=lr, optimizer_name=optimizer_name,
                            )
                        else:
                            with torch.no_grad():
                                nn.init.normal_(model.token_embedding.weight, std=0.25)
                                nn.init.normal_(model.lm_head.weight, std=width ** -0.5)
                                for p in model.parameter_groups_by_role()["matrix_muon"]:
                                    if p.ndim == 2:
                                        nn.init.normal_(p, std=p.shape[1] ** -0.5)
                            optimizer = build_optimizer(model, name=optimizer_name, lr=lr)
                        model.train()
                        for step_idx in range(steps):
                            batch = tokens[step_idx]
                            optimizer.zero_grad(set_to_none=True)
                            out = model(batch[:, :-1], batch[:, 1:])
                            out["loss"].backward()
                            optimizer.step()
                            model.update_moe_biases()
                        for child in (optimizer.optimizers if isinstance(optimizer, HybridOptimizer) else [optimizer]):
                            if isinstance(child, ScheduleFreeAdamW):
                                child.eval()
                        model.eval()
                        with torch.no_grad():
                            eval_out = model(probe[:, :-1], probe[:, 1:])
                            final_loss = float(eval_out["ce_loss"])
                        finite = math.isfinite(final_loss)
                        lr_results.append({"lr": float(lr), "final_loss": final_loss, "finite": finite})
                    finite_rows = [r for r in lr_results if r["finite"]]
                    best = min(finite_rows, key=lambda r: r["final_loss"]) if finite_rows else None
                    grid_rows.append({
                        "depth": depth,
                        "width": width,
                        "results": lr_results,
                        "best_lr": None if best is None else best["lr"],
                        "best_loss": None if best is None else best["final_loss"],
                    })
    finally:
        torch.set_num_threads(old_threads)

    best_lrs = [row["best_lr"] for row in grid_rows]
    all_finite = all(lr is not None for lr in best_lrs)
    exact_lr_transfer = all_finite and len(set(best_lrs)) == 1
    if all_finite:
        ref_lr = best_lrs[0]
        max_log2_lr_shift = max(abs(math.log2(lr / ref_lr)) for lr in best_lrs)
    else:
        max_log2_lr_shift = float("inf")
    ordered_lrs = sorted(set(float(x) for x in lrs))
    max_step = max((math.log2(b / a) for a, b in zip(ordered_lrs, ordered_lrs[1:])), default=0.0)
    within_one_grid_step = all_finite and max_log2_lr_shift <= max_step + 1e-9
    return {
        "preset": preset,
        "parameterization": scheme,
        "optimizer": optimizer_name,
        "widths": tuple(widths),
        "depths": tuple(depths),
        "lrs": tuple(float(x) for x in lrs),
        "base_width": b_width,
        "base_depth": b_depth,
        "steps": steps,
        "grid": grid_rows,
        "best_lrs": best_lrs,
        "exact_lr_transfer": exact_lr_transfer,
        "within_one_grid_step": within_one_grid_step,
        "max_log2_lr_shift": max_log2_lr_shift,
        "transfer_passed": within_one_grid_step,
        "measurement": "held-out probe cross-entropy after fixed steps per (depth, width, lr)",
        "scope": "Small synthetic diagnostic; empirical LR optimum stability check.",
    }
