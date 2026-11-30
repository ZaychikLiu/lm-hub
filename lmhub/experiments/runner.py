"""Small deterministic mechanism benchmarks, not checkpoint-quality comparisons.

Synthetic tokens represent bytes, so BPB is CE / log(2). Calibration uses the
actual optimizer-step token budget consistently for anchors and candidates;
FLOPs admission and parameter/cache alignment are reported separately. Unmatched
candidates remain descriptive runs and MUST NOT be treated as isoFLOP winners. Timings are measured CPU times;
systems sweeps are explicitly analytical estimates.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

from lmhub.models.registry import build_model, get_preset
from lmhub.optim.optimizers import build_optimizer
from lmhub.optim.parity import run_parity_suite, check_chunk_vs_recurrent_parity
from lmhub.optim.telemetry import InternalHealthMonitor
from lmhub.protocol.calibrate import calibrate_to_anchor
from lmhub.protocol.compute import LINEAR_MIXERS, audit_model_cost
from lmhub.protocol.fingerprint import ast_source_hash
from lmhub.protocol.spec import Protocol, cumulative_decay_exposure
from lmhub.scaling.isoflop import fit_chinchilla_power_law, verify_scaling_ladder

DEFAULT_PRESETS = ("dense_gqa", "dense_mha", "gdn", "kda", "deltanet", "dsa", "mla", "yoco",
                   "hybrid_kda_mla_3_1", "mhc", "block_attnres", "moe_aux_free", "loop_prc", "engram_gqa")


@contextmanager
def _cpu_run(seed=42):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            yield
    finally:
        torch.set_num_threads(threads)


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items() if not callable(v)}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Benchmark produced a nonfinite metric")
    return value


def make_multitask_dataset(vocab_size=256, seq_len=96, n_train=96, n_val=32, seed=42):
    """Return train/val tensors [examples, seq_len] and next-token task masks.

    Every sequence has four independent phonebook entries, two randomly ordered
    queries, and a four-token induction pattern. Held-out rows use independent
    draws; values cannot be inferred from a fixed key-to-value mapping.
    """
    if vocab_size < 32 or seq_len < 32 or min(n_train, n_val) < 1:
        raise ValueError("Require vocab_size >= 32, seq_len >= 32 and nonempty splits")
    gen = torch.Generator().manual_seed(seed)
    n = n_train + n_val
    raw = torch.empty(n, seq_len + 1, dtype=torch.long)
    q = vocab_size // 4
    raw[:, :2] = torch.randint(0, q, (n, 2), generator=gen)
    for t in range(2, seq_len + 1):
        noise = torch.multinomial(torch.tensor([.65, .25, .10]), n, replacement=True, generator=gen)
        raw[:, t] = (raw[:, t - 1] + raw[:, t - 2] // 4 + 1 + noise) % q
    mqar = torch.zeros(n, seq_len, dtype=torch.bool)
    induction = torch.zeros_like(mqar)
    for row in range(n):
        keys = torch.randperm(q, generator=gen)[:4] + q
        vals = torch.randint(2*q, 3*q, (4,), generator=gen)
        raw[row, 1:9:2], raw[row, 2:10:2] = keys, vals
        pattern = torch.randperm(q, generator=gen)[:4] + 3*q
        start = seq_len // 2 - 3
        raw[row, start:start+4] = pattern
        copy = seq_len - 10
        raw[row, copy:copy+4] = pattern
        induction[row, copy+1:copy+3] = True
        for pos, idx in zip((seq_len-5, seq_len-2), torch.randperm(4, generator=gen)[:2]):
            raw[row, pos:pos+2] = torch.stack((keys[idx], vals[idx]))
            mqar[row, pos] = True
    def split(lo, hi):
        return {"input_ids": raw[lo:hi, :-1].clone(), "targets": raw[lo:hi, 1:].clone(),
                "mqar_mask": mqar[lo:hi], "induction_mask": induction[lo:hi]}
    return {"train": split(0, n_train), "val": split(n_train, n),
            "metadata": {"seed": seed, "vocab_size": vocab_size, "seq_len": seq_len,
                         "n_train": n_train, "n_val": n_val, "phonebook_pairs": 4,
                         "queries_per_sequence": 2, "bpb_convention": "one synthetic token = one byte"}}


def _config(preset, seq_len=96, width=32, vocab_size=256):
    # At this micro width, three PRC repeats exceed the dense anchor even with
    # a one-unit FFN. Two repeats retain tied recurrence and permit cost matching.
    micro_options = {"loop_repeats": 2} if preset == "loop_prc" else {}
    return get_preset(preset, vocab_size=vocab_size, seq_len=seq_len, d_model=width, n_heads=4, n_kv_heads=2,
                      head_dim=width//4, d_ff=round(2.75*width), n_layers=4,
                      kv_lora_rank=max(8, width//4), q_lora_rank=max(8, width//2),
                      rope_head_dim=min(8, width//4), moe_expert_dim=max(8, width//2),
                      moe_latent_dim=max(8, width//2), engram_dim=max(8, width//2),
                      engram_table_size=128, dsa_indexer_dim=8, **micro_options)


@torch.no_grad()
def _evaluate(model, split):
    model.eval()
    out = model(split["input_ids"], split["targets"])
    nll = F.cross_entropy(out["logits"].float().flatten(0, 1), split["targets"].flatten(), reduction="none")
    pred = out["logits"].argmax(-1)
    metrics = {"val_loss": float(nll.mean()), "val_bpb": float(nll.mean())/math.log(2)}
    for key in ("mqar", "induction"):
        mask = split[key+"_mask"]
        metrics[key+"_acc"] = float((pred[mask] == split["targets"][mask]).float().mean())
    return metrics


def _train(config, data, optimizer_name, steps, batch_size, seed, *, state_tracking=False,
           preflight_tolerance=0.01, lr_schedule="constant", lr=1e-3, min_lr=None,
           collect_steps=None, probe_loss_weight=1.0):
    if not math.isfinite(probe_loss_weight) or probe_loss_weight < 1:
        raise ValueError("probe_loss_weight must be finite and >= 1")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    torch.manual_seed(seed)
    model = build_model(config)
    parity = None
    if LINEAR_MIXERS.intersection(config.resolved_layer_mixers()):
        parity = check_chunk_vs_recurrent_parity(model, data["train"]["input_ids"][:2])
        parity["passed"] = parity["finite"] and parity["max_abs_diff"] < 1e-4
        if not parity["passed"]:
            raise ValueError(f"Chunk/recurrent preflight failed for {config.name}")
    roles = model.parameter_groups_by_role()
    nonmatrix = [p for p in roles["matrix_muon"] if p.ndim != 2]
    roles["matrix_muon"] = [p for p in roles["matrix_muon"] if p.ndim == 2]
    roles["router"].extend(nonmatrix)
    # The reference role inventory also labels convolution kernels as matrices.
    # Keep those kernels on AdamW; Muon is defined here only for hidden 2D maps.
    model.parameter_groups_by_role = lambda: roles
    try:
        optimizer = build_optimizer(model, optimizer_name, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    finally:
        del model.parameter_groups_by_role
    for group in optimizer.param_groups:
        if group.get("role") in ("norm_1d", "gate_1d", "memory_no_wd"):
            group["weight_decay"] = 0.0
    monitor = InternalHealthMonitor()
    curve, health_curve = [], []
    elapsed = 0.0
    train = data["train"]
    count = len(train["input_ids"])
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError("Unknown benchmark learning-rate schedule")
    floor = lr / 10 if min_lr is None else min_lr
    if not 0 <= floor <= lr:
        raise ValueError("min_lr must be between zero and peak lr")
    warmup = min(5, max(1, steps // 10))
    learning_rates = []
    for step in range(1, steps+1):
        rate = lr
        if lr_schedule == "cosine":
            rate = lr * step / warmup if step <= warmup else floor + (lr-floor) * (1+math.cos(math.pi*(step-warmup)/max(1, steps-warmup))) / 2
        learning_rates.append(rate)
        for group in optimizer.param_groups:
            group["lr"] = rate
        idx = (torch.arange(batch_size) + (step-1)*batch_size) % count
        x, y = train["input_ids"][idx], train["targets"][idx]
        collect = (step in collect_steps if collect_steps is not None else step % 5 == 0) or step == steps
        model.train()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if collect:
            monitor.snapshot_weights(model)
        out = model(x, y, collect_telemetry=collect)
        if not torch.isfinite(out["loss"]):
            raise FloatingPointError(f"Nonfinite loss: {config.name}, {optimizer_name}, step {step}")
        loss = out["loss"]
        if probe_loss_weight != 1:
            nll = F.cross_entropy(out["logits"].float().flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)
            probe = train["mqar_mask"][idx] | train["induction_mask"][idx]
            weights = 1 + (probe_loss_weight - 1) * probe.to(nll.dtype)
            loss = loss - out["ce_loss"] + (nll * weights).sum() / weights.sum()
        loss.backward()
        optimizer.step()
        model.update_moe_biases()
        elapsed += time.perf_counter()-started
        if collect:
            out["nll"] = F.cross_entropy(out["logits"].detach().float().flatten(0, 1), y.flatten(), reduction="none")
            health = monitor.collect_step(model, out, step, compute_svd=step == steps)
            health_curve.append(health)
            metrics = _evaluate(model, data["val"])
            curve.append({"step": step, "lr": rate, "train_loss": float(out["ce_loss"].detach()), **metrics})
    if state_tracking:
        from lmhub.data.eval import evaluate_state_tracking_nc1
        probe = evaluate_state_tracking_nc1(model, config.vocab_size, min(16, config.seq_len),
                                            depth=8, seed=seed)
        metrics["state_track_acc"] = sum(probe[key]["accuracy"] for key in
                                         ("parity", "modular_sum", "permutation_group")) / 3
    protocol = Protocol(f"synthetic-training-run-probe-weight-{probe_loss_weight:g}", "1", config.seq_len, config.vocab_size,
                        batch_size*config.seq_len, steps*batch_size*config.seq_len,
                        optimizer=optimizer_name, seed=seed, lr=lr,
                        lr_schedule=lr_schedule, weight_decay=0.01, betas=(0.9, 0.95),
                        preflight_flops_tol=preflight_tolerance,
                        eval_metrics=("val_loss", "val_bpb", "mqar_acc", "induction_acc")
                        + (("state_track_acc",) if state_tracking else ()))
    return {"config": config.to_dict(), "config_fingerprint": config.fingerprint,
            "protocol": asdict(protocol), "protocol_fingerprint": protocol.fingerprint,
            "cumulative_decay_exposure": cumulative_decay_exposure(learning_rates, protocol.weight_decay),
            "decay_exposure_by_group": [cumulative_decay_exposure(learning_rates, g["weight_decay"])
                                         for g in optimizer.param_groups],
            "parity_preflight": parity, "batch_size": batch_size,
            "optimizer": optimizer_name, "seed": seed, "steps": steps,
            "probe_loss_weight": probe_loss_weight,
            "lr_schedule": {"name": lr_schedule, "peak_lr": lr, "min_lr": floor, "warmup_steps": warmup, "learning_rates": learning_rates},
            "learning_curve": curve, **metrics, "health": health,
            "health_curve": health_curve, "tokens_per_sec": steps*batch_size*config.seq_len/elapsed,
            "training_seconds": elapsed, "tokens_seen": steps*batch_size*config.seq_len,
            "throughput_scope": "training forward/backward/update; includes sampled telemetry, excludes validation and SVD"}


def _triple_alignment(audit, anchor, matched):
    """Report SMELT gaps separately from compute-only admission."""
    active_ratio = audit["params_active"] / max(1, anchor["params_active"])
    cache = audit["kv_or_state_bytes_per_token"] * audit["seq_len"] + audit["fixed_state_bytes"]
    anchor_cache = anchor["kv_or_state_bytes_per_token"] * anchor["seq_len"] + anchor["fixed_state_bytes"]
    cache_ratio = cache / max(1, anchor_cache)
    return {"flops_rel_err": abs(audit["flops_per_token"] / anchor["flops_per_token"] - 1),
            "active_param_ratio": active_ratio, "cache_bytes_ratio": cache_ratio,
            "triple_aligned": matched and abs(active_ratio - 1) <= .15 and cache_ratio <= 1.25}


def run_isoflop_shootout(presets=DEFAULT_PRESETS, steps=60, batch_size=8, seq_len=96, seed=42):
    with _cpu_run(seed):
        data = make_multitask_dataset(vocab_size=32, seq_len=seq_len, seed=seed)
        data["metadata"]["probe_loss_weight"] = 4.0
        data["metadata"]["probe_scope"] = "T0 mechanism diagnostic; fourfold probe-target training weight, unweighted held-out metrics"
        anchor = audit_model_cost(_config("dense_gqa", seq_len, vocab_size=32),
                                  optimizer_step_tokens=batch_size * seq_len)
        candidates = []
        # Complete cost-only calibration BEFORE seeing any validation result.
        for preset in presets:
            config, calibration = calibrate_to_anchor(_config(preset, seq_len, vocab_size=32), anchor["flops_per_token"],
                                                       step=1, min_mult=.125, max_mult=12.,
                                                       optimizer_step_tokens=batch_size * seq_len)
            candidates.append((preset, config, calibration))
        results = []
        def amortized(audit):
            return (audit["forward_flops_per_token"] + audit["backward_flops_per_token"]
                    + audit["optimizer_flops"]/(batch_size*seq_len))
        actual_anchor = amortized(anchor)
        for preset, config, calibration in candidates:
            audit = calibration["audit"]
            cumulative_error = abs(amortized(audit)/actual_anchor-1)
            row = _train(config, data, "muon_hybrid", steps, batch_size, seed, lr_schedule="cosine", lr=3e-3, min_lr=3e-4,
                         collect_steps=(1, 10, 20, 30, 40, 50, 60), probe_loss_weight=4.0)
            row.update(preset=preset, **{k: audit[k] for k in ("flops_per_token", "params_total", "params_active")},
                       params_effective=math.sqrt(audit["params_total"]*audit["params_active"]),
                       kv_or_state_bytes_per_token=audit["kv_or_state_bytes_per_token"]+audit["fixed_state_bytes"]/seq_len,
                       fixed_state_bytes=audit["fixed_state_bytes"], rel_flops_err=calibration["rel_error"],
                       cumulative_flops_err=cumulative_error,
                       actual_flops_per_token=amortized(audit),
                       admitted=calibration["matched"] and cumulative_error <= .02,
                       calibration=calibration,
                       triple_alignment=_triple_alignment(audit, anchor, calibration["matched"]))
            if not row["admitted"]:
                row["comparison_status"] = "descriptive_only: cost tolerances not met"
            results.append(row)
        return {"tier": "T0", "cost_scope": 'Audited model forward/backward and optimizer update; excludes extra probe-loss reweighting and reduction arithmetic, validation, and telemetry.', "results": results, "anchor": "dense_gqa", "anchor_flops_per_token": anchor["flops_per_token"],
                "batch_size": batch_size, "dataset": data["metadata"],
                "preflight_tolerance": .01, "cumulative_tolerance": .02}


def run_optimizer_shootout(preset="dense_gqa", optimizers=("adamw", "muon_hybrid", "normuon_hybrid", "contra_soft_muon", "cautious_adamw", "hyperball_hybrid", "sso_hybrid", "soap_hybrid", "adam_atan2"), steps=40, seed=42):
    with _cpu_run(seed):
        config = _config(preset)
        data = make_multitask_dataset(seed=seed)
        results = [_train(config, data, name, steps, 8, seed) for name in optimizers]
        for row in results:
            row.update({key: row["health"][key] for key in ("max_attn_logit", "update_to_weight_rms", "effective_rank")})
        return {"preset": preset, "results": results, "initialization": "identical seed and config for every optimizer"}


def run_parity_matrix(presets=("gdn", "kda", "deltanet", "gla", "mamba3", "rwkv7", "comba", "hybrid_kda_mla_3_1", "dense_gqa"), seq_len=64, seed=42):
    with _cpu_run(seed):
        tokens = torch.randint(0, 256, (2, seq_len), generator=torch.Generator().manual_seed(seed))
        results = []
        for preset in presets:
            torch.manual_seed(seed)
            config = _config(preset, seq_len)
            suite = run_parity_suite(build_model(config), tokens)
            chunk = suite["chunk_vs_recurrent"]
            if not chunk.get("skipped"):
                chunk["passed"] = chunk["finite"] and chunk["max_abs_diff"] < 1e-4
            results.append({"preset": preset, "config_fingerprint": config.fingerprint, **suite})
        return {"results": results, "seq_len": seq_len, "seed": seed,
                "precision_scope": "numerical simulation; no low-precision kernel speed claims"}


def run_scaling_ladder_demo(widths=(48, 64, 96, 128), steps=40, seed=42):
    if len(widths) < 3 or len(set(widths)) != len(widths) or any(w < 16 or w % 8 for w in widths):
        raise ValueError("Use at least three distinct widths divisible by eight")
    if steps < 2:
        raise ValueError("Need at least two updates to vary the token budget in scaling fits")
    with _cpu_run(seed):
        data = make_multitask_dataset(vocab_size=64, seq_len=32, n_val=8, seed=seed)
        results = []
        candidates = {}
        # Increase real token budgets so adjacent compute rungs exceed 2x.
        batches = {width: 2 * (2 ** index) for index, width in enumerate(sorted(widths))}
        anchors = {width: audit_model_cost(_config("dense_gqa", seq_len=32, width=width, vocab_size=64), optimizer_step_tokens=batches[width] * 32) for width in widths}
        for preset in ("dense_gqa", "hybrid_kda_mla_3_1"):
            for width in widths:
                original = _config(preset, seq_len=32, width=width, vocab_size=64)
                bounds = dict(min_mult=original.d_ff/width, max_mult=original.d_ff/width) if preset == "dense_gqa" else dict(min_mult=.125, max_mult=12.)
                candidates[preset, width] = calibrate_to_anchor(original, anchors[width]["flops_per_token"], step=1, optimizer_step_tokens=batches[width] * 32, **bounds)
        for preset in ("dense_gqa", "hybrid_kda_mla_3_1"):
            rungs, points = [], []
            for width in widths:
                config, calibration = candidates[preset, width]
                trained = _train(config, data, "muon_hybrid", steps, batches[width], seed, lr_schedule="cosine", lr=4e-3)
                audit = calibration["audit"]
                params = audit["params_active"]
                actual_flops = (audit["forward_flops_per_token"] + audit["backward_flops_per_token"]
                                + audit["optimizer_flops"]/(batches[width]*32))
                anchor = anchors[width]
                actual_anchor = (anchor["forward_flops_per_token"] + anchor["backward_flops_per_token"]
                                 + anchor["optimizer_flops"]/(batches[width]*32))
                cumulative_error = abs(actual_flops/actual_anchor-1)
                admitted = calibration["matched"] and cumulative_error <= .02
                for point in trained["learning_curve"]:
                    points.append({"N": params, "D": point["step"]*batches[width]*32, "loss": point["val_loss"]})
                rungs.append({"width": width, "N": params, "D": trained["tokens_seen"],
                              "loss": trained["val_loss"], "config_fingerprint": config.fingerprint,
                              "config": config.to_dict(), "protocol": trained["protocol"],
                              "protocol_fingerprint": trained["protocol_fingerprint"],
                              "calibration": calibration, "admitted": admitted,
                              "comparison_status": "admitted" if admitted else "descriptive_only: cost tolerances not met",
                              "flops_per_token": audit["flops_per_token"],
                              "actual_flops_per_token": actual_flops,
                              "cumulative_flops_err": cumulative_error,
                              "params_total": audit["params_total"], "params_active": params,
                              "params_effective": math.sqrt(audit["params_total"]*params),
                              "fixed_state_bytes": audit["fixed_state_bytes"],
                              "kv_or_state_bytes_per_token": audit["kv_or_state_bytes_per_token"]+audit["fixed_state_bytes"]/32,
                              **{k: trained[k] for k in ("mqar_acc", "induction_acc", "val_bpb", "health", "tokens_per_sec", "parity_preflight")},
                              "learning_curve": trained["learning_curve"]})
            # Tiny fast runs may have just one evaluation per width. A second
            # token budget is measured independently, never filled with fake loss.
            if len({p["D"] for p in points}) < 2:
                for width in widths:
                    config, calibration = candidates[preset, width]
                    earlier = _train(config, data, "muon_hybrid", max(1, steps//2), batches[width], seed, lr_schedule="cosine", lr=4e-3)
                    params = calibration["audit"]["params_active"]
                    points.append({"N": params, "D": earlier["tokens_seen"], "loss": earlier["val_loss"]})
            fit = _json_value(fit_chinchilla_power_law(points, fixed_E=0.0))
            results.append({"preset": preset, "rungs": rungs, "fit_points": points, "fit": fit,
                            "verification": verify_scaling_ladder(rungs)})
        return {"tier": "T0", "budget_scope": 'Joint width/token-budget diagnostic: batch size doubles between ascending widths to provide at least 2x compute spacing; N and D both increase.', "results": results, "seed": seed, "scope": "T0 synthetic width-scaling diagnostic (not a 50B Chinchilla extrapolation claim)"}


def run_systems_sweeps():
    from lmhub.systems.hardware import HARDWARE_CATALOG
    from lmhub.systems.kv_cache import ARCHITECTURES, sweep_kv_wall
    from lmhub.systems.roofline import analyze_roofline, linear_vs_full_crossover
    from lmhub.systems.serving import simulate_pd_disaggregation, simulate_speculative_decoding
    from lmhub.systems.parallelism import plan_3d_parallelism
    plans = []
    for name, total, active, layers, width, heads, kv, tp, pp, ep in (
            ("7B Dense", 7, 7, 32, 4096, 32, 32, 2, 1, 1),
            ("70B GQA", 70, 70, 80, 8192, 64, 8, 4, 4, 1),
            ("671B-A37B MoE", 671, 37, 64, 7168, 56, 8, 1, 4, 8)):
        args = dict(params_total_b=total, params_active_b=active, n_layers=layers, d_model=width,
                    n_heads=heads, n_kv_heads=kv, seq_len=8192, global_batch_tokens=1048576,
                    n_gpus=64, tp=tp, pp=pp, ep=ep, cp=2)
        plans.append({"name": name, "inputs": args, **plan_3d_parallelism(**args)})
    return _json_value({"kv_wall": sweep_kv_wall(hw_id="b200_sxm", model_scale="70b"),
        "kv_wall_7b_h100": sweep_kv_wall(hw_id="h100_sxm", model_scale="7b"),
        "prefill_crossover": {hw: linear_vs_full_crossover(hw) for hw in ("h100_sxm", "b200_sxm", "h20_96gb", "apple_m4_max")},
        "roofline": [{"hw_id": hw, "arch": arch, **analyze_roofline(hw, arch, 7, 7, 32, 32, 8, 128, 8192)}
                     for hw in HARDWARE_CATALOG for arch in ARCHITECTURES],
        "pd_disaggregation": [{"input_len": length, "prefix_hit_rate": hit,
            **simulate_pd_disaggregation(length, 256, hit, 4)} for length in (1024, 8192, 32768) for hit in (0., .5, .9)],
        "speculative_decoding": [{"alpha": alpha, "gamma": gamma, "batch_size": batch, "is_moe": moe,
            **simulate_speculative_decoding(alpha, gamma, batch, is_moe=moe)}
            for alpha in (.3, .5, .7, .9) for gamma in (1, 2, 4, 8) for batch in (1, 32, 128) for moe in (False, True)],
        "parallelism": plans, "scope": "analytical estimates, not measured hardware benchmarks"})


def run_full_benchmark(fast: bool = False) -> dict[str, Any]:
    from lmhub.scaling.mup import run_coordinate_check
    steps, length, batch = (2, 32, 2) if fast else (60, 96, 8)
    protocol = Protocol("deterministic-multitask-fast" if fast else "deterministic-multitask", "1",
                        length, 32, batch*length, steps*batch*length,
                        eval_metrics=("val_loss", "val_bpb", "mqar_acc", "induction_acc"))
    with _cpu_run():
        result = {"schema": "lmhub-benchmark-v1", "fast": fast,
            "protocol": asdict(protocol), "protocol_fingerprint": protocol.fingerprint,
            "protocol_scope": "Top-level budget describes isoFLOP suite; each training row carries its own protocol",
            "isoflop": run_isoflop_shootout(steps=steps, batch_size=batch, seq_len=length),
            "optimizers": run_optimizer_shootout(steps=2 if fast else 40),
            "parity": run_parity_matrix(seq_len=32 if fast else 64),
            "scaling": run_scaling_ladder_demo(widths=(32, 48, 64, 96) if fast else (48, 64, 96, 128), steps=2 if fast else 40),
            "systems": run_systems_sweeps(),
            "mup": run_coordinate_check(widths=(32, 64, 128) if fast else (64, 128, 256, 512), steps=2 if fast else 10)}
        package = Path(__file__).resolve().parents[1]
        result["source_fingerprints"] = {name: ast_source_hash(list((package/name).rglob("*.py")))
            for name in ("models", "protocol", "optim", "scaling", "systems", "experiments")}
        result["source_fingerprints"]["cli"] = ast_source_hash([package/"cli.py", package/"__main__.py"])
        return _json_value(result)
