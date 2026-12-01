"""Refresh sealed T0-v2 evidence from measured benchmark rows and live cost proofs.

This explicit rebuild replaces generated snapshots; ordinary run exports remain
append-only. Any existing sealed snapshot must pass record_fingerprint validation
before replacement. Supports all 110 T0-v2 presets, 258 Atlas presets,
29 optimizers, and 16 ablation suites, keeps T2-50B and T3 strictly open, and
emits Arena v2 cards for T0-verified flagship models alongside cost-only cards.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
from typing import Any

# Direct script execution must resolve the adjacent package without installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lmhub.audit_run import digest, stable_cost
from lmhub.experiments.ablations import ABLATION_SUITES
from lmhub.experiments.export_data import _sanitize
from lmhub.experiments.runner import DEFAULT_PRESETS, _config, _preset_cal_priority, _single_thread_pool_env, preset_track
from lmhub.export_run import sealed
from lmhub.models.config import LMConfig
from lmhub.models.plugins import discover_plugins
from lmhub.models.registry import PRESET_META, get_preset
from lmhub.optim.optimizers import SUPPORTED_OPTIMIZERS
from lmhub.protocol.compute import audit_model_cost
from lmhub.protocol.fingerprint import method_source_fingerprint
from lmhub.protocol.spec import PROTOCOLS, Protocol


def _audit_method_worker(args: tuple[str, dict[str, Any], int]) -> tuple[str, dict[str, Any]]:
    import torch

    name, cfg_dict, opt_tokens = args
    prev = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        cfg = LMConfig(**cfg_dict)
        return name, stable_cost(audit_model_cost(cfg, optimizer_step_tokens=opt_tokens))
    finally:
        torch.set_num_threads(prev)


def _verify_and_write(path: str | Path, item: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sealed_item = sealed(item)
    encoded = json.dumps(sealed_item, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if re.search(r"/(?:Users|home)/", encoded):
        raise ValueError(f"Local user path in {p.as_posix()} evidence")
    if p.exists() and p.read_text(encoding="utf-8") == encoded:
        return
    if p.exists():
        previous = json.loads(p.read_text(encoding="utf-8"))
        fingerprint = previous.pop("record_fingerprint")
        if fingerprint != digest(previous):
            raise ValueError(f"Refusing to refresh an invalid evidence seal: {p.as_posix()}")
    temporary = p.with_suffix(p.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(p)


def _protocol_from_row(row: dict[str, Any], cfg: Any) -> Protocol:
    lr_meta = row.get("lr_schedule") if isinstance(row.get("lr_schedule"), dict) else {}
    probe_w = float(row.get("probe_loss_weight", 1.0))
    eval_metrics = ["val_loss", "val_bpb", "mqar_acc", "induction_acc"]
    if "state_track_acc" in row:
        eval_metrics.append("state_track_acc")
    return Protocol(
        f"synthetic-training-run-probe-weight-{probe_w:g}",
        "1",
        cfg.seq_len,
        cfg.vocab_size,
        int(row.get("batch_size", 8)) * cfg.seq_len,
        int(row.get("tokens_seen", int(row.get("steps", 60)) * int(row.get("batch_size", 8)) * cfg.seq_len)),
        optimizer=str(row.get("optimizer", "muon_hybrid")),
        seed=int(row.get("seed", 42)),
        lr=float(lr_meta.get("peak_lr", 4e-3)),
        lr_schedule=str(lr_meta.get("name", "wsd")),
        weight_decay=0.01,
        betas=(0.9, 0.95),
        eval_metrics=tuple(eval_metrics),
    )


def _build_arena_card(
    name: str,
    method: dict[str, Any],
    row: dict[str, Any] | None,
    plugins: dict[str, Any],
) -> dict[str, Any]:
    code_path = f"lmhub/methods/{name}/" if name in plugins else "lmhub/models/lm.py"
    human_levels = {
        "L0": "No intervention",
        "L1": "Task specification",
        "L2": "Guided iteration",
        "L3": "Direct implementation or unrecorded historical involvement",
    }
    base_card: dict[str, Any] = {
        "id": name,
        "title": name.replace("_", " ").title(),
        "tier": "T0-v2" if row is not None else "T0",
        "methodId": name,
        "modelHash": method["config_fingerprint"],
        "protocolHash": method["protocol_fingerprint"],
        "humanInvolvement": "L3",
        "humanInvolvementLevels": human_levels,
        "researchers": [],
        "llms": [],
        "frameworks": ["LM Hub"],
        "gpuHours": None,
        "cpuHours": None,
        "internetUsed": False,
    }
    if row is not None:
        fairness = row.get("fairness") or {}
        mds6 = row.get("mds6") or {}
        base_card.update(
            schema="lmhub-arena-card-v2",
            status="t0-verified",
            verification="t0-measured",
            track=row.get("track", preset_track(name)),
            runIds=[f"t0_v2_{name}"],
            candidatesTrained=1,
            formalAttempts=len(row.get("crn_seeds", [row.get("seed", 42)])),
            selectionSignal="t0_v2_isoflop_crn",
            noveltySummary=(
                PRESET_META.get(name, {}).get("key_mechanism")
                or "Native executable mechanism audited and measured under T0-v2 CRN IsoFLOP protocol."
            ),
            designCaveat=(
                "T0-v2 micro-CPU synthetic measurement (not cluster pretraining parity). "
                "Human involvement is conservatively disclosed as L3."
            ),
            artifacts={
                "config": "results/methods/index.json",
                "audit": "results/methods/index.json",
                "result": "website/src/data/benchmark_data.json",
                "code": code_path,
            },
            verificationMetrics={
                "flops_per_token": method["cost_proof"]["flops_per_token"],
                "params_total": method["cost_proof"]["params_total"],
                "dev_bpb": float(row["val_bpb"]),
                "mqar_acc": float(row["mqar_acc"]),
                "induction_acc": float(row["induction_acc"]),
                "mds6_composite": mds6.get("composite_score"),
                "fairness_badge": fairness.get("badge"),
            },
        )
    else:
        base_card.update(
            schema="lmhub-arena-card-v1",
            status="cost-audited",
            verification="cost-only",
            runIds=[],
            candidatesTrained=0,
            formalAttempts=0,
            selectionSignal="none",
            noveltySummary="Native executable mechanism with independently traced forward/backward and optimizer cost.",
            designCaveat=(
                "Cost verification only. No training run or development score is claimed for this "
                "configuration. Human involvement is conservatively disclosed as L3; historical "
                "authorship and resource time are unrecorded."
            ),
            artifacts={
                "config": "results/methods/index.json",
                "audit": "results/methods/index.json",
                "result": None,
                "code": code_path,
            },
            verificationMetrics={
                "flops_per_token": method["cost_proof"]["flops_per_token"],
                "params_total": method["cost_proof"]["params_total"],
                "dev_bpb": None,
            },
        )
    return base_card


def build_t0_evidence(root: str | Path = ".", workers: int | None = None) -> None:
    root_path = Path(root)
    bench_path = root_path / "website/src/data/benchmark_data.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    rows = {r["preset"]: r for r in bench["isoflop"]["results"]}
    if set(rows) != set(DEFAULT_PRESETS) or not all(
        row["admitted"] and row["rel_flops_err"] <= 0.01 and row["cumulative_flops_err"] <= 0.02
        for row in rows.values()
    ):
        raise ValueError("Evidence refresh requires the complete 110-preset admitted IsoFLOP shootout")

    plugins = discover_plugins()
    catalog_names = list(dict.fromkeys((*DEFAULT_PRESETS, *plugins, *PRESET_META.keys(), "attnres_canon_abcd", "loop_urm")))
    methods: list[dict[str, Any]] = []

    iso_seq_len = int((bench["isoflop"].get("dataset") or {}).get("seq_len", 96))
    prepared: dict[str, tuple[LMConfig, Protocol, int]] = {}
    for name in catalog_names:
        row = rows.get(name)
        if row is not None:
            summary = dict(row["config_summary"])
            cfg = replace(_config(name, seq_len=iso_seq_len, vocab_size=32), **summary)
            if "calibration" in row and "adjusted_field" in row["calibration"]:
                cfg = replace(cfg, **{row["calibration"]["adjusted_field"]: row["calibration"]["calibrated_width"]})
            opt_tokens = int(row.get("batch_size", 8)) * cfg.seq_len
            protocol = _protocol_from_row(row, cfg)
        else:
            cfg = get_preset(name)
            opt_tokens = cfg.seq_len
            protocol = PROTOCOLS["local-micro-v1"]
        prepared[name] = (cfg, protocol, opt_tokens)

    eff_workers = workers if workers is not None else min(12, os.cpu_count() or 1)
    audit_tasks = [
        (name, prepared[name][0].to_dict(), prepared[name][2])
        for name in sorted(catalog_names, key=_preset_cal_priority)
    ]
    if eff_workers > 1 and len(audit_tasks) > 1:
        with _single_thread_pool_env(), ProcessPoolExecutor(
            max_workers=min(eff_workers, len(audit_tasks)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            proofs = dict(pool.map(_audit_method_worker, audit_tasks))
    else:
        proofs = dict(_audit_method_worker(t) for t in audit_tasks)

    for name in catalog_names:
        row = rows.get(name)
        cfg, protocol, _ = prepared[name]
        proof = proofs[name]

        entry: dict[str, Any] = {
            "id": name,
            "track": preset_track(name, cfg),
            "config": cfg.to_dict(),
            "config_fingerprint": cfg.fingerprint,
            "source_fingerprint": method_source_fingerprint(cfg),
            "cost_proof": proof,
            "protocol": asdict(protocol),
            "protocol_fingerprint": protocol.fingerprint,
            "status": "t0-verified" if row is not None else "cost-audited",
            "tier": str(bench["isoflop"].get("tier", "T0-v2")) if row is not None else "T0",
        }
        if row is not None:
            if row["config_fingerprint"] != cfg.fingerprint:
                raise ValueError(f"Config fingerprint mismatch for {name}")
            if row["protocol_fingerprint"] != protocol.fingerprint:
                raise ValueError(f"Protocol fingerprint mismatch for {name}")
            basis = "algorithmic_flops_per_token" if row["cost_basis"] == "algorithmic_top_k" else "flops_per_token"
            if abs(float(row["flops_per_token"]) - float(proof[basis])) > 1e-6 * max(1.0, float(proof[basis])):
                raise ValueError(f"FLOPs proof mismatch for {name}")
            metric_keys = (
                "val_loss",
                "val_bpb",
                "mqar_acc",
                "induction_acc",
                "steps",
                "tokens_seen",
                "flops_per_token",
                "training_seconds",
                "algorithmic_flops_per_token",
                "executed_reference_flops_per_token",
                "cost_basis",
                "comparison_basis",
                "params_dense_equiv",
                "params_effective",
                "effective_depth",
            )
            entry.update(
                method_id=name,
                benchmark_section="isoflop",
                benchmark_row_fingerprint=digest(row),
                metrics={k: row[k] for k in metric_keys if k in row},
            )
        methods.append(entry)

        if name in ("dense_gqa", "loop_prc", "loop_prc_moe"):
            rid = f"t0_{name}"
            audit = {
                "schema": "lmhub-benchmark-audit-v1",
                **entry,
                "id": rid,
                "passed": True,
                "scope": "Existing exported T0-v2 synthetic experiment; current source cost re-audit. Original runtime directory and checkpoint were not retained in this public record.",
                "checks": {"config": True, "protocol": True, "cost": True, "benchmark_metrics": True},
            }
            _verify_and_write(root_path / f"evidence/audits/{rid}.json", audit)
            run = {
                "schema": "lmhub-run-ledger-v1",
                **entry,
                "id": rid,
                "status": "complete",
                "mode": "research",
                "title": name.replace("_", " ").title(),
                "audit_fingerprint": digest(audit),
                "audit_artifact": f"evidence/audits/{rid}.json",
                "caveat": audit["scope"],
            }
            _verify_and_write(root_path / f"results/runs/{rid}.json", run)
            if name == "dense_gqa":
                _verify_and_write(
                    root_path / "evidence/costs/t0_isoflop_anchor.json",
                    {
                        "schema": "lmhub-cost-proof-v1",
                        **entry,
                        "anchor_flops_per_token": proof["flops_per_token"],
                        "cost_scope": bench["isoflop"]["cost_scope"],
                    },
                )

    _verify_and_write(
        root_path / "results/methods/index.json",
        {
            "schema": "lmhub-method-index-v1",
            "catalog_summary": {
                "t0_preset_count": len(DEFAULT_PRESETS),
                "atlas_preset_count": len(PRESET_META),
                "optimizer_count": len(SUPPORTED_OPTIMIZERS),
                "ablation_suite_count": len(ABLATION_SUITES),
                "plugin_count": len(plugins),
            },
            "methods": methods,
        },
    )

    arena_targets = (
        ("attnres_canon_abcd", "attnres_canon"),
        ("hydra", "hydra"),
        ("canon_depth_lab", "canon_depth_lab"),
        ("ngram_canon_attnres", "ngram_canon_attnres"),
        ("loop_circle", "loop_circle"),
        ("loop_urm", "loop_urm"),
    )
    for method_name, card_slug in arena_targets:
        method_entry = next(m for m in methods if m["id"] == method_name)
        card = _build_arena_card(method_name, method_entry, rows.get(method_name), plugins)
        _verify_and_write(root_path / f"results/arena/{card_slug}.json", card)

    throughput: dict[str, dict[str, Any]] = {}
    for hw, values in {"a100_80gb": (70, 110, 150), "h200_sxm": (180, 300, 420)}.items():
        throughput[hw] = {}
        for level, tflops in zip(("lower", "central", "higher"), values):
            hours = 1e20 / (tflops * 1e12 * 3600)
            throughput[hw][level] = {
                "effective_tflops_per_gpu": tflops,
                "gpu_hours": hours,
                "eight_gpu_days": hours / (8 * 24),
            }

    bindings = {
        "dense": "dense_gqa",
        "moe": "t3_moe_relu2",
        "kda-dsa": "t3_hybrid_kda_dsa_moe",
        "looped": "t3_looped_moe",
    }

    def arch_binding(family: str, depth: int) -> dict[str, Any]:
        preset = bindings[family]
        config = get_preset(preset)
        return {
            "preset": preset,
            "mixer": config.mixer,
            "ffn": config.ffn,
            "loop_mode": config.loop_mode,
            "loop_repeats": config.loop_repeats,
            "stored_layers": depth,
            "width": 64 * depth,
            "head_dim": 128,
            "n_heads": (64 * depth) // 128,
            "n_kv_heads": (64 * depth) // 128 if config.mixer == "mha" else config.n_kv_heads,
            "planned_effective_depth": 2 + (depth - 2) * config.loop_repeats if config.loop_mode == "prc" else depth,
            "hybrid_global_every": config.hybrid_global_every,
            "hybrid_global_mixer": config.hybrid_global_mixer,
            "moe_num_experts": config.moe_num_experts,
            "moe_top_k": config.moe_top_k,
            "cost_basis": "algorithmic_top_k" if config.ffn in ("moe", "latent_moe") else "executed_reference",
            "calibration_status": "pending_preflight",
            "note": "Architecture binding only; widths and expert capacity require cost-only preflight before execution.",
        }

    t3_payload = {
        "schema": "lmhub-t3-scaling-v1",
        "tier": "T3",
        "training_flops": 10**20,
        "protocol": "nextt-scale-2k-v1",
        "protocol_fingerprint": PROTOCOLS["nextt-scale-2k-v1"].fingerprint,
        "seq_len": 2048,
        "head_dim": 128,
        "budget_scope": "Per cell training compute; throughput assumptions are planning estimates, not measured performance. Excludes evaluation, retries, and idle time.",
        "throughput_assumptions": throughput,
        "cells": [
            {
                "id": f"{f}_L{d}",
                "family": f,
                "depth": d,
                "depth_label": f"L{d}",
                "width": 64 * d,
                "head_dim": 128,
                "seq_len": 2048,
                "training_flops": 10**20,
                "status": "open",
                "arch_binding": arch_binding(f, d),
                "planned_budgets": throughput,
            }
            for f in ("dense", "moe", "kda-dsa", "looped")
            for d in (16, 20, 28, 32)
        ],
    }
    _verify_and_write(root_path / "configs/scaling/t3.json", t3_payload)

    # Synchronize sealed planning/card bundles without rerunning measured benchmarks.
    site_dir = root_path / "website/src/data"
    site_dir.mkdir(parents=True, exist_ok=True)
    bundles = [
        ("t3_scaling.json", json.loads((root_path / "configs/scaling/t3.json").read_text(encoding="utf-8"))),
        ("arena_cards.json", [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root_path / "results/arena").glob("*.json"))]),
    ]
    t2_path = root_path / "configs/scaling/t2_50b.json"
    if t2_path.is_file():
        t2_data = json.loads(t2_path.read_text(encoding="utf-8"))
        if any(cell.get("status") != "open" for cell in t2_data.get("cells", [])):
            raise ValueError("T2-50B cells must remain strictly open")
        bundles.append(("t2_50b.json", t2_data))
    for filename, payload in bundles:
        encoded = json.dumps(_sanitize(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        if re.search(r"/(?:Users|home)/", encoded):
            raise ValueError(f"Local user path in {filename} export")
        (site_dir / filename).write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    build_t0_evidence()
