"""Command-line entry points for reproducible local experiments and cost models."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    from lmhub.models.registry import PRESET_META, list_presets
    from lmhub.systems.hardware import HARDWARE_CATALOG
    from lmhub.systems.kv_cache import ARCHITECTURES

    parser = argparse.ArgumentParser(prog="lmhub", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List architecture presets")
    listing.add_argument("--family", choices=sorted({m["family"] for m in PRESET_META.values()}))
    for command in ("audit", "calibrate", "parity", "mup-check"):
        sub = commands.add_parser(command)
        sub.add_argument("--preset", choices=list_presets(), default="dense_gqa",
                         required=command in ("audit", "calibrate", "parity"))
        if command == "audit":
            sub.add_argument("--seq-len", type=_positive)
        elif command == "calibrate":
            sub.add_argument("--anchor", choices=list_presets(), default="dense_gqa")
            sub.add_argument("--tol", type=float, default=0.01)
    roof = commands.add_parser("roofline", help="Analytical inference roofline (not a measured benchmark)")
    roof.add_argument("--hw", choices=sorted(HARDWARE_CATALOG), default="h100_sxm")
    roof.add_argument("--arch", choices=ARCHITECTURES, default="gqa")
    roof.add_argument("--seq-len", type=_positive, default=8192)
    roof.add_argument("--params-total", type=float, default=7)
    roof.add_argument("--params-active", type=float, default=7)
    roof.add_argument("--n-layers", type=_positive, default=32)
    roof.add_argument("--n-heads", type=_positive, default=32)
    roof.add_argument("--n-kv-heads", type=_positive, default=8)
    roof.add_argument("--head-dim", type=_positive, default=128)
    roof.add_argument("--batch-size", type=_positive, default=1)
    roof.add_argument("--precision", choices=("bf16", "fp16", "fp8", "fp4"), default="bf16")
    parallel = commands.add_parser("parallelism", help="Analytical TP/PP/EP/CP/FSDP planner")
    parallel.add_argument("--params-total", type=float, default=671, help="billions of parameters")
    parallel.add_argument("--params-active", type=float, default=37, help="billions of parameters")
    for name, default in (("n-gpus", 64), ("gpus-per-node", 8), ("n-layers", 64),
                          ("d-model", 7168), ("n-heads", 56), ("n-kv-heads", 8),
                          ("seq-len", 8192), ("global-batch-tokens", 1048576),
                          ("tp", 1), ("pp", 1), ("ep", 8), ("cp", 1)):
        parallel.add_argument("--" + name, type=_positive, default=default)
    parallel.add_argument("--hw", choices=sorted(HARDWARE_CATALOG), default="h100_sxm")
    parallel.add_argument("--cp-mode", choices=("ring", "ulysses"), default="ring")
    parallel.add_argument("--optimizer", choices=("muon_hybrid", "adamw", "adam", "sgd"), default="muon_hybrid")
    parallel.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parallel.add_argument("--dualpipe", action="store_true")
    bench = commands.add_parser("bench", help="Run all six deterministic micro benchmark suites")
    bench.add_argument("--fast", action="store_true")
    bench.add_argument("--out", type=Path, default=Path("results/bench.json"))
    export = commands.add_parser("export-site", help="Write benchmark and research atlas JSON")
    export.add_argument("--fast", action="store_true")
    export.add_argument("--out-dir", type=Path, default=Path("website/src/data"))
    for name, selector, help_text in (
        ("ablate", "suite", "Run CPU ablation suites"),
        ("conjectures", "lab", "Run CPU conjecture verification labs"),
    ):
        sub = commands.add_parser(name, help=help_text)
        selection = sub.add_mutually_exclusive_group(required=True)
        selection.add_argument("--" + selector)
        selection.add_argument("--all", action="store_true")
        sub.add_argument("--fast", action="store_true")
    plugins = commands.add_parser("plugins", help="List method plugin metadata")
    plugins.add_argument("--audit", action="store_true", help="Validate every plugin contract")
    dlm = commands.add_parser("dlm-demo", help="Run the toy multi-epoch AR/DLM study")
    dlm.add_argument("--fast", action="store_true")
    rl = commands.add_parser("rl-demo", help="Run the toy parity RLVR study")
    rl.add_argument("--algorithm", default="grpo", choices=("grpo", "dapo", "reinforce_pp", "rloo",
                    "maxrl", "gspo", "cispo", "sapo", "reinforce_zero", "vimco"))
    rl.add_argument("--mismatch-noise", type=float, default=0.0)
    commands.add_parser("gym-demo", help="Submit a bounded micro run and verify signed evidence")
    audit_run = commands.add_parser("audit-run", help="Verify a completed training run without modifying it")
    audit_run.add_argument("run_dir", nargs="?", type=Path)
    audit_run.add_argument("--run-dir", dest="run_dir_option", type=Path)
    audit_run.add_argument("--output", type=Path)
    export_run = commands.add_parser("export-run", help="Create or verify immutable public result ledgers")
    selection = export_run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--check", action="store_true")
    selection.add_argument("--run-dir", type=Path)
    export_run.add_argument("--root", type=Path, default=Path("."))
    export_run.add_argument("--run-id")
    export_run.add_argument("--title")
    export_run.add_argument("--method-id")
    export_run.add_argument("--audit-path", type=Path)
    export_run.add_argument("--out-dir", type=Path, default=Path("results/runs"))
    export_run.add_argument("--tier")
    public = commands.add_parser("check-public", help="Check repository files for private data")
    public.add_argument("--root", type=Path, default=Path("."))
    from lmhub.train import add_train_arguments
    add_train_arguments(commands.add_parser("train", help="Run resumable training"))
    evaluation = commands.add_parser("eval", help="Evaluate a verified checkpoint")
    evaluation.add_argument("--checkpoint", required=True, type=Path)
    evaluation.add_argument("--dataset", choices=("synthetic", "shards"), default="synthetic")
    evaluation.add_argument("--data-dir", type=Path)
    evaluation.add_argument("--batch-size", type=_positive, default=8)
    evaluation.add_argument("--seed", type=int, default=42)
    evaluation.add_argument("--probes", action="store_true")
    evaluation.add_argument("--output", type=Path)
    generation = commands.add_parser("generate", help="Generate token IDs with reference decoding")
    source = generation.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--preset", default="dense_gqa")
    generation.add_argument("--prompt", default="")
    generation.add_argument("--tokens", help="Comma-separated token IDs")
    generation.add_argument("--max-new-tokens", type=_positive, default=16)
    generation.add_argument("--temperature", type=float, default=0.)
    generation.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from lmhub.models.registry import PRESET_META, get_preset, list_presets

    if args.command == "list":
        for name in list_presets(args.family):
            meta = PRESET_META[name]
            print(f"{name:26s} {meta['family']:12s} {meta['title']}")
        return 0
    try:
        if args.command == "train":
            from lmhub.train import train
            result = train(args)
            print(json.dumps(result, allow_nan=False))
            return result.get("exit_code", 0)
        elif args.command == "audit-run":
            from lmhub.audit_run import audit_run
            directory = args.run_dir_option or args.run_dir
            if directory is None or (args.run_dir_option and args.run_dir):
                raise ValueError("Specify one run directory")
            result = audit_run(directory)
            if args.output:
                from lmhub.runtime.tracking import atomic_json
                atomic_json(args.output, result)
        elif args.command == "export-run":
            from lmhub.export_run import check, record
            if args.check:
                result = check(args.root)
            else:
                if not all((args.run_id, args.title, args.method_id, args.audit_path)):
                    raise ValueError("Recording requires --run-id, --title, --method-id and --audit-path")
                result = record(args.run_dir, run_id=args.run_id, title=args.title,
                                method_id=args.method_id, audit_path=args.audit_path,
                                out_dir=args.out_dir, tier=args.tier)
        elif args.command == "check-public":
            from lmhub.checks.public import check_public_repo
            result = check_public_repo(args.root)
        elif args.command == "eval":
            from lmhub.evaluate import evaluate
            result = evaluate(args)
        elif args.command == "generate":
            from lmhub.evaluate import generate
            result = generate(args)
        elif args.command == "audit":
            from lmhub.protocol.compute import audit_model_cost
            result = audit_model_cost(get_preset(args.preset), seq_len=args.seq_len)
        elif args.command == "calibrate":
            from lmhub.protocol.compute import audit_model_cost
            from lmhub.protocol.calibrate import calibrate_to_anchor
            anchor = get_preset(args.anchor)
            candidate = get_preset(args.preset, seq_len=anchor.seq_len, vocab_size=anchor.vocab_size)
            config, report = calibrate_to_anchor(candidate, audit_model_cost(anchor)["flops_per_token"], tolerance=args.tol)
            result = {"config": config.to_dict(), "config_fingerprint": config.fingerprint, "calibration": report}
        elif args.command == "parity":
            from lmhub.experiments.runner import run_parity_matrix
            result = run_parity_matrix(presets=(args.preset,))
        elif args.command == "mup-check":
            from lmhub.scaling.mup import run_coordinate_check
            result = run_coordinate_check(preset=args.preset)
        elif args.command == "roofline":
            from lmhub.systems.roofline import analyze_roofline
            result = analyze_roofline(args.hw, args.arch, args.params_active, args.params_total,
                args.n_layers, args.n_heads, args.n_kv_heads, args.head_dim,
                args.seq_len, batch_size=args.batch_size, precision=args.precision)
        elif args.command == "parallelism":
            from lmhub.systems.parallelism import plan_3d_parallelism
            kwargs = vars(args).copy()
            del kwargs["command"]
            kwargs["params_total_b"] = kwargs.pop("params_total")
            kwargs["params_active_b"] = kwargs.pop("params_active")
            kwargs["hw_id"] = kwargs.pop("hw")
            result = plan_3d_parallelism(**kwargs)
        elif args.command == "bench":
            from lmhub.experiments.runner import run_full_benchmark
            result = run_full_benchmark(fast=args.fast)
            serialized = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(serialized, encoding="utf-8")
            print(str(args.out))
            return 0
        elif args.command == "ablate":
            from lmhub.experiments.ablations import run_all_ablation_suites, run_ablation_suite
            result = run_all_ablation_suites(fast=args.fast) if args.all else run_ablation_suite(args.suite, fast=args.fast)
        elif args.command == "conjectures":
            from lmhub.experiments.conjectures import run_all_conjectures, run_conjecture
            result = run_all_conjectures(fast=args.fast) if args.all else run_conjecture(args.lab, fast=args.fast)
        elif args.command == "plugins":
            from lmhub.models.plugins import discover_plugins, validate_plugin_contract
            from lmhub.experiments.export_data import _sanitize
            plugins = discover_plugins()
            result = {"plugins": _sanitize(plugins), "plugin_count": len(plugins)}
            if args.audit:
                import torch
                threads = torch.get_num_threads()
                try:
                    torch.set_num_threads(1)
                    result["audits"] = [validate_plugin_contract(name) for name in plugins]
                finally:
                    torch.set_num_threads(threads)
        elif args.command == "dlm-demo":
            from lmhub.dlm.diffusion import run_dlm_vs_ar_multiepoch
            result = run_dlm_vs_ar_multiepoch(steps=2 if args.fast else 30, epochs=2 if args.fast else 6)
        elif args.command == "rl-demo":
            import math
            from lmhub.rl.trainer import run_rlvr_demo
            if not math.isfinite(args.mismatch_noise):
                raise ValueError("mismatch-noise must be finite")
            result = run_rlvr_demo(algorithm=args.algorithm, mismatch_noise=args.mismatch_noise)
        elif args.command == "gym-demo":
            from lmhub.experiments.export_data import run_gym_demo
            result = run_gym_demo()
        elif args.command == "export-site":
            from lmhub.experiments.export_data import export_observatory_data
            workers = 1 if args.fast else min(4, os.cpu_count() or 1)
            paths = export_observatory_data(args.out_dir, fast=args.fast, workers=workers)
            for path in paths:
                print(str(path))
            return 0
        else:
            raise ValueError(f"Unknown command: {args.command}")
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if args.command in ("audit-run", "export-run", "check-public") and result.get("passed") is False:
            return 1
        if args.command == "gym-demo" and not result["smoke_passed"]:
            return 1
    except OSError:
        parser.error("Filesystem operation failed")
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0
