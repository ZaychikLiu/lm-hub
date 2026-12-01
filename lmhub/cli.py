"""Command-line entry points for reproducible local experiments and cost models."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from typing import Sequence

_FAMILIES = (
    "baseline",
    "linear",
    "sparse",
    "kv_friendly",
    "hybrid",
    "residual",
    "moe",
    "looped",
    "memory",
    "others",
)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    from lmhub.systems.hardware import HARDWARE_CATALOG
    from lmhub.systems.kv_cache import ARCHITECTURES

    parser = argparse.ArgumentParser(prog="lmhub", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List architecture presets")
    listing.add_argument("--family", choices=_FAMILIES)
    for command in ("audit", "calibrate", "parity", "mup-check"):
        sub = commands.add_parser(command)
        sub.add_argument("--preset", default="dense_gqa",
                         required=command in ("audit", "calibrate", "parity"))
        if command == "audit":
            sub.add_argument("--seq-len", type=_positive)
        elif command == "calibrate":
            sub.add_argument("--anchor", default="dense_gqa")
            sub.add_argument("--tol", type=float, default=0.01)
    roof = commands.add_parser("roofline", help="Analytical inference roofline (not a measured benchmark)")
    roof.add_argument("--preset", help="Populate architecture geometry from a registered preset")
    roof.add_argument("--hw", choices=sorted(HARDWARE_CATALOG), default="h100_sxm")
    roof.add_argument("--arch", choices=ARCHITECTURES, default="gqa")
    roof.add_argument("--seq-len", type=_positive, default=None)
    roof.add_argument("--params-total", type=float, default=7)
    roof.add_argument("--params-active", type=float, default=7)
    roof.add_argument("--n-layers", type=_positive, default=32)
    roof.add_argument("--n-heads", type=_positive, default=32)
    roof.add_argument("--n-kv-heads", type=_positive, default=8)
    roof.add_argument("--head-dim", type=_positive, default=128)
    roof.add_argument("--batch-size", type=_positive, default=1)
    roof.add_argument("--precision", choices=("bf16", "fp16", "fp8", "fp4"), default="bf16")
    parallel = commands.add_parser("parallelism", help="Analytical TP/PP/EP/CP/FSDP planner")
    parallel.add_argument("--preset", help="Populate model dimensions from a registered preset")
    parallel.add_argument("--params-total", type=float, default=None, help="billions of parameters")
    parallel.add_argument("--params-active", type=float, default=None, help="billions of parameters")
    for name in ("n-gpus", "gpus-per-node", "n-layers", "d-model", "n-heads",
                 "n-kv-heads", "seq-len", "global-batch-tokens", "tp", "pp", "ep", "cp"):
        parallel.add_argument("--" + name, type=_positive, default=None)
    parallel.add_argument("--hw", choices=sorted(HARDWARE_CATALOG), default="h100_sxm")
    parallel.add_argument("--cp-mode", choices=("ring", "ulysses"), default="ring")
    parallel.add_argument("--optimizer", choices=("muon_hybrid", "adamw", "adam", "sgd"), default="muon_hybrid")
    parallel.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parallel.add_argument("--dualpipe", action="store_true")
    bench = commands.add_parser("bench", help="Run all six deterministic micro benchmark suites")
    bench.add_argument("--fast", action="store_true")
    bench.add_argument("--workers", type=_positive, default=1)
    bench.add_argument("--out", type=Path, default=Path("results/bench.json"))
    export = commands.add_parser("export-site", help="Write benchmark and research atlas JSON")
    export.add_argument("--fast", action="store_true")
    export.add_argument("--workers", type=_positive, default=None)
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
        sub.add_argument("--workers", type=_positive, default=1)
    plugins = commands.add_parser("plugins", help="List method plugin metadata")
    plugins.add_argument("--audit", action="store_true", help="Validate every plugin contract")
    plugins.add_argument("--name", help="Filter plugins by exact plugin name")
    plugins.add_argument("--check-unknown-ops", action="store_true",
                         help="Require unknown_ops == {} under cost tracing during --audit")
    dlm = commands.add_parser("dlm-demo", help="Run the toy multi-epoch AR/DLM study")
    dlm.add_argument("--fast", action="store_true")
    rl = commands.add_parser("rl-demo", help="Run the toy parity RLVR study")
    rl.add_argument("--algorithm", default="grpo", choices=("grpo", "dapo", "reinforce_pp", "rloo",
                    "maxrl", "gspo", "cispo", "sapo", "reinforce_zero", "vimco", "dr_grpo", "gmpo"))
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
    doctor = commands.add_parser("doctor", help="Diagnose config traps, runtime environment, and public hygiene")
    doctor_target = doctor.add_mutually_exclusive_group()
    doctor_target.add_argument("--preset")
    doctor_target.add_argument("--config", type=Path)
    doctor_target.add_argument("--all", action="store_true")
    diff_cmd = commands.add_parser("diff", help="Compare 2 or 3 presets across axes, modifiers, and audited cost")
    diff_cmd.add_argument("preset_a")
    diff_cmd.add_argument("preset_b")
    diff_cmd.add_argument("preset_c", nargs="?")
    diff_cmd.add_argument("--seq-len", type=_positive)
    new_method = commands.add_parser("new-method", help="Scaffold a zero-edit method plugin")
    new_method.add_argument("slug")
    new_method.add_argument("--family", required=True, choices=_FAMILIES)
    new_method.add_argument("--hook", required=True, choices=("mixer", "ffn", "block"))
    new_method.add_argument("--out-dir", type=Path, default=Path("lmhub/methods"))
    new_method.add_argument("--with-test", action="store_true")
    merge_cmd = commands.add_parser("merge-checkpoints", help="Merge verified checkpoints via WSMCheckpointMerger")
    merge_cmd.add_argument("--checkpoints", nargs="+", required=True, type=Path)
    merge_cmd.add_argument("--weights", nargs="+", type=float)
    merge_cmd.add_argument("--out", required=True, type=Path)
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
    commands.add_parser("backends", help="Probe optional kernel and accelerator capabilities")
    core_eval = commands.add_parser("core-eval", help="Run CORE-22 evaluation or synthetic smoke scaffold")
    core_source = core_eval.add_mutually_exclusive_group()
    core_source.add_argument("--preset", default="dense_gqa")
    core_source.add_argument("--checkpoint", type=Path)
    core_eval.add_argument("--tasks-dir", type=Path)
    core_eval.add_argument("--smoke", action="store_true")
    core_eval.add_argument("--long-context", action="store_true")
    core_eval.add_argument("--seed", type=int, default=42)
    prepare = commands.add_parser("prepare", help="Prepare synthetic shards, validate local data, or emit pinned Climbmix manifest")
    prepare.add_argument("--source", choices=("synthetic", "local", "climbmix"), default="synthetic")
    prepare.add_argument("--out-dir", type=Path, default=Path("data/prepared"))
    prepare.add_argument("--data-dir", type=Path)
    prepare.add_argument("--num-tokens", type=_positive, default=4096)
    prepare.add_argument("--vocab-size", type=_positive, default=256)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--dry-run", action="store_true")
    multimodal = commands.add_parser("multimodal-demo", help="Run compact multimodal prefix-embedding verification")
    multimodal.add_argument("--preset", default="dense_gqa")
    multimodal.add_argument("--fast", action="store_true")
    multimodal.add_argument("--seed", type=int, default=42)
    check_sp = commands.add_parser("check-speedups", help="Verify deterministic numerical parity of --speedups modes")
    check_sp.add_argument("--preset", default="dense_gqa")
    check_sp.add_argument("--mode", choices=("exact", "fast"), default="exact")
    check_sp.add_argument("--steps", type=_positive, default=2)
    check_sp.add_argument("--seed", type=int, default=42)
    megatron = commands.add_parser("megatron-export", help="Export a Megatron-Core TransformerConfig recipe for a preset or config")
    megatron_src = megatron.add_mutually_exclusive_group()
    megatron_src.add_argument("--preset", default="t3_moe_relu2")
    megatron_src.add_argument("--config", type=Path)
    for flag in ("tp", "pp", "ep", "cp"):
        megatron.add_argument("--" + flag, type=_positive, default=1)
    megatron.add_argument("--global-batch-tokens", type=_positive, default=1_048_576)
    megatron.add_argument("--seq-len", type=_positive, default=None)
    megatron.add_argument("--fp32", action="store_true")
    throughput_cmd = commands.add_parser(
        "throughput",
        help="Measure local-host synthetic micro-throughput (not cluster wallclock)",
    )
    throughput_cmd.add_argument("--preset", default="dense_gqa")
    throughput_cmd.add_argument("--batch-size", type=_positive, default=2)
    throughput_cmd.add_argument("--seq-len", type=_positive, default=None)
    throughput_cmd.add_argument("--steps", type=_positive, default=3)
    throughput_cmd.add_argument("--no-backward", action="store_true")
    ufit = commands.add_parser(
        "universal-fit",
        help="Fit universal scaling law collapse and companion horizon LR/WD scaling",
    )
    ufit_src = ufit.add_mutually_exclusive_group(required=True)
    ufit_src.add_argument("--input", type=Path)
    ufit_src.add_argument("--demo", action="store_true")
    ufit.add_argument("--schedule", default="cosine")
    ufit.add_argument("--horizon-rule", choices=("wd_only", "sqrt_t", "completep"), default="wd_only")
    return parser


def _scaffold_new_method(slug: str, family: str, hook: str, out_dir: Path, with_test: bool) -> dict:
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", slug):
        raise ValueError(f"Invalid plugin slug {slug!r}; must match [a-z][a-z0-9_]{{0,63}}")
    out_dir = Path(out_dir)
    plugin_dir = out_dir / slug
    if plugin_dir.exists():
        raise ValueError(f"Plugin directory already exists: {plugin_dir.name}")
    title = " ".join(part.capitalize() for part in slug.split("_"))
    manifest = {
        "name": slug,
        "family": family,
        "title": title,
        "options": {},
        "layer_multiple": 1,
    }
    if hook == "mixer":
        init_src = (
            f'"""{title} causal mixer plugin."""\n'
            "from __future__ import annotations\n\n"
            "import torch\n"
            "from torch import nn\n\n"
            "from lmhub.models.mixers.attention import StandardAttentionMixer\n\n\n"
            "class MethodMixer(StandardAttentionMixer):\n"
            "    \"\"\"Causal mixer scaffold; customize attention or recurrence here.\"\"\"\n\n"
            "    def __init__(self, config, layer_idx: int):\n"
            "        super().__init__(config, layer_idx, \"gqa\", config.pe)\n"
            "        self.method_scale = nn.Parameter(torch.ones(config.d_model))\n\n"
            "    def forward(self, x, *, shared_kv=None, v0=None, v_aug=None, token_ids=None, exec_mode=None):\n"
            "        out, loss, extras = super().forward(\n"
            "            x, shared_kv=shared_kv, v0=v0, v_aug=v_aug, token_ids=token_ids, exec_mode=exec_mode\n"
            "        )\n"
            "        return out * self.method_scale.to(out.dtype), loss, extras\n\n\n"
            "def mixer(config, layer_idx: int):\n"
            "    return MethodMixer(config, layer_idx)\n"
        )
    elif hook == "ffn":
        init_src = (
            f'"""{title} FFN plugin."""\n'
            "from __future__ import annotations\n\n"
            "import torch\n"
            "from torch import nn\n\n"
            "from lmhub.models.macro.moe import DenseFFN\n\n\n"
            "class MethodFFN(DenseFFN):\n"
            "    \"\"\"Feed-forward scaffold; customize channel mixing here.\"\"\"\n\n"
            "    def __init__(self, config):\n"
            "        super().__init__(config)\n"
            "        self.method_scale = nn.Parameter(torch.ones(config.d_model))\n\n"
            "    def forward(self, x, token_ids=None, *, step=0, active_mask=None):\n"
            "        out, aux = super().forward(x, token_ids=token_ids, step=step, active_mask=active_mask)\n"
            "        return out * self.method_scale.to(out.dtype), aux\n\n\n"
            "def ffn(config, layer_idx: int):\n"
            "    return MethodFFN(config)\n"
        )
    else:
        init_src = (
            f'"""{title} block wrapper plugin."""\n'
            "from __future__ import annotations\n\n"
            "import torch\n"
            "from torch import nn\n\n\n"
            "class MethodBlock(nn.Module):\n"
            "    \"\"\"Block wrapper scaffold delegating to the underlying ModularBlock.\"\"\"\n\n"
            "    def __init__(self, inner: nn.Module, config, layer_idx: int):\n"
            "        super().__init__()\n"
            "        self.inner = inner\n"
            "        self.mixer = inner.mixer\n"
            "        self.ffn = inner.ffn\n"
            "        self.norm1 = inner.norm1\n"
            "        self.norm2 = inner.norm2\n"
            "        self.attnres = getattr(inner, \"attnres\", False)\n"
            "        self.mixer_type = getattr(inner, \"mixer_type\", config.mixer)\n"
            "        self.block_scale = nn.Parameter(torch.ones(config.d_model))\n\n"
            "    def forward(self, x, **kwargs):\n"
            "        out, aux, extras = self.inner(x, **kwargs)\n"
            "        return out * self.block_scale.to(out.dtype), aux, extras\n\n\n"
            "def block(inner, config, layer_idx: int):\n"
            "    return MethodBlock(inner, config, layer_idx)\n"
        )

    plugin_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = plugin_dir / "method.json"
    init_path = plugin_dir / "__init__.py"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    init_path.write_text(init_src, encoding="utf-8")
    created = [manifest_path.name, init_path.name]

    test_file_name = None
    if with_test:
        is_repo_methods = out_dir.resolve() == (Path(__file__).resolve().parents[1] / "methods").resolve()
        test_path = (
            Path(__file__).resolve().parents[2] / "tests" / f"test_plugin_{slug}.py"
            if is_repo_methods
            else out_dir / f"test_{slug}.py"
        )
        test_src = (
            f'"""Contract smoke test for plugin {slug}."""\n'
            "from pathlib import Path\n\n"
            "from lmhub.models.plugins import validate_plugin_contract\n\n\n"
            f"def test_{slug}_contract(monkeypatch):\n"
            "    monkeypatch.setenv('LMHUB_METHOD_PATHS', str(Path(__file__).resolve().parent))\n"
            f"    verdict = validate_plugin_contract({slug!r})\n"
            "    assert all(verdict[k] for k in ('shell', 'gradients', 'fake_tensor', 'causal'))\n"
        )
        if is_repo_methods:
            test_src = (
                f'"""Contract smoke test for plugin {slug}."""\n'
                "from lmhub.models.plugins import validate_plugin_contract\n\n\n"
                f"def test_{slug}_contract():\n"
                f"    verdict = validate_plugin_contract({slug!r})\n"
                "    assert all(verdict[k] for k in ('shell', 'gradients', 'fake_tensor', 'causal'))\n"
            )
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(test_src, encoding="utf-8")
        test_file_name = test_path.name
        created.append(test_file_name)

    return {
        "schema": "lmhub-plugin-scaffold-v1",
        "name": slug,
        "family": family,
        "hook": hook,
        "plugin_dir_name": plugin_dir.name,
        "created_files": created,
    }


def _diff_presets(names: list[str], seq_len: int | None) -> dict:
    from lmhub.models.registry import get_preset
    from lmhub.protocol.compute import audit_model_cost

    overrides = {"seq_len": seq_len} if seq_len is not None else {}
    configs = {name: get_preset(name, **overrides) for name in names}
    audits = {name: audit_model_cost(cfg) for name, cfg in configs.items()}

    config_dicts = {name: cfg.to_dict() for name, cfg in configs.items()}
    all_keys = sorted(set().union(*(d.keys() for d in config_dicts.values())) - {"name", "description"})
    config_diffs = {}
    for key in all_keys:
        vals = [config_dicts[n].get(key) for n in names]
        if any(v != vals[0] for v in vals[1:]):
            config_diffs[key] = {n: config_dicts[n].get(key) for n in names}

    axes_summary = {
        name: {
            "family": cfg.family,
            "mixer": cfg.mixer,
            "pe": cfg.pe,
            "norm": cfg.norm,
            "residual": cfg.residual,
            "ffn": cfg.ffn,
            "loop_mode": cfg.loop_mode,
            "loop_repeats": cfg.loop_repeats,
            "memory_aug": cfg.memory_aug,
        }
        for name, cfg in configs.items()
    }

    metric_keys = (
        "flops_per_token",
        "algorithmic_flops_per_token",
        "kv_or_state_bytes_per_token",
        "fixed_state_bytes",
        "params_total",
        "params_active",
        "params_dense_equiv",
    )
    metrics = {
        name: {key: audits[name][key] for key in metric_keys}
        for name in names
    }
    anchor = names[0]
    anchor_metrics = metrics[anchor]
    delta_pct_vs_anchor = {}
    for name in names[1:]:
        deltas = {}
        for key in metric_keys:
            base = anchor_metrics[key]
            cand = metrics[name][key]
            if base:
                deltas[key] = (cand - base) / base * 100.0
            else:
                deltas[key] = 0.0 if cand == 0 else None
        delta_pct_vs_anchor[name] = deltas

    return {
        "schema": "lmhub-diff-v1",
        "anchor": anchor,
        "presets": names,
        "seq_len": configs[anchor].seq_len,
        "axes_summary": axes_summary,
        "config_diffs": config_diffs,
        "metrics": metrics,
        "delta_pct_vs_anchor": delta_pct_vs_anchor,
    }


def _merge_checkpoints(checkpoints: list[Path], weights: list[float] | None, out_path: Path) -> dict:
    import math
    import torch
    from lmhub.optim.optimizers import WSMCheckpointMerger
    from lmhub.runtime.checkpoint import _save_tensor, verify_checkpoint
    from lmhub.runtime.tracking import atomic_json

    if weights is not None:
        if len(weights) != len(checkpoints):
            raise ValueError("Number of weights must match number of checkpoints")
        if any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("All merge weights must be finite and positive")
    else:
        weights = [1.0] * len(checkpoints)

    merger = WSMCheckpointMerger()
    model_hash = None
    for ckpt, weight in zip(checkpoints, weights):
        ckpt = Path(ckpt)
        if ckpt.is_dir():
            verify_checkpoint(ckpt)
            trainer_state = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))
            ckpt_hash = trainer_state.get("model_hash")
            if model_hash is None:
                model_hash = ckpt_hash
            elif ckpt_hash is not None and ckpt_hash != model_hash:
                raise ValueError("Cannot merge checkpoints with mismatched model_hash")
            state = torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True)
        elif ckpt.is_file():
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(ckpt)
        merger.update(state, weight=weight)

    merged = merger.merge()
    out_path = Path(out_path)
    if out_path.suffix in (".pt", ".pth", ".bin"):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _save_tensor(out_path, merged)
        artifact_name = out_path.name
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        _save_tensor(out_path / "model.pt", merged)
        atomic_json(
            out_path / "merge_manifest.json",
            {
                "schema": "lmhub-wsm-merge-v1",
                "num_checkpoints": merger.num_checkpoints,
                "total_weight": merger.total_weight,
                "weights": weights,
                "model_hash": model_hash,
            },
        )
        artifact_name = f"{out_path.name}/model.pt"

    return {
        "schema": "lmhub-wsm-merge-v1",
        "num_checkpoints": merger.num_checkpoints,
        "total_weight": merger.total_weight,
        "num_tensors": len(merged),
        "model_hash": model_hash,
        "artifact": artifact_name,
    }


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
        elif args.command == "doctor":
            from lmhub.checks.doctor import run_doctor
            result = run_doctor(preset=args.preset, config_path=args.config, check_all=args.all)
        elif args.command == "diff":
            names = [args.preset_a, args.preset_b] + ([args.preset_c] if args.preset_c else [])
            result = _diff_presets(names, args.seq_len)
        elif args.command == "new-method":
            result = _scaffold_new_method(args.slug, args.family, args.hook, args.out_dir, args.with_test)
        elif args.command == "merge-checkpoints":
            result = _merge_checkpoints(args.checkpoints, args.weights, args.out)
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
            get_preset(args.preset)
            result = run_parity_matrix(presets=(args.preset,))
        elif args.command == "mup-check":
            from lmhub.scaling.mup import run_coordinate_check
            get_preset(args.preset)
            result = run_coordinate_check(preset=args.preset)
        elif args.command == "roofline":
            from lmhub.systems.roofline import analyze_lm_config_systems, analyze_roofline
            if args.preset:
                cfg = get_preset(args.preset)
                result = analyze_lm_config_systems(
                    cfg, hardware_id=args.hw, batch_size=args.batch_size,
                    seq_len=args.seq_len, precision=args.precision,
                )
            else:
                seq_len = 8192 if args.seq_len is None else args.seq_len
                result = analyze_roofline(args.hw, args.arch, args.params_active, args.params_total,
                    args.n_layers, args.n_heads, args.n_kv_heads, args.head_dim,
                    seq_len, batch_size=args.batch_size, precision=args.precision)
        elif args.command == "parallelism":
            from lmhub.systems.parallelism import plan_3d_parallelism
            kwargs = vars(args).copy()
            del kwargs["command"]
            preset_name = kwargs.pop("preset", None)
            if preset_name:
                from lmhub.protocol.compute import audit_model_cost
                cfg = get_preset(preset_name)
                cost = audit_model_cost(cfg)
                if kwargs["params_total"] is None:
                    kwargs["params_total"] = cost["params_total"] / 1e9
                if kwargs["params_active"] is None:
                    kwargs["params_active"] = cost["params_active"] / 1e9
                if kwargs["n_layers"] is None:
                    kwargs["n_layers"] = cfg.n_layers
                if kwargs["d_model"] is None:
                    kwargs["d_model"] = cfg.d_model
                if kwargs["n_heads"] is None:
                    kwargs["n_heads"] = cfg.n_heads
                if kwargs["n_kv_heads"] is None:
                    kwargs["n_kv_heads"] = cfg.n_kv_heads
                if kwargs["seq_len"] is None:
                    kwargs["seq_len"] = cfg.seq_len
                if kwargs["ep"] is None:
                    kwargs["ep"] = 8 if cfg.ffn in ("moe", "latent_moe") else 1
            defaults = {
                "params_total": 671.0, "params_active": 37.0,
                "n_gpus": 64, "gpus_per_node": 8, "n_layers": 64,
                "d_model": 7168, "n_heads": 56, "n_kv_heads": 8,
                "seq_len": 8192, "global_batch_tokens": 1048576,
                "tp": 1, "pp": 1, "ep": 8, "cp": 1,
            }
            for k, v in defaults.items():
                if kwargs[k] is None:
                    kwargs[k] = v
            kwargs["params_total_b"] = kwargs.pop("params_total")
            kwargs["params_active_b"] = kwargs.pop("params_active")
            kwargs["hw_id"] = kwargs.pop("hw")
            result = plan_3d_parallelism(**kwargs)
        elif args.command == "bench":
            from lmhub.experiments.runner import run_full_benchmark
            result = run_full_benchmark(fast=args.fast, workers=args.workers)
            serialized = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(serialized, encoding="utf-8")
            print(str(args.out))
            return 0
        elif args.command == "ablate":
            from lmhub.experiments.ablations import run_all_ablation_suites, run_ablation_suite
            result = (
                run_all_ablation_suites(fast=args.fast, workers=args.workers)
                if args.all
                else run_ablation_suite(args.suite, fast=args.fast, workers=args.workers)
            )
        elif args.command == "conjectures":
            from lmhub.experiments.conjectures import run_all_conjectures, run_conjecture
            result = (
                run_all_conjectures(fast=args.fast, workers=args.workers)
                if args.all
                else run_conjecture(args.lab, fast=args.fast)
            )
        elif args.command == "plugins":
            import math
            from lmhub.models.plugins import discover_plugins, validate_plugin_contract
            from lmhub.experiments.export_data import _sanitize
            plugins = discover_plugins()
            if args.name:
                if args.name not in plugins:
                    raise KeyError(f"Unknown plugin {args.name!r}")
                plugins = {args.name: plugins[args.name]}
            result = {"plugins": _sanitize(plugins), "plugin_count": len(plugins)}
            if args.audit:
                import torch
                from lmhub.protocol.compute import audit_model_cost
                threads = torch.get_num_threads()
                try:
                    torch.set_num_threads(1)
                    audits = []
                    for name in plugins:
                        entry = validate_plugin_contract(name)
                        if args.check_unknown_ops:
                            base_cfg = get_preset(name)
                            plugin_opts = getattr(base_cfg, "plugin_options", None) or plugins[name].get("options") or {}
                            plugin_groups = int(plugin_opts.get("groups", 1) or 1)
                            n_layers = (
                                len(base_cfg.layer_mixers)
                                if base_cfg.layer_mixers
                                else max(4, base_cfg.n_layers, getattr(base_cfg, "attnres_blocks", 1), plugin_groups)
                            )
                            layer_mult = int(plugins[name].get("layer_multiple", 1) or 1)
                            if n_layers % layer_mult:
                                n_layers = math.lcm(n_layers, layer_mult)
                            cfg = get_preset(
                                name,
                                vocab_size=32,
                                seq_len=8,
                                d_model=32,
                                n_heads=2,
                                n_kv_heads=2,
                                head_dim=16,
                                d_ff=64,
                                n_layers=n_layers,
                            )
                            unknown = audit_model_cost(cfg)["unknown_ops"]
                            entry["unknown_ops"] = unknown
                            entry["unknown_ops_empty"] = unknown == {}
                            entry["checked_n_layers"] = n_layers
                            if unknown != {}:
                                raise ValueError(f"Plugin {name}: unknown ops {unknown}")
                        audits.append(entry)
                    result["audits"] = audits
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
        elif args.command == "backends":
            from lmhub.backends.kernels import detect_kernel_capabilities
            result = detect_kernel_capabilities()
        elif args.command == "core-eval":
            from lmhub.data.core_eval import evaluate_core22, evaluate_long_context
            if args.checkpoint:
                from lmhub.evaluate import checkpoint_model
                model, _ = checkpoint_model(args.checkpoint)
            else:
                from lmhub.models.registry import build_model
                model = build_model(get_preset(args.preset)).eval()
            if args.tasks_dir is not None or args.smoke or not args.long_context:
                result = evaluate_core22(model, tasks_dir=args.tasks_dir, smoke=args.smoke, seed=args.seed)
                if args.long_context:
                    result["long_context"] = evaluate_long_context(model, seed=args.seed)
            else:
                result = evaluate_long_context(model, seed=args.seed)
        elif args.command == "prepare":
            from lmhub.data.prepare import prepare_dataset
            result = prepare_dataset(
                source=args.source,
                out_dir=args.out_dir,
                num_tokens=args.num_tokens,
                vocab_size=args.vocab_size,
                seed=args.seed,
                dry_run=args.dry_run,
                data_dir=args.data_dir,
            )
        elif args.command == "multimodal-demo":
            from lmhub.multimodal import run_multimodal_demo
            get_preset(args.preset)
            result = run_multimodal_demo(preset=args.preset, fast=args.fast, seed=args.seed)
        elif args.command == "check-speedups":
            from lmhub.backends.speedups import verify_speedups_parity
            get_preset(args.preset)
            result = verify_speedups_parity(args.preset, mode=args.mode, steps=args.steps, seed=args.seed)
        elif args.command == "megatron-export":
            from lmhub.models.config import LMConfig
            from lmhub.scaling.megatron_bridge import export_megatron_recipe
            cfg = LMConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8"))) if args.config else get_preset(args.preset)
            result = export_megatron_recipe(
                cfg,
                tp=args.tp,
                pp=args.pp,
                ep=args.ep,
                cp=args.cp,
                global_batch_tokens=args.global_batch_tokens,
                seq_len=args.seq_len,
                bf16=not args.fp32,
            )
        elif args.command == "throughput":
            from lmhub.systems.throughput import benchmark_model_throughput
            get_preset(args.preset)
            result = benchmark_model_throughput(
                args.preset,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                measure_steps=args.steps,
                include_backward=not args.no_backward,
            )
        elif args.command == "universal-fit":
            from lmhub.scaling.batch_lr import scale_lr_wd_for_batch_and_horizon
            from lmhub.scaling.universal import (
                fit_universal_scaling_law,
                make_synthetic_scaling_family,
                predict_early_stop_trajectory,
            )

            def _jsonable(value):
                if isinstance(value, dict):
                    return {str(k): _jsonable(v) for k, v in value.items()}
                if isinstance(value, (list, tuple)):
                    return [_jsonable(v) for v in value]
                if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
                    return _jsonable(value.tolist())
                return value

            payload = None
            if args.demo:
                runs = make_synthetic_scaling_family(schedule=args.schedule)
            else:
                raw = json.loads(args.input.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    runs = raw
                elif isinstance(raw, dict) and "runs" in raw:
                    payload = raw
                    runs = raw["runs"]
                else:
                    raise ValueError("Input JSON must be a list of runs or a dict containing 'runs'")
            fit_result = fit_universal_scaling_law(runs, schedule=args.schedule)
            lr_wd_example = scale_lr_wd_for_batch_and_horizon(
                1e-3,
                0.1,
                4096,
                4096,
                base_steps=1000,
                target_steps=4000,
                horizon_rule=args.horizon_rule,
            )
            result = _jsonable({
                "schema": "lmhub-universal-fit-v1",
                "demo": bool(args.demo),
                "schedule": args.schedule,
                "horizon_rule": args.horizon_rule,
                "num_runs": len(runs),
                "fit": fit_result,
                "lr_wd_horizon_example": lr_wd_example,
            })
            if isinstance(payload, dict) and ("target_scale" in payload or "early_stop" in payload):
                early_cfg = payload.get("early_stop") if isinstance(payload.get("early_stop"), dict) else {}
                target_scale = early_cfg.get("target_scale", payload.get("target_scale"))
                if target_scale is not None:
                    kwargs = {}
                    for key in ("observed_steps", "observed_losses", "total_steps"):
                        val = early_cfg.get(key, payload.get(key))
                        if val is not None:
                            kwargs[key] = val
                    result["early_stop_prediction"] = _jsonable(
                        predict_early_stop_trajectory(fit_result, target_scale, **kwargs)
                    )
        elif args.command == "export-site":
            from lmhub.experiments.export_data import export_observatory_data
            workers = args.workers if args.workers is not None else (1 if args.fast else min(12, os.cpu_count() or 1))
            paths = export_observatory_data(args.out_dir, fast=args.fast, workers=workers)
            for path in paths:
                print(str(path))
            return 0
        else:
            raise ValueError(f"Unknown command: {args.command}")
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if args.command in ("audit-run", "export-run", "check-public", "doctor", "check-speedups") and result.get("passed") is False:
            return 1
        if args.command == "gym-demo" and not result["smoke_passed"]:
            return 1
    except OSError as exc:
        parser.error(f"Filesystem operation failed: {exc}")
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0
