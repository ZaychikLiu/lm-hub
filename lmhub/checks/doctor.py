"""Configuration trap linter, runtime environment check, and public repo doctor."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

from lmhub.models.config import LMConfig

_DELTA_MIXERS = frozenset({
    "deltanet",
    "gdn",
    "kda",
    "gdn2",
    "stable_gdn2",
    "deltaproduct",
    "precond_gdn",
    "precond_kda",
    "momentum_deltanet",
})


def diagnose_config(config: LMConfig) -> list[dict[str, Any]]:
    """Inspect an LMConfig for known silent traps and ordering/stability hazards."""
    from lmhub.protocol.compute import LINEAR_MIXERS

    findings: list[dict[str, Any]] = []

    def add(severity: str, rule_rank: int, code: str, message: str, fix: str) -> None:
        findings.append({
            "severity": severity,
            "rule_rank": rule_rank,
            "code": code,
            "message": message,
            "fix": fix,
        })

    try:
        config.validate()
    except ValueError as exc:
        add(
            "error",
            0,
            "config_validation_error",
            f"Configuration failed validation: {exc}",
            "Adjust invalid dimensions or field combinations before building or training.",
        )
        return findings

    mixers = config.resolved_layer_mixers()
    pes = config.resolved_layer_pes()

    if (
        config.ffn in ("moe", "latent_moe")
        and config.moe_balance == "expert_choice"
        and not config.moe_expert_choice_causal
    ):
        add(
            "error",
            1,
            "expert_choice_noncausal",
            "Expert-Choice MoE routing without moe_expert_choice_causal=True leaks suffix token capacity.",
            "Set moe_expert_choice_causal=True for autoregressive causal language modeling.",
        )

    bad_pe_layers = [
        (idx, mixer, pe)
        for idx, (mixer, pe) in enumerate(zip(mixers, pes))
        if mixer in LINEAR_MIXERS and pe != "nope"
    ]
    if bad_pe_layers and not config.use_qkvo_rope:
        sample_idx, sample_mixer, sample_pe = bad_pe_layers[0]
        add(
            "error",
            2,
            "linear_mixer_ignored_pe",
            f"Layer {sample_idx} uses linear mixer {sample_mixer!r} with pe={sample_pe!r} while use_qkvo_rope=False; positional encoding is silently ignored.",
            "Set pe='nope' (with hybrid_global_pe for global attention layers) or enable use_qkvo_rope=True.",
        )

    if "mla" in mixers and config.mla_absorb_decode and config.mla_qk_norm:
        add(
            "warning",
            3,
            "mla_absorb_qk_norm",
            "mla_qk_norm=True prevents absorbed-key decode in MLAMixer, silently disabling mla_absorb_decode=True.",
            "Set mla_qk_norm=False to preserve absorbed MLA decode, or mla_absorb_decode=False to reflect expanded KV.",
        )

    if ("kda" in mixers or "precond_kda" in mixers) and config.chunk_size > 16:
        add(
            "warning",
            4,
            "kda_chunk_size_gt_16",
            f"KDA mixer configured with chunk_size={config.chunk_size} > 16, narrowing FP32 decay headroom.",
            "Use chunk_size=16 (or <= 16) for safe FP32 range under strong channel decay.",
        )

    if any(m in _DELTA_MIXERS for m in mixers) and config.use_short_conv and not config.conv_on_k and not config.conv_tie_kv:
        add(
            "warning",
            5,
            "delta_short_conv_missing_k",
            "Delta/GDN mixer has use_short_conv=True with conv_on_k=False, degrading key-state recall and induction.",
            "Set conv_on_k=True (or conv_tie_kv=True) when using short convolutions on delta-rule mixers.",
        )

    if (
        config.loop_mode != "none"
        and config.ffn in ("moe", "latent_moe")
        and config.moe_loop_router_mode == "shared"
    ):
        add(
            "warning",
            6,
            "looped_moe_shared_router",
            "Looped MoE uses moe_loop_router_mode='shared', reusing identical routing weights across all recurrence steps.",
            "Consider moe_loop_router_mode='per_step' or 'step_conditioned' for iteration-specialized expert routing.",
        )

    if "gqa" in mixers and (config.n_heads // config.n_kv_heads) < 8:
        ratio = config.n_heads // config.n_kv_heads
        add(
            "info",
            7,
            "gqa_small_group_ratio",
            f"GQA group ratio n_heads // n_kv_heads = {ratio} < 8; Tensor Core decode reuse may be kernel-limited at scale.",
            "Use n_heads // n_kv_heads >= 8 for GPU Tensor Core decode utilization (micro shells may ignore).",
        )

    if config.memory_aug != "none":
        add(
            "info",
            8,
            "memory_aug_no_weight_decay",
            f"memory_aug={config.memory_aug!r} includes sparse lookup tables that must receive zero weight decay.",
            "Ensure optimizer construction routes role 'memory_no_wd' with weight_decay=0.0 (enforced by build_optimizer).",
        )

    return sorted(findings, key=lambda item: (item["rule_rank"], item["code"]))


def run_doctor(
    *,
    preset: str | None = None,
    config_path: Path | None = None,
    check_all: bool = False,
    root: Path | None = None,
) -> dict[str, Any]:
    """Run environment checks, config trap linting, and public-hygiene verification."""
    import torch
    from lmhub.backends.kernels import detect_kernel_capabilities
    from lmhub.checks.public import SANITIZER_ALLOWLIST, check_public_repo
    from lmhub.models.registry import get_preset, list_presets

    selected = sum(bool(x) for x in (preset is not None, config_path is not None, check_all))
    if selected > 1:
        raise ValueError("Specify at most one of preset, config_path, or check_all")

    omp_threads = os.environ.get("OMP_NUM_THREADS")
    environment = {
        "python_version": platform.python_version(),
        "python_supported": (3, 10) <= sys.version_info[:2] < (3, 14),
        "torch_version": torch.__version__,
        "omp_num_threads": omp_threads,
        "omp_single_thread": omp_threads == "1",
        "backends": detect_kernel_capabilities(),
    }

    diagnostics: list[dict[str, Any]] = []
    findings_by_preset: dict[str, list[dict[str, Any]]] = {}
    presets_checked = 0

    if check_all:
        names = list_presets()
        presets_checked = len(names)
        for name in names:
            items = diagnose_config(get_preset(name))
            if items:
                findings_by_preset[name] = items
                for entry in items:
                    diagnostics.append({"preset": name, **entry})
    elif config_path is not None:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        diagnostics = diagnose_config(LMConfig.from_dict(raw))
    elif preset is not None:
        diagnostics = diagnose_config(get_preset(preset))

    def _is_source_repo_root(candidate: Path) -> bool:
        resolved = candidate.resolve()
        if any(part in {"site-packages", "dist-packages"} for part in resolved.parts):
            return False
        return (resolved / "lmhub").is_dir() and ((resolved / "pyproject.toml").is_file() or (resolved / ".git").exists())

    if root is not None:
        public_report = check_public_repo(Path(root))
    else:
        package_parent = Path(__file__).resolve().parents[2]
        cwd = Path.cwd().resolve()
        if _is_source_repo_root(package_parent):
            public_report = check_public_repo(package_parent)
        elif _is_source_repo_root(cwd):
            public_report = check_public_repo(cwd)
        else:
            pkg_dir = Path(__file__).resolve().parents[1]
            raw_report = check_public_repo(pkg_dir)
            filtered = [
                item for item in raw_report["findings"]
                if f"lmhub/{item['file']}" not in SANITIZER_ALLOWLIST
            ]
            public_report = {
                "schema": raw_report["schema"],
                "passed": not filtered,
                "scanned_files": raw_report["scanned_files"],
                "findings": filtered,
            }
    public_summary = {
        "passed": public_report["passed"],
        "scanned_files": public_report["scanned_files"],
        "findings_count": len(public_report["findings"]),
        "findings": public_report["findings"][:50],
    }

    severity_counts = {"error": 0, "warning": 0, "info": 0}
    for item in diagnostics:
        sev = item.get("severity", "info")
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    passed = bool(public_summary["passed"] and severity_counts["error"] == 0)
    result: dict[str, Any] = {
        "schema": "lmhub-doctor-v1",
        "passed": passed,
        "environment": environment,
        "severity_counts": severity_counts,
        "diagnostics": diagnostics,
        "public_check": public_summary,
    }
    if preset is not None:
        result["preset"] = preset
    if check_all:
        result["presets_checked"] = presets_checked
        result["findings_by_preset"] = findings_by_preset
    return result
