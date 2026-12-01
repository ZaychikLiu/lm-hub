"""One dispatch surface for local JSON-RPC/MCP and HTTP research clients.

Candidate code executes only in bounded child processes. Synthetic checks are
research evidence, never benchmark admission or large-scale quality claims.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import getpass
import hmac
import os
import socket
import tempfile
import copy
import json
import math
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .isolation import docker_image_available, probe_isolation_capabilities
from .ledger import BudgetLedger
from .packaging import package_candidate, sign_evidence, verify_evidence
from .sandbox import ExecutionSandbox

_IN_WORKER_SUBPROCESS = False


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def _host_identities() -> tuple[str, ...]:
    hostname = socket.gethostname()
    return (getpass.getuser(), hostname, hostname.split(".")[0])


def _schema(properties=None, required=()):
    return {"type": "object", "properties": properties or {},
            "required": list(required), "additionalProperties": False}


_CANDIDATE = {"preset": {"type": "string"}, "config": {"type": "object"}}
_TOOLS = [
    {"name": "list_methods", "description": "List registered LM Hub architectures.", "inputSchema": _schema()},
    {"name": "audit_candidate", "description": "Static cost audit of a frozen configuration.", "inputSchema": _schema(_CANDIDATE)},
    {"name": "calibrate_candidate", "description": "Cost-only calibration to dense_gqa within 1%.", "inputSchema": _schema(_CANDIDATE)},
    {"name": "submit_candidate_run", "description": "Calibrate, train 1–8 synthetic steps, evaluate held-out BPB and validation gates; sign and settle evidence.",
     "inputSchema": _schema({
         **_CANDIDATE,
         "files": {"type": "object"},
         "timeout_s": {"type": "number", "minimum": 0.01, "maximum": 300},
         "steps": {"type": "integer", "minimum": 1, "maximum": 8},
         "validate_gates": {
             "type": "array",
             "items": {
                 "type": "string",
                 "enum": ["construction", "numerical", "causal", "checkpoint", "cost_coverage", "telemetry_health"],
             },
             "maxItems": 16,
         },
     })},
    {"name": "get_budget", "description": "Read shared campaign accounting.", "inputSchema": _schema()},
    {"name": "list_runs", "description": "List recorded runs in the campaign ledger.",
     "inputSchema": _schema({
         "status": {"type": "string", "enum": ["reserved", "completed", "failed", "rejected"]},
         "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
     })},
    {"name": "compare_against_noise_floor", "description": "Compare candidate scores or run IDs against baseline noise floor.",
     "inputSchema": _schema({
         "candidate_scores": {"type": "array", "items": {"type": "number"}, "maxItems": 4096},
         "baseline_scores": {"type": "array", "items": {"type": "number"}, "maxItems": 4096},
         "candidate_run_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}, "maxItems": 1024},
         "baseline_run_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}, "maxItems": 1024},
         "lower_is_better": {"type": "boolean"},
         "z_threshold": {"type": "number", "minimum": 0.0},
     })},
    {"name": "verify_evidence", "description": "Authenticate an evidence bundle.", "inputSchema": _schema({"signed_bundle": {"type": "object"}}, ("signed_bundle",))},
]


def compare_against_noise_floor(
    candidate_scores: Sequence[float] | float,
    baseline_scores: Sequence[float] | float,
    *,
    lower_is_better: bool = True,
    z_threshold: float = 2.0,
) -> dict[str, Any]:
    """Evaluate whether candidate scores clear the multi-seed baseline noise floor."""
    from lmhub.data.eval import compare_against_noise_floor as _impl

    return _impl(
        candidate_scores,
        baseline_scores,
        lower_is_better=lower_is_better,
        z_threshold=z_threshold,
    )


def _stable_cost_audit(cost: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cost.items() if k != "elapsed_seconds"}


def _get_header(headers: Any, name: str) -> str | None:
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val)
    target = name.lower()
    items = headers.items() if hasattr(headers, "items") else ()
    for k, v in items:
        if str(k).lower() == target:
            return str(v)
    return None


def _is_valid_loopback_host(host_header: str) -> bool:
    raw = host_header.strip()
    if not raw:
        return False
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return False
        hostname = raw[1:end].lower()
        rest = raw[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return False
    else:
        if ":" in raw:
            hostname, port_str = raw.rsplit(":", 1)
            if not port_str.isdigit():
                return False
            hostname = hostname.lower()
        else:
            hostname = raw.lower()
    return hostname in {"127.0.0.1", "localhost", "::1"}


class GymController:
    def __init__(
        self,
        ledger=None,
        *,
        db_path=":memory:",
        total_flops=10**12,
        max_runs=100,
        secret_key=None,
        sandbox=None,
        protocol=None,
        allow_unisolated: bool = False,
        auth_token: str | None = None,
    ):
        from lmhub.protocol.spec import PROTOCOLS
        if not isinstance(allow_unisolated, bool):
            raise ValueError("allow_unisolated must be a boolean")
        env_allow = os.environ.get("LMHUB_ALLOW_UNISOLATED", "").strip().lower() in {"1", "true", "yes"}
        self.allow_unisolated = allow_unisolated or env_allow
        self.ledger = ledger if ledger is not None else BudgetLedger(db_path, total_flops, max_runs)
        self.secret_key = secret_key if secret_key is not None else secrets.token_hex(32)
        if not isinstance(self.secret_key, str) or not self.secret_key:
            raise ValueError("secret_key must be a nonempty string")
        if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
            raise ValueError("auth_token must be a nonempty string")
        self.auth_token = auth_token if auth_token is not None else secrets.token_urlsafe(32)
        if sandbox is None:
            self.sandbox = self._select_default_sandbox()
        else:
            if sandbox.mode == "none" and not self.allow_unisolated:
                raise ValueError("ExecutionSandbox('none') requires allow_unisolated=True")
            self.sandbox = sandbox
        self.protocol = protocol if protocol is not None else PROTOCOLS["local-micro-v1"]
        self._worker_lock = threading.Lock()
        self._servers = []

    @staticmethod
    def _select_default_sandbox() -> ExecutionSandbox:
        caps = probe_isolation_capabilities()
        if caps["bwrap_available"]:
            return ExecutionSandbox("bwrap")
        if caps["docker_available"] and docker_image_available():
            return ExecutionSandbox("docker")
        return ExecutionSandbox("subprocess_rlimit")

    def _validate_config_bounds(self, config) -> None:
        if (config.seq_len != self.protocol.seq_len or config.vocab_size != self.protocol.vocab_size
                or config.precision_sim != self.protocol.precision):
            raise ValueError("configuration must match frozen protocol dimensions and precision")
        # This local service has a bounded research scope, independent of run budget.
        for value in config.to_dict().values():
            if isinstance(value, (int, float)) and (not math.isfinite(value) or abs(value) > 1_000_000):
                raise ValueError("configuration exceeds local micro limits")
        if (config.n_layers > 16 or config.d_model > 512 or config.d_ff > 4096
                or config.seq_len > 512 or config.vocab_size > 4096
                or config.moe_num_experts > 16 or config.loop_repeats > 8):
            raise ValueError("configuration exceeds local micro limits")
        if config.beta_max > 1.95:
            raise ValueError("beta_max exceeds 1.95 ceiling")
        if (
            isinstance(config.circle_max_steps, bool) or config.circle_max_steps < 0 or config.circle_max_steps > 8
            or int(config.use_mtp_heads) < 0 or int(config.use_mtp_heads) > 8
            or isinstance(config.mhc_sinkhorn_iters, bool) or config.mhc_sinkhorn_iters < 0 or config.mhc_sinkhorn_iters > 32
            or isinstance(config.hc_streams, bool) or config.hc_streams < 1 or config.hc_streams > 16
            or isinstance(config.xhc_active_streams, bool) or config.xhc_active_streams < 1 or config.xhc_active_streams > 16
            or config.n_heads < 1 or config.n_heads > 32
            or config.n_kv_heads < 1 or config.n_kv_heads > 32
            or config.head_dim < 1 or config.head_dim > 256
            or isinstance(config.tpa_rank, bool) or config.tpa_rank < 1 or config.tpa_rank > 32
            or isinstance(config.gsa_num_slots, bool) or config.gsa_num_slots < 1 or config.gsa_num_slots > 64
            or isinstance(config.deltaproduct_householder, bool) or config.deltaproduct_householder < 1 or config.deltaproduct_householder > 8
        ):
            raise ValueError("configuration exceeds local micro limits")
        if config.loop_mode == "shift1_fbt" and config.seq_len > 64:
            raise ValueError("shift1_fbt sequence length exceeds local micro limit (<= 64)")

    @staticmethod
    def _ensure_builtin_preset(preset_name: str) -> None:
        from lmhub.models.plugins import ROOT, discover_plugins
        from lmhub.models.registry import PRESETS

        if preset_name not in PRESETS:
            raise ValueError(
                f"Non-builtin preset {preset_name!r} cannot execute in controller process; use submit_candidate_run"
            )
        if os.environ.get("LMHUB_METHOD_PATHS", "").strip():
            plugins = discover_plugins()
            if preset_name in plugins and Path(plugins[preset_name]["path"]).resolve().parent != ROOT.resolve():
                raise ValueError(
                    f"External plugin {preset_name!r} cannot execute in controller process; use submit_candidate_run"
                )

    def _anchor_cost(self, config) -> float:
        from lmhub.models.registry import get_preset
        from lmhub.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost

        anchor = get_preset(
            "dense_gqa",
            seq_len=self.protocol.seq_len,
            vocab_size=self.protocol.vocab_size,
            precision_sim=self.protocol.precision,
            d_model=config.d_model,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            d_ff=max(16, int(config.d_model * 2.75)),
        )
        anchor_audit = audit_model_cost(anchor, optimizer_step_tokens=self.protocol.global_batch_tokens)
        key = OPTIMIZER_COST_KEYS[self.protocol.optimizer]
        mode = "algorithmic" if config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil" else "executed"
        cost_key = "algorithmic_flops_per_token_by_optimizer" if mode == "algorithmic" else "flops_per_token_by_optimizer"
        return float(anchor_audit[cost_key][key])

    def list_mcp_tools(self):
        return copy.deepcopy(_TOOLS)

    def _config(self, arguments):
        from lmhub.models.registry import get_preset
        overrides = arguments.get("config", {})
        if any(k in overrides for k in ("name", "description")):
            raise ValueError("identity overrides are not supported")
        preset_name = arguments.get("preset", "dense_gqa")
        if not _IN_WORKER_SUBPROCESS:
            self._ensure_builtin_preset(preset_name)
        config = get_preset(preset_name, **overrides)
        self._validate_config_bounds(config)
        return config

    def _calibrate(self, config):
        from lmhub.protocol.calibrate import calibrate_to_anchor
        target = self._anchor_cost(config)
        opt = self.protocol.optimizer
        mode = "algorithmic" if config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil" else "executed"
        return calibrate_to_anchor(config, target, tolerance=min(.01, self.protocol.preflight_flops_tol),
                                   optimizer_step_tokens=self.protocol.global_batch_tokens, optimizer=opt,
                                   cost_mode=mode)

    def call(self, name, arguments=None):
        arguments = {} if arguments is None else arguments
        tool = next((t for t in _TOOLS if t["name"] == name), None)
        if tool is None:
            raise ValueError("unknown tool")
        self._validate(arguments, tool["inputSchema"])
        if name == "list_methods":
            from lmhub.models.registry import list_presets, PRESET_META
            from lmhub.models.plugins import discover_plugins
            plugins = discover_plugins()
            return {"methods": [{"name": n, **PRESET_META.get(n, {
                k: v for k, v in plugins.get(n, {}).items()
                if k in {"family", "description", "title", "options"}})} for n in list_presets()]}
        if name == "get_budget":
            return self.ledger.get_budget()
        if name == "list_runs":
            return self.list_runs(status=arguments.get("status"), limit=arguments.get("limit"))
        if name == "compare_against_noise_floor":
            return self.compare_against_noise_floor(**arguments)
        if name == "verify_evidence":
            return {"valid": verify_evidence(arguments["signed_bundle"], self.secret_key)}
        if name == "submit_candidate_run":
            return self._submit(None, arguments)
        self._ensure_builtin_preset(arguments.get("preset", "dense_gqa"))
        config = self._config(arguments)
        if name == "audit_candidate":
            from lmhub.protocol.compute import audit_model_cost
            return {"config_fingerprint": config.fingerprint, "protocol_fingerprint": self.protocol.fingerprint,
                    "audit": audit_model_cost(config, optimizer_step_tokens=self.protocol.global_batch_tokens)}
        if name == "calibrate_candidate":
            config, report = self._calibrate(config)
            return {"config": config.to_dict(), "config_fingerprint": config.fingerprint, "calibration": report}
        return self._submit(config, arguments)

    def list_runs(self, *, status: str | None = None, limit: int | None = None) -> dict[str, Any]:
        if status is not None and status not in {"reserved", "completed", "failed", "rejected"}:
            raise ValueError("status must be reserved, completed, failed, or rejected")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise ValueError("limit must be a positive integer")
        records = []
        if hasattr(self.ledger, "_db") and hasattr(self.ledger, "_lock"):
            with self.ledger._lock:
                rows = self.ledger._db.execute("SELECT run_id FROM runs ORDER BY run_id").fetchall()
            run_ids = [row["run_id"] for row in rows]
        else:
            run_ids = list(range(1, self.ledger.get_budget()["used_runs"] + 1))
        for rid in run_ids:
            try:
                rec = self.ledger.get_run(rid)
            except KeyError:
                continue
            if status is not None and rec["status"] != status:
                continue
            evidence = rec.get("evidence") or {}
            payload = evidence.get("payload") or {}
            metrics = payload.get("metrics") or {}
            audit = payload.get("audit") or {}
            records.append({
                "run_id": rec["run_id"],
                "status": rec["status"],
                "allocated_flops": rec["allocated_flops"],
                "spent_flops": rec["spent_flops"],
                "released_flops": rec["released_flops"],
                "candidate_sha256": payload.get("candidate_sha256"),
                "dev_bpb": metrics.get("dev_bpb"),
                "steps": metrics.get("steps"),
                "config_fingerprint": audit.get("config_fingerprint"),
            })
        if limit is not None:
            records = records[-limit:]
        return {"runs": records, "count": len(records), "budget": self.ledger.get_budget()}

    def compare_against_noise_floor(
        self,
        *,
        candidate_scores: Sequence[float] | float | None = None,
        baseline_scores: Sequence[float] | float | None = None,
        candidate_run_ids: Sequence[int] | None = None,
        baseline_run_ids: Sequence[int] | None = None,
        lower_is_better: bool = True,
        z_threshold: float = 2.0,
    ) -> dict[str, Any]:
        def resolve_run_bpbs(run_ids: Sequence[int], label: str) -> list[float]:
            if not run_ids:
                raise ValueError(f"{label} must be nonempty")
            vals = []
            for rid in run_ids:
                if isinstance(rid, bool) or not isinstance(rid, int):
                    raise ValueError(f"{label} entries must be integer run IDs")
                rec = self.ledger.get_run(rid)
                bpb = (((rec.get("evidence") or {}).get("payload") or {}).get("metrics") or {}).get("dev_bpb")
                if isinstance(bpb, bool) or not isinstance(bpb, (int, float)) or not math.isfinite(bpb):
                    raise ValueError(f"Run {rid} has no valid finite dev_bpb metric")
                vals.append(float(bpb))
            return vals

        if candidate_scores is not None and candidate_run_ids is not None:
            raise ValueError("Provide candidate_scores or candidate_run_ids, not both")
        if baseline_scores is not None and baseline_run_ids is not None:
            raise ValueError("Provide baseline_scores or baseline_run_ids, not both")
        if candidate_scores is None:
            if candidate_run_ids is None:
                raise ValueError("Provide candidate_scores or candidate_run_ids")
            candidate_scores = resolve_run_bpbs(candidate_run_ids, "candidate_run_ids")
        if baseline_scores is None:
            if baseline_run_ids is None:
                raise ValueError("Provide baseline_scores or baseline_run_ids")
            baseline_scores = resolve_run_bpbs(baseline_run_ids, "baseline_run_ids")
        return compare_against_noise_floor(
            candidate_scores,
            baseline_scores,
            lower_is_better=lower_is_better,
            z_threshold=z_threshold,
        )

    @classmethod
    def _validate(cls, value: Any, schema: dict[str, Any], _depth: int = 0) -> None:
        if _depth > 16:
            raise ValueError("tool arguments exceed nesting limit")
        types = {"object": dict, "string": str, "number": (int, float), "integer": int, "array": list, "boolean": bool}
        expected_type = schema.get("type")
        if expected_type is not None:
            if not isinstance(value, types[expected_type]) or (
                expected_type in {"number", "integer"} and isinstance(value, bool)
            ):
                raise ValueError("invalid argument type")
        if expected_type in {"number", "integer"}:
            if not math.isfinite(value) or value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf):
                raise ValueError("argument outside bounds")
        if expected_type == "string":
            if "minLength" in schema and len(value) < schema["minLength"]:
                raise ValueError("string shorter than minLength")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                raise ValueError("string exceeds maxLength")
        if "enum" in schema:
            if not any(type(value) is type(opt) and value == opt for opt in schema["enum"]):
                raise ValueError("argument not in allowed enum values")
        if expected_type == "array":
            if "minItems" in schema and len(value) < schema["minItems"]:
                raise ValueError("array shorter than minItems")
            if "maxItems" in schema and len(value) > schema["maxItems"]:
                raise ValueError("array exceeds maxItems")
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for item in value:
                    cls._validate(item, item_schema, _depth + 1)
        if expected_type == "object":
            props = schema.get("properties")
            if props is not None:
                if schema.get("additionalProperties", True) is False and set(value) - set(props):
                    raise ValueError("invalid tool arguments")
                if set(schema.get("required", ())) - set(value):
                    raise ValueError("invalid tool arguments")
                for key, subval in value.items():
                    if key in props:
                        cls._validate(subval, props[key], _depth + 1)
                    elif isinstance(schema.get("additionalProperties"), dict):
                        cls._validate(subval, schema["additionalProperties"], _depth + 1)

    @staticmethod
    def _validate_and_sanitize_metrics(raw_metrics: Any, *, steps: int, seq_len: int, gates: list[str]) -> dict[str, Any] | None:
        from lmhub.protocol.audit import _clean

        if not isinstance(raw_metrics, dict):
            return None
        required = {"steps", "train_losses", "dev_bpb", "dev_bytes", "optimizer", "gates", "benchmark_complete"}
        if not required <= set(raw_metrics):
            return None
        if type(raw_metrics["steps"]) is not int or raw_metrics["steps"] != steps:
            return None
        losses = raw_metrics["train_losses"]
        if not isinstance(losses, list) or len(losses) != steps:
            return None
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in losses):
            return None
        dev_bpb = raw_metrics["dev_bpb"]
        if isinstance(dev_bpb, bool) or not isinstance(dev_bpb, (int, float)) or not math.isfinite(dev_bpb) or dev_bpb <= 0:
            return None
        if type(raw_metrics["dev_bytes"]) is not int or raw_metrics["dev_bytes"] != seq_len:
            return None
        if raw_metrics["optimizer"] != "adamw" or raw_metrics["benchmark_complete"] is not False:
            return None
        gate_map = raw_metrics["gates"]
        if not isinstance(gate_map, dict) or set(gate_map) != set(gates):
            return None
        if any(not isinstance(v, bool) for v in gate_map.values()):
            return None
        cleaned = _clean(raw_metrics, _host_identities())
        try:
            json.dumps(cleaned, allow_nan=False)
        except (TypeError, ValueError):
            return None
        return cleaned

    def _verify_prepared_and_compute_charge(
        self,
        prepared: Any,
        arguments: dict[str, Any],
        package: dict[str, Any] | None,
        steps: int,
        gates: list[str],
    ) -> tuple[str | None, Any, dict[str, Any] | None]:
        """Independently compute/verify calibrated config, cost audit, and FLOPs charge."""
        from lmhub.models.config import LMConfig
        from lmhub.protocol.audit import _clean, build_run_audit
        from lmhub.protocol.compute import OPTIMIZER_COST_KEYS

        if not isinstance(prepared, dict) or not {"config", "calibration", "audit", "charged_flops"} <= set(prepared):
            return "preflight_tampering_detected", None, None
        calibration = prepared["calibration"]
        if not isinstance(calibration, dict) or not calibration.get("matched"):
            return "cost_calibration_failed", calibration, None

        raw_cfg = prepared["config"]
        if not isinstance(raw_cfg, dict):
            return "preflight_tampering_detected", None, None
        cfg_fields = {k: v for k, v in raw_cfg.items() if k != "plugin_options"}
        cfg = LMConfig.from_dict(cfg_fields)
        cfg.validate()
        self._validate_config_bounds(cfg)

        validation_forwards = 1 + 2 * ("causal" in gates) + 2 * ("checkpoint" in gates)
        expected_train_meta = {
            "benchmark_complete": False,
            "dataset": "deterministic synthetic byte-token split",
            "execution_optimizer": "adamw",
            "training_steps": steps,
            "training_tokens": steps * cfg.seq_len,
            "validation_forward_passes": validation_forwards,
        }
        is_plugin_pkg = package is not None and set(package["files"]) != {"architecture.json"}
        if not is_plugin_pkg:
            # Trusted builtin / pure-architecture config: controller computes exact audit & charge.
            expected_orig = self._config(arguments)
            if package is not None:
                arch_raw = json.loads(package["files"]["architecture.json"], parse_constant=_reject_json_constant)
                if arch_raw != expected_orig.to_dict():
                    return "preflight_tampering_detected", None, None
            expected_cfg, expected_cal = self._calibrate(expected_orig)
            if raw_cfg != expected_cfg.to_dict() or not expected_cal.get("matched"):
                return "preflight_tampering_detected", None, None
            cost_audit = expected_cal["audit"]
            audit_record = build_run_audit(
                expected_cfg,
                self.protocol,
                cost_audit,
                expected_train_meta,
            )
            worker_audit = prepared.get("audit")
            if not isinstance(worker_audit, dict):
                return "preflight_tampering_detected", None, None
            if (
                worker_audit.get("config_fingerprint") != expected_cfg.fingerprint
                or worker_audit.get("protocol_fingerprint") != self.protocol.fingerprint
            ):
                return "preflight_tampering_detected", None, None
            worker_cost = worker_audit.get("cost_audit")
            if not isinstance(worker_cost, dict) or _stable_cost_audit(worker_cost) != _stable_cost_audit(cost_audit):
                return "preflight_tampering_detected", None, None
        else:
            # Uploaded plugin: verify cost invariants against controller anchor without importing plugin in-process.
            worker_audit = prepared["audit"]
            if not isinstance(worker_audit, dict) or not isinstance(worker_audit.get("cost_audit"), dict):
                return "preflight_tampering_detected", None, None
            if (
                worker_audit.get("schema") != "lmhub-audit-v1"
                or worker_audit.get("schema_version") != "lmhub-audit-v1"
                or worker_audit.get("config_fingerprint") != cfg.fingerprint
                or worker_audit.get("protocol_fingerprint") != self.protocol.fingerprint
                or worker_audit.get("config") != raw_cfg
                or worker_audit.get("protocol") != json.loads(json.dumps(asdict(self.protocol), allow_nan=False))
                or worker_audit.get("metrics") != expected_train_meta
            ):
                return "preflight_tampering_detected", None, None
            cost_audit = worker_audit["cost_audit"]
            cal_audit = calibration.get("audit")
            if not isinstance(cal_audit, dict) or _stable_cost_audit(cost_audit) != _stable_cost_audit(cal_audit):
                return "preflight_tampering_detected", None, None
            if (
                cost_audit.get("config_fingerprint") != cfg.fingerprint
                or cost_audit.get("batch_size") != 1
                or cost_audit.get("seq_len") != self.protocol.seq_len
                or cost_audit.get("optimizer_step_tokens") != self.protocol.global_batch_tokens
                or cost_audit.get("zero_real_weight_allocation") is not True
                or cost_audit.get("unknown_ops") != {}
            ):
                return "preflight_tampering_detected", None, None
            anchor_cost = self._anchor_cost(cfg)
            cal_flops = cost_audit.get("calibration_flops_per_token")
            if isinstance(cal_flops, bool) or not isinstance(cal_flops, (int, float)) or not math.isfinite(cal_flops) or cal_flops <= 0:
                return "preflight_tampering_detected", None, None
            tol = min(0.01, self.protocol.preflight_flops_tol)
            if abs(float(cal_flops) / anchor_cost - 1.0) > tol:
                return "preflight_tampering_detected", None, None
            audit_record = _clean(worker_audit, _host_identities())
            try:
                json.dumps(audit_record, allow_nan=False)
            except (TypeError, ValueError):
                return "preflight_tampering_detected", None, None

        fwd = cost_audit.get("forward_flops")
        bwd = cost_audit.get("backward_flops")
        opt_map = cost_audit.get("optimizer_flops_by_name")
        opt_key = OPTIMIZER_COST_KEYS.get(self.protocol.optimizer)
        opt_flops = opt_map.get(opt_key) if (isinstance(opt_map, dict) and opt_key) else None
        adamw_flops = opt_map.get("adamw") if isinstance(opt_map, dict) else None
        for val in (fwd, bwd, opt_flops, adamw_flops):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                return "preflight_tampering_detected", None, None

        seq_len = self.protocol.seq_len
        step_tokens = self.protocol.global_batch_tokens
        expected_mode = "algorithmic" if cfg.ffn in ("moe", "latent_moe") or cfg.loop_mode == "foil" else "executed"
        if cost_audit.get("cost_basis") != expected_mode or calibration.get("cost_basis") != expected_mode:
            return "preflight_tampering_detected", None, None
        exec_total = float(fwd + bwd) + float(opt_flops) * float(seq_len) / float(step_tokens)
        exec_per_tok = exec_total / float(seq_len)
        reported_exec_map = cost_audit.get("flops_per_token_by_optimizer")
        reported_exec = reported_exec_map.get(opt_key) if isinstance(reported_exec_map, dict) else None
        if isinstance(reported_exec, bool) or not isinstance(reported_exec, (int, float)) or not math.isfinite(reported_exec) or reported_exec <= 0:
            return "preflight_tampering_detected", None, None
        if self.protocol.optimizer == "muon_clip":
            if float(reported_exec) < exec_per_tok * (1.0 - 1e-6) or float(reported_exec) > exec_per_tok * 1.15:
                return "preflight_tampering_detected", None, None
        elif abs(float(reported_exec) - exec_per_tok) / max(1e-12, exec_per_tok) > 1e-6:
            return "preflight_tampering_detected", None, None

        cal_flops_val = float(cost_audit["calibration_flops_per_token"])
        if expected_mode == "executed":
            if abs(cal_flops_val - float(reported_exec)) / max(1e-12, float(reported_exec)) > 1e-6:
                return "preflight_tampering_detected", None, None
            if self.protocol.optimizer != "muon_clip" and abs(cal_flops_val - exec_per_tok) / max(1e-12, exec_per_tok) > 1e-6:
                return "preflight_tampering_detected", None, None
        else:
            discount = cost_audit.get("sparse_discount_ratio")
            if isinstance(discount, bool) or not isinstance(discount, (int, float)) or not math.isfinite(discount) or not 0.0 <= float(discount) <= 1.0:
                return "preflight_tampering_detected", None, None
            alg_per_tok = ((float(fwd + bwd) * (1.0 - float(discount))) + float(opt_flops) * float(seq_len) / float(step_tokens)) / float(seq_len)
            if self.protocol.optimizer == "muon_clip":
                monitor_per_tok = float(reported_exec) - exec_per_tok
                if abs(cal_flops_val - (alg_per_tok + monitor_per_tok)) / max(1e-12, alg_per_tok + monitor_per_tok) > 1e-5:
                    return "preflight_tampering_detected", None, None
            elif abs(cal_flops_val - alg_per_tok) / max(1e-12, alg_per_tok) > 1e-5:
                return "preflight_tampering_detected", None, None

        fwd_per_tok = cost_audit.get("forward_flops_per_token")
        bwd_per_tok = cost_audit.get("backward_flops_per_token")
        if (
            isinstance(fwd_per_tok, bool) or not isinstance(fwd_per_tok, (int, float)) or not math.isfinite(fwd_per_tok)
            or abs(float(fwd_per_tok) - fwd / seq_len) / max(1e-12, fwd / seq_len) > 1e-6
            or isinstance(bwd_per_tok, bool) or not isinstance(bwd_per_tok, (int, float)) or not math.isfinite(bwd_per_tok)
            or abs(float(bwd_per_tok) - bwd / seq_len) / max(1e-12, bwd / seq_len) > 1e-6
            or cost_audit.get("optimizer_flops") != opt_flops
            or cost_audit.get("theory_flops") != fwd + bwd + opt_flops
        ):
            return "preflight_tampering_detected", None, None

        controller_charge = steps * (fwd + bwd + adamw_flops) + validation_forwards * fwd
        if type(prepared.get("charged_flops")) is not int or prepared.get("charged_flops") != controller_charge:
            return "preflight_tampering_detected", None, None
        return None, calibration, {"charge": controller_charge, "audit": audit_record, "config": raw_cfg}

    def _submit(self, config, arguments):
        from lmhub.models.registry import PRESETS
        from .worker import ALL_GATES, GATES
        gates = arguments.get("validate_gates", list(GATES))
        if any(not isinstance(g, str) or g not in ALL_GATES for g in gates):
            raise ValueError("unknown validation gate")
        steps = arguments.get("steps", 2)
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 8:
            raise ValueError("steps must be an integer in [1, 8]")
        files = arguments.get("files")
        package = package_candidate(files) if files is not None else None
        if package:
            names = set(package["files"])
            if names != {"architecture.json"}:
                parts = [Path(n).parts for n in names]
                roots = {p[1] for p in parts if len(p) >= 3 and p[0] == "plugin"}
                if len(roots) != 1 or any(len(p) < 3 or p[0] != "plugin" for p in parts):
                    raise ValueError("expected architecture.json or one plugin package")
                name = next(iter(roots))
                if not {f"plugin/{name}/method.json", f"plugin/{name}/__init__.py"} <= names:
                    raise ValueError("plugin declaration and implementation required")
                if arguments.get("preset", name) != name:
                    raise ValueError("package and requested preset differ")
                arguments = dict(arguments, preset=name)
        preset_name = arguments.get("preset", "dense_gqa")
        has_external_method_paths = bool(os.environ.get("LMHUB_METHOD_PATHS", "").strip())
        is_trusted_builtin = (
            package is None
            and not has_external_method_paths
            and preset_name in PRESETS
        )
        if not is_trusted_builtin and self.sandbox.mode not in ("bwrap", "docker") and not self.allow_unisolated:
            raise RuntimeError(
                "isolated_sandbox_required: untrusted candidate execution requires 'bwrap' or 'docker' isolation "
                "(pass allow_unisolated=True or set LMHUB_ALLOW_UNISOLATED=1 for trusted local dev/tests)"
            )
        if is_trusted_builtin:
            self._config(arguments)
        with self._worker_lock, tempfile.TemporaryDirectory(prefix="lmhub-candidate-") as directory:
            work = Path(directory)
            if package:
                for name, content in package["files"].items():
                    target = work / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
            request = {"arguments": {k: v for k, v in arguments.items() if k != "files"},
                       "protocol": asdict(self.protocol)}
            (work / "request.json").write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
            source_root = str(Path(__file__).resolve().parents[2])
            if self.sandbox.mode == "docker":
                py_exe = self.sandbox.container_python
                script = "import lmhub.gym.server as _s;_s._IN_WORKER_SUBPROCESS=True;from lmhub.gym.worker import main;main(sys.argv[1])"
                env = {"LMHUB_METHOD_PATHS": "/workspace/plugin"}
                readonly_paths: list[str] = []
            else:
                py_exe = sys.executable
                script = ("import sys;sys.path.insert(0," + repr(source_root) + ");"
                          "import lmhub.gym.server as _s;_s._IN_WORKER_SUBPROCESS=True;"
                          "from lmhub.gym.worker import main;main(sys.argv[1])")
                env = {"LMHUB_METHOD_PATHS": str(work / "plugin")}
                readonly_paths = [str(Path(source_root) / "lmhub")]

            def launch(stage):
                return self.sandbox.run_bounded(
                    [py_exe, "-I", "-c", script, stage], arguments.get("timeout_s", 30),
                    workdir=directory, environment=env, readonly_paths=readonly_paths)

            result = launch("prepare")
            if not result["ok"]:
                return {"status": "rejected", "reason": "candidate_preflight_failed"}
            try:
                prepared = json.loads(
                    (work / "prepared.json").read_text(encoding="utf-8"),
                    parse_constant=_reject_json_constant,
                )
            except (OSError, ValueError):
                return {"status": "rejected", "reason": "candidate_preflight_failed"}
            err_reason, cal_info, verified = self._verify_prepared_and_compute_charge(
                prepared, arguments, package, steps, list(gates)
            )
            if err_reason is not None or verified is None:
                resp: dict[str, Any] = {"status": "rejected", "reason": err_reason or "candidate_preflight_failed"}
                if cal_info is not None:
                    resp["calibration"] = cal_info
                return resp
            if package is None:
                package = package_candidate({"architecture.json": json.dumps(verified["config"], sort_keys=True)})
            charge = verified["charge"]
            reservation = self.ledger.reserve(charge)
            run_id = reservation["run_id"]
            if reservation["status"] == "rejected":
                return {"run_id": run_id, "status": "rejected", "reason": "budget_exhausted"}
            result_path = work / "result.json"
            if result_path.exists():
                result_path.unlink()
            try:
                result = launch("train")
                metrics = None
                check_status = result["status"]
                if result["ok"]:
                    try:
                        raw_metrics = json.loads(
                            result_path.read_text(encoding="utf-8"),
                            parse_constant=_reject_json_constant,
                        )
                    except (OSError, ValueError):
                        raw_metrics = None
                    metrics = self._validate_and_sanitize_metrics(
                        raw_metrics,
                        steps=steps,
                        seq_len=verified["config"]["seq_len"],
                        gates=list(gates),
                    )
                    if metrics is None:
                        check_status = "invalid_result"
                status = "completed" if (result["ok"] and metrics is not None) else "failed"
                payload = {"schema": "lmhub-gym-evidence-v1", "run_id": run_id, "status": status,
                           "candidate_sha256": package["sha256"], "charged_flops": charge,
                           "accounting": "audited training and validation operation costs; failed workers charged their reservation",
                           "audit": verified["audit"], "metrics": metrics, "check_status": check_status}
                signed = sign_evidence(payload, self.secret_key)
                self.ledger.settle(run_id, charge, status, signed)
                return {"run_id": run_id, "status": status, "evidence": signed}
            except BaseException:
                self.ledger.settle(run_id, charge, "failed")
                raise

    def handle_mcp_request(self, req):
        if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}}
        notification = "id" not in req
        response = {"jsonrpc": "2.0", "id": req.get("id")}
        try:
            method = req["method"]
            params = req.get("params", {})
            if not isinstance(params, dict):
                raise ValueError("invalid params")
            if method == "initialize":
                result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                          "serverInfo": {"name": "lmhub-gym", "version": "1"}}
            elif method == "tools/list":
                result = {"tools": self.list_mcp_tools()}
            elif method == "tools/call":
                if "arguments" in params:
                    call_args = params["arguments"]
                    if not isinstance(call_args, dict):
                        raise ValueError("invalid tool arguments")
                else:
                    call_args = {}
                value = self.call(params.get("name"), call_args)
                result = {"content": [{"type": "text", "text": json.dumps(value, allow_nan=False)}],
                          "structuredContent": value, "isError": False}
            elif method == "ping" or method.startswith("notifications/"):
                result = {}
            else:
                response["error"] = {"code": -32601, "message": "Method not found"}
                return None if notification else response
            response["result"] = result
        except (ValueError, TypeError, KeyError):
            response["error"] = {"code": -32602, "message": "Invalid tool arguments or candidate"}
        except Exception:
            response["error"] = {"code": -32603, "message": "Tool execution failed"}
        return None if notification else response

    def serve_stdio(self, input_stream=None, output_stream=None, *, max_line_bytes: int = 2_097_152):
        source, target = input_stream or sys.stdin, output_stream or sys.stdout
        has_readline = hasattr(source, "readline")
        while True:
            if has_readline:
                line = source.readline(max_line_bytes + 1)
                if not line:
                    break
                if len(line) > max_line_bytes and not line.endswith("\n"):
                    while True:
                        chunk = source.readline(65536)
                        if not chunk or chunk.endswith("\n"):
                            break
                    response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Request line too large"}}
                    target.write(json.dumps(response, allow_nan=False) + "\n")
                    target.flush()
                    continue
            else:
                try:
                    line = next(source)
                except StopIteration:
                    break
            if isinstance(line, bytes):
                if len(line) > max_line_bytes:
                    response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Request line too large"}}
                    target.write(json.dumps(response, allow_nan=False) + "\n")
                    target.flush()
                    continue
                try:
                    line = line.decode("utf-8")
                except UnicodeDecodeError:
                    response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                    target.write(json.dumps(response, allow_nan=False) + "\n")
                    target.flush()
                    continue
            elif len(line.encode("utf-8")) > max_line_bytes:
                response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Request line too large"}}
                target.write(json.dumps(response, allow_nan=False) + "\n")
                target.flush()
                continue
            if not line.strip():
                continue
            try:
                response = self.handle_mcp_request(json.loads(line, parse_constant=_reject_json_constant))
            except (ValueError, TypeError):
                response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            if response is not None:
                target.write(json.dumps(response, allow_nan=False) + "\n")
                target.flush()

    def start_http_server(
        self,
        host="127.0.0.1",
        port=0,
        *,
        auth_token: str | None = None,
        require_auth: bool | str | None = None,
        header_timeout_s: float = 10.0,
    ):
        """Start a loopback-only service; caller may shutdown/server_close its handle."""
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("unauthenticated local service requires loopback")
        if isinstance(header_timeout_s, bool) or not isinstance(header_timeout_s, (int, float)) or not math.isfinite(header_timeout_s) or header_timeout_s <= 0:
            raise ValueError("header_timeout_s must be a positive finite number")
        if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
            raise ValueError("auth_token must be a nonempty string")
        active_token = auth_token if auth_token is not None else self.auth_token
        if require_auth is None:
            auth_policy = "all" if auth_token is not None else "mutating"
        elif require_auth is True:
            auth_policy = "all"
        elif require_auth is False:
            auth_policy = "none"
        elif require_auth in ("all", "mutating", "none"):
            auth_policy = require_auth
        else:
            raise ValueError("require_auth must be bool, 'all', 'mutating', or 'none'")
        controller = self
        timeout_val = float(header_timeout_s)

        class _HttpSecurityError(Exception):
            def __init__(self, status_code: int, payload: bytes, extra_headers: dict[str, str] | None = None):
                self.status_code = status_code
                self.payload = payload
                self.extra_headers = extra_headers or {}

        class Handler(BaseHTTPRequestHandler):
            timeout = timeout_val
            server_version = "lmhub-gym"
            sys_version = ""

            def version_string(self):
                return "lmhub-gym"

            def log_message(self, format, *args):
                pass

            def send_response(self, code, message=None):
                self.send_response_only(code, message)
                self.send_header("Date", self.date_time_string())

            def send_error(self, code, message=None, explain=None):
                send_body = getattr(self, "command", None) != "HEAD"
                if code == 501:
                    self._write_json_bytes(
                        405,
                        b'{"error":"method_not_allowed"}',
                        {"Allow": "POST"},
                        send_body=send_body,
                    )
                else:
                    self._write_json_bytes(
                        code,
                        json.dumps({"error": "bad_request"}).encode(),
                        send_body=send_body,
                    )

            def setup(self):
                if getattr(self, "request", None) is not None and hasattr(self.request, "settimeout"):
                    self.request.settimeout(timeout_val)
                super().setup()

            def _write_json_bytes(
                self,
                code: int,
                data: bytes,
                extra_headers: dict[str, str] | None = None,
                *,
                send_body: bool = True,
            ) -> None:
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    if extra_headers:
                        for k, v in extra_headers.items():
                            self.send_header(k, v)
                    self.end_headers()
                    if send_body and data:
                        self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _validate_host_header(self) -> None:
                host_hdr = _get_header(self.headers, "Host")
                if host_hdr is not None:
                    if not _is_valid_loopback_host(host_hdr):
                        raise _HttpSecurityError(403, b'{"error":"invalid_host"}')
                elif getattr(self, "request_version", None) == "HTTP/1.1":
                    raise _HttpSecurityError(400, b'{"error":"missing_host"}')

            def _validate_host_and_content_type(self) -> None:
                self._validate_host_header()
                ct_hdr = _get_header(self.headers, "Content-Type")
                if ct_hdr is not None:
                    media_type = ct_hdr.split(";", 1)[0].strip().lower()
                    if media_type != "application/json":
                        raise _HttpSecurityError(415, b'{"error":"unsupported_media_type"}')
                elif getattr(self, "request_version", None) is not None or getattr(self, "server", None) is not None:
                    raise _HttpSecurityError(415, b'{"error":"unsupported_media_type"}')

            def _check_bearer_auth(self, *, required: bool) -> None:
                auth_hdr = _get_header(self.headers, "Authorization")
                if auth_hdr is None:
                    if required:
                        raise _HttpSecurityError(401, b'{"error":"unauthorized"}', {"WWW-Authenticate": "Bearer"})
                    return
                scheme, _, token = auth_hdr.partition(" ")
                if scheme.lower() != "bearer" or not token or not hmac.compare_digest(token.strip(), active_token):
                    raise _HttpSecurityError(401, b'{"error":"unauthorized"}', {"WWW-Authenticate": "Bearer"})

            def _method_not_allowed(self, *, send_body: bool = True) -> None:
                if getattr(self, "connection", None) is not None and hasattr(self.connection, "settimeout"):
                    self.connection.settimeout(timeout_val)
                try:
                    self._validate_host_header()
                    self._check_bearer_auth(required=auth_policy != "none")
                    self._write_json_bytes(
                        405,
                        b'{"error":"method_not_allowed"}',
                        {"Allow": "POST"},
                        send_body=send_body,
                    )
                except _HttpSecurityError as sec:
                    self._write_json_bytes(sec.status_code, sec.payload, sec.extra_headers, send_body=send_body)

            def do_GET(self):
                self._method_not_allowed(send_body=True)

            def do_HEAD(self):
                self._method_not_allowed(send_body=False)

            def do_PUT(self):
                self._method_not_allowed(send_body=True)

            def do_DELETE(self):
                self._method_not_allowed(send_body=True)

            def do_PATCH(self):
                self._method_not_allowed(send_body=True)

            def do_OPTIONS(self):
                self._method_not_allowed(send_body=True)

            def do_POST(self):
                self.connection.settimeout(timeout_val)
                code, result, extra_headers = 200, None, None
                try:
                    self._validate_host_and_content_type()
                    if self.path != "/v1/call":
                        self._check_bearer_auth(required=auth_policy == "all")
                        code, result = 404, {"error": "not_found"}
                    else:
                        if auth_policy == "all":
                            self._check_bearer_auth(required=True)
                        size = int(_get_header(self.headers, "Content-Length") or "0")
                        if not 0 < size <= 2_097_152 or _get_header(self.headers, "Transfer-Encoding"):
                            raise ValueError("invalid body size")
                        body = json.loads(self.rfile.read(size), parse_constant=_reject_json_constant)
                        if not isinstance(body, dict) or set(body) - {"name", "arguments"}:
                            raise ValueError("invalid request")
                        tool_name = body.get("name")
                        if "arguments" in body:
                            call_args = body["arguments"]
                            if not isinstance(call_args, dict):
                                raise ValueError("invalid arguments")
                        else:
                            call_args = {}
                        is_protected = (auth_policy == "all") or (
                            auth_policy == "mutating" and (
                                tool_name in {"submit_candidate_run", "verify_evidence", "list_runs"}
                                or (
                                    tool_name == "compare_against_noise_floor"
                                    and (
                                        call_args.get("candidate_run_ids") is not None
                                        or call_args.get("baseline_run_ids") is not None
                                    )
                                )
                            )
                        )
                        self._check_bearer_auth(required=is_protected)
                        result = controller.call(tool_name, call_args)
                    data = json.dumps(result, allow_nan=False).encode()
                except _HttpSecurityError as sec:
                    code, data, extra_headers = sec.status_code, sec.payload, sec.extra_headers
                except (ValueError, TypeError, KeyError):
                    code, data = 400, b'{"error":"invalid_request_or_candidate"}'
                except Exception:
                    code, data = 500, b'{"error":"execution_failed"}'
                self._write_json_bytes(code, data, extra_headers)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            timeout = timeout_val

        if host == "::1":
            import socket
            Server.address_family = socket.AF_INET6
        server = Server((host, port), Handler)
        server.auth_token = active_token
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._servers.append((server, thread))
        return server

    def close(self):
        for server, thread in self._servers:
            server.shutdown()
            server.server_close()
            thread.join()
        self._servers.clear()
        with self._worker_lock:
            self.ledger.close()
