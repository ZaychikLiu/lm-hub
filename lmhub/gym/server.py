"""One dispatch surface for local JSON-RPC/MCP and HTTP research clients.

Candidate code executes only in bounded child processes. Synthetic checks are
research evidence, never benchmark admission or large-scale quality claims.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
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

from .ledger import BudgetLedger
from .packaging import package_candidate, sign_evidence, verify_evidence
from .sandbox import ExecutionSandbox


def _schema(properties=None, required=()):
    return {"type": "object", "properties": properties or {},
            "required": list(required), "additionalProperties": False}


_CANDIDATE = {"preset": {"type": "string"}, "config": {"type": "object"}}
_TOOLS = [
    {"name": "list_methods", "description": "List registered LM Hub architectures.", "inputSchema": _schema()},
    {"name": "audit_candidate", "description": "Static cost audit of a frozen configuration.", "inputSchema": _schema(_CANDIDATE)},
    {"name": "calibrate_candidate", "description": "Cost-only calibration to dense_gqa within 1%.", "inputSchema": _schema(_CANDIDATE)},
    {"name": "submit_candidate_run", "description": "Calibrate, train 1–8 synthetic steps, evaluate held-out BPB and validation gates; sign and settle evidence.",
     "inputSchema": _schema({**_CANDIDATE, "files": {"type": "object"}, "timeout_s": {"type": "number", "minimum": 0.01, "maximum": 300}, "steps": {"type": "integer", "minimum": 1, "maximum": 8}, "validate_gates": {"type": "array"}})},
    {"name": "get_budget", "description": "Read shared campaign accounting.", "inputSchema": _schema()},
    {"name": "list_runs", "description": "List recorded runs in the campaign ledger.",
     "inputSchema": _schema({"status": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 1000}})},
    {"name": "compare_against_noise_floor", "description": "Compare candidate scores or run IDs against baseline noise floor.",
     "inputSchema": _schema({
         "candidate_scores": {"type": "array"},
         "baseline_scores": {"type": "array"},
         "candidate_run_ids": {"type": "array"},
         "baseline_run_ids": {"type": "array"},
         "lower_is_better": {"type": "boolean"},
         "z_threshold": {"type": "number", "minimum": 0.0},
     })},
    {"name": "verify_evidence", "description": "Authenticate an evidence bundle.", "inputSchema": _schema({"signed_bundle": {"type": "object"}}, ("signed_bundle",))},
]


def _coerce_scores(values: Sequence[float] | float, name: str) -> list[float]:
    seq = [values] if isinstance(values, (int, float)) and not isinstance(values, bool) else list(values)
    if not seq:
        raise ValueError(f"{name} must be nonempty")
    out: list[float] = []
    for item in seq:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"{name} entries must be finite numbers")
        out.append(float(item))
    return out


def compare_against_noise_floor(
    candidate_scores: Sequence[float] | float,
    baseline_scores: Sequence[float] | float,
    *,
    lower_is_better: bool = True,
    z_threshold: float = 2.0,
) -> dict[str, Any]:
    """Evaluate whether candidate scores clear the multi-seed baseline noise floor."""
    if isinstance(z_threshold, bool) or not math.isfinite(z_threshold) or z_threshold < 0:
        raise ValueError("z_threshold must be finite and nonnegative")
    if not isinstance(lower_is_better, bool):
        raise ValueError("lower_is_better must be a boolean")
    cand = _coerce_scores(candidate_scores, "candidate_scores")
    base = _coerce_scores(baseline_scores, "baseline_scores")

    base_mean = sum(base) / len(base)
    cand_mean = sum(cand) / len(cand)
    base_var = sum((x - base_mean) ** 2 for x in base) / (len(base) - 1) if len(base) >= 2 else 0.0
    cand_var = sum((x - cand_mean) ** 2 for x in cand) / (len(cand) - 1) if len(cand) >= 2 else 0.0
    base_std = math.sqrt(base_var)
    cand_std = math.sqrt(cand_var)
    if len(base) >= 2 and len(cand) >= 2:
        standard_error = math.sqrt(base_var / len(base) + cand_var / len(cand))
    else:
        standard_error = base_std

    improvement = (base_mean - cand_mean) if lower_is_better else (cand_mean - base_mean)
    if standard_error > 0:
        z_score = improvement / standard_error
    elif improvement == 0.0:
        z_score = 0.0
    else:
        z_score = 1e9 if improvement > 0 else -1e9

    clears = bool(improvement > 0 and (z_score > z_threshold if standard_error > 0 else len(base) >= 2))
    if clears:
        verdict = "significant_improvement"
    elif improvement < 0 and abs(z_score) > z_threshold and (standard_error > 0 or len(base) >= 2):
        verdict = "regression"
    else:
        verdict = "within_noise"

    rel_pct = (100.0 * improvement / abs(base_mean)) if base_mean != 0.0 else 0.0
    return {
        "candidate_mean": cand_mean,
        "candidate_std": cand_std,
        "candidate_count": len(cand),
        "baseline_mean": base_mean,
        "baseline_std": base_std,
        "baseline_count": len(base),
        "noise_floor": base_std,
        "standard_error": standard_error,
        "improvement": improvement,
        "relative_improvement_pct": rel_pct,
        "z_score": z_score,
        "z_threshold": float(z_threshold),
        "lower_is_better": lower_is_better,
        "clears_noise_floor": clears,
        "verdict": verdict,
    }


class GymController:
    def __init__(self, ledger=None, *, db_path=":memory:", total_flops=10**12,
                 max_runs=100, secret_key=None, sandbox=None, protocol=None):
        from lmhub.protocol.spec import PROTOCOLS
        self.ledger = ledger if ledger is not None else BudgetLedger(db_path, total_flops, max_runs)
        self.secret_key = secret_key if secret_key is not None else secrets.token_hex(32)
        if not isinstance(self.secret_key, str) or not self.secret_key:
            raise ValueError("secret_key must be a nonempty string")
        self.sandbox = sandbox if sandbox is not None else ExecutionSandbox("subprocess_rlimit")
        self.protocol = protocol if protocol is not None else PROTOCOLS["local-micro-v1"]
        self._worker_lock = threading.Lock()
        self._servers = []

    def list_mcp_tools(self):
        return copy.deepcopy(_TOOLS)

    def _config(self, arguments):
        from lmhub.models.registry import get_preset
        overrides = arguments.get("config", {})
        if any(k in overrides for k in ("name", "description")):
            raise ValueError("identity overrides are not supported")
        config = get_preset(arguments.get("preset", "dense_gqa"), **overrides)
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
        return config

    def _calibrate(self, config):
        from lmhub.models.registry import get_preset
        from lmhub.protocol.compute import audit_model_cost
        from lmhub.protocol.calibrate import calibrate_to_anchor
        anchor = get_preset("dense_gqa", seq_len=self.protocol.seq_len,
                            vocab_size=self.protocol.vocab_size, precision_sim=self.protocol.precision,
                            d_model=config.d_model, n_layers=config.n_layers,
                            n_heads=config.n_heads, n_kv_heads=config.n_kv_heads,
                            head_dim=config.head_dim, d_ff=max(16, int(config.d_model * 2.75)))
        anchor_audit = audit_model_cost(anchor, optimizer_step_tokens=self.protocol.global_batch_tokens)
        opt = self.protocol.optimizer
        from lmhub.protocol.compute import OPTIMIZER_COST_KEYS
        key = OPTIMIZER_COST_KEYS[opt]
        mode = "algorithmic" if config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil" else "executed"
        cost_key = "algorithmic_flops_per_token_by_optimizer" if mode == "algorithmic" else "flops_per_token_by_optimizer"
        target = anchor_audit[cost_key][key]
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
                if bpb is None:
                    raise ValueError(f"Run {rid} has no recorded dev_bpb metric")
                vals.append(float(bpb))
            return vals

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

    @staticmethod
    def _validate(args, schema):
        if not isinstance(args, dict) or set(args) - set(schema["properties"]) or set(schema["required"]) - set(args):
            raise ValueError("invalid tool arguments")
        types = {"object": dict, "string": str, "number": (int, float), "integer": int, "array": list, "boolean": bool}
        for key, value in args.items():
            rule = schema["properties"][key]
            if not isinstance(value, types[rule["type"]]) or (rule["type"] in {"number", "integer"} and isinstance(value, bool)):
                raise ValueError("invalid argument type")
            if rule["type"] in {"number", "integer"} and (not math.isfinite(value) or value < rule.get("minimum", -math.inf) or value > rule.get("maximum", math.inf)):
                raise ValueError("argument outside bounds")

    def _submit(self, config, arguments):
        from .worker import ALL_GATES, GATES
        gates = arguments.get("validate_gates", list(GATES))
        if any(not isinstance(g, str) or g not in ALL_GATES for g in gates):
            raise ValueError("unknown validation gate")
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
        with self._worker_lock, tempfile.TemporaryDirectory(prefix="lmhub-candidate-") as directory:
            work = Path(directory)
            if package:
                for name, content in package["files"].items():
                    target = work / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
            request = {"arguments": {k: v for k, v in arguments.items() if k != "files"},
                       "protocol": asdict(self.protocol)}
            (work / "request.json").write_text(json.dumps(request, allow_nan=False))
            source_root = str(Path(__file__).resolve().parents[2])
            script = ("import sys;sys.path.insert(0," + repr(source_root) + ");"
                      "from lmhub.gym.worker import main;main(sys.argv[1])")
            env = {"LMHUB_METHOD_PATHS": str(work / "plugin")}
            def launch(stage):
                return self.sandbox.run_bounded(
                    [sys.executable, "-I", "-c", script, stage], arguments.get("timeout_s", 30),
                    workdir=directory, environment=env, readonly_paths=[str(Path(source_root) / "lmhub")])
            result = launch("prepare")
            if not result["ok"]:
                return {"status": "rejected", "reason": "candidate_preflight_failed"}
            prepared = json.loads((work / "prepared.json").read_text())
            if not prepared["calibration"]["matched"]:
                return {"status": "rejected", "reason": "cost_calibration_failed",
                        "calibration": prepared["calibration"]}
            if package is None:
                package = package_candidate({"architecture.json": json.dumps(prepared["config"], sort_keys=True)})
            charge = prepared["charged_flops"]
            reservation = self.ledger.reserve(charge)
            run_id = reservation["run_id"]
            if reservation["status"] == "rejected":
                return {"run_id": run_id, "status": "rejected", "reason": "budget_exhausted"}
            try:
                result = launch("train")
                metrics = json.loads((work / "result.json").read_text()) if result["ok"] else None
                status = "completed" if result["ok"] else "failed"
                payload = {"schema": "lmhub-gym-evidence-v1", "run_id": run_id, "status": status,
                           "candidate_sha256": package["sha256"], "charged_flops": charge,
                           "accounting": "audited training and validation operation costs; failed workers charged their reservation",
                           "audit": prepared["audit"], "metrics": metrics, "check_status": result["status"]}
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
                value = self.call(params.get("name"), params.get("arguments", {}))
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

    def serve_stdio(self, input_stream=None, output_stream=None):
        source, target = input_stream or sys.stdin, output_stream or sys.stdout
        for line in source:
            try:
                response = self.handle_mcp_request(json.loads(line))
            except (ValueError, TypeError):
                response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            if response is not None:
                target.write(json.dumps(response, allow_nan=False) + "\n")
                target.flush()

    def start_http_server(self, host="127.0.0.1", port=0):
        """Start a loopback-only service; caller may shutdown/server_close its handle."""
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("unauthenticated local service requires loopback")
        controller = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                self.connection.settimeout(10)
                code, result = 200, None
                try:
                    if self.path != "/v1/call":
                        code, result = 404, {"error": "not_found"}
                    else:
                        size = int(self.headers.get("Content-Length", "0"))
                        if not 0 < size <= 2_097_152 or self.headers.get("Transfer-Encoding"):
                            raise ValueError("invalid body size")
                        body = json.loads(self.rfile.read(size))
                        if not isinstance(body, dict) or set(body) - {"name", "arguments"}:
                            raise ValueError("invalid request")
                        result = controller.call(body.get("name"), body.get("arguments", {}))
                    data = json.dumps(result, allow_nan=False).encode()
                except (ValueError, TypeError, KeyError):
                    code, data = 400, b'{"error":"invalid_request_or_candidate"}'
                except Exception:
                    code, data = 500, b'{"error":"execution_failed"}'
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        if host == "::1":
            import socket
            Server.address_family = socket.AF_INET6
        server = Server((host, port), Handler)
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
