"""Bounded gym execution, receipts, external metadata, and isolation contracts."""
from dataclasses import replace
import json
import math
import sys

import pytest

from lmhub.gym import ExecutionSandbox, GymController
from lmhub.protocol.spec import PROTOCOLS

SMALL = dict(d_model=32, n_heads=2, n_kv_heads=1, head_dim=16, n_layers=1, d_ff=88)


def plugin_files():
    return {"plugin/gym_fixture/method.json": json.dumps({"name": "gym_fixture", "family": "baseline", "description": "Synthetic fixture", "options": {}}),
            "plugin/gym_fixture/__init__.py": "config_overrides = {}\n"}


@pytest.mark.parametrize("optimizer", ["adamw", "muon_hybrid", "cautious_adamw", "soap_hybrid"])
def test_registered_optimizer_calibration(optimizer):
    c = GymController(protocol=replace(PROTOCOLS["local-micro-v1"], optimizer=optimizer))
    try:
        audit = c.call("audit_candidate", {"config": SMALL})
        assert audit["audit"]["config_fingerprint"] == audit["config_fingerprint"]
        calibrated = c.call("calibrate_candidate", {"config": SMALL})
        assert calibrated["calibration"]["matched"]
        assert calibrated["calibration"]["rel_error"] <= .01
    finally:
        c.close()


def test_external_metadata_is_manifest_only(tmp_path, monkeypatch):
    directory = tmp_path / "gym_fixture"
    directory.mkdir()
    files = plugin_files()
    (directory / "method.json").write_text(files["plugin/gym_fixture/method.json"])
    (directory / "__init__.py").write_text("raise RuntimeError('must not import metadata')\n")
    monkeypatch.setenv("LMHUB_METHOD_PATHS", str(tmp_path))
    c = GymController()
    try:
        methods = c.call("list_methods")["methods"]
        assert next(m for m in methods if m["name"] == "gym_fixture")["family"] == "baseline"
        assert all("path" not in m for m in methods)
    finally:
        c.close()


@pytest.mark.parametrize("uploaded", [False, True])
def test_multistep_signed_receipt_exact_settlement(uploaded, monkeypatch):
    monkeypatch.delenv("LMHUB_ALLOW_UNISOLATED", raising=False)
    args = {"config": SMALL, "steps": 3}
    if uploaded:
        args.update(files=plugin_files(), preset="gym_fixture")
        fail_closed = GymController(
            total_flops=10**14,
            secret_key="test-receipt-key",
            sandbox=ExecutionSandbox("subprocess_rlimit"),
            allow_unisolated=False,
        )
        try:
            with pytest.raises(RuntimeError, match="isolated_sandbox_required"):
                fail_closed.call("submit_candidate_run", dict(args))
            assert fail_closed.call("get_budget")["used_runs"] == 0
        finally:
            fail_closed.close()

    c = GymController(total_flops=10**14, secret_key="test-receipt-key", allow_unisolated=uploaded)
    before_modules = set(sys.modules)
    try:
        result = c.call("submit_candidate_run", dict(args))
        assert result["status"] == "completed", result
        evidence = result["evidence"]
        assert c.call("verify_evidence", {"signed_bundle": evidence})["valid"]
        payload = evidence["payload"]
        metrics = payload["metrics"]
        assert metrics["steps"] == len(metrics["train_losses"]) == 3
        assert math.isfinite(metrics["dev_bpb"]) and metrics["dev_bpb"] > 0
        assert all(metrics["gates"].values())
        cost = payload["audit"]["cost_audit"]
        expected = 3 * (cost["forward_flops"] + cost["backward_flops"] + cost["optimizer_flops_by_name"]["adamw"]) + 5 * cost["forward_flops"]
        assert payload["charged_flops"] == expected == c.call("get_budget")["spent_flops"]
        assert c.call("get_budget")["reserved_flops"] == 0
        assert not any("gym_fixture" in n for n in set(sys.modules) - before_modules)
        evidence["payload"]["metrics"]["dev_bpb"] += 1
        assert not c.call("verify_evidence", {"signed_bundle": evidence})["valid"]
    finally:
        c.close()


@pytest.mark.parametrize("arguments", [{"steps": 0}, {"steps": 9}, {"steps": True}, {"steps": 1.5}, {"validate_gates": ["unknown"]}])
def test_invalid_run_bounds(arguments):
    c = GymController()
    try:
        with pytest.raises(ValueError):
            c.call("submit_candidate_run", arguments)
        assert c.call("get_budget")["used_runs"] == 0
    finally:
        c.close()


def test_ast_rejected_before_execution():
    c = GymController()
    files = plugin_files()
    files["plugin/gym_fixture/__init__.py"] = "import subprocess\n"
    try:
        with pytest.raises(ValueError):
            c.call("submit_candidate_run", {"files": files})
        assert c.call("get_budget")["used_runs"] == 0
    finally:
        c.close()


def test_sandbox_success_failure_timeout_and_environment():
    sandbox = ExecutionSandbox("subprocess_rlimit")
    assert sandbox.run_bounded([sys.executable, "-c", "pass"])["ok"]
    assert not sandbox.run_bounded([sys.executable, "-c", "raise SystemExit(3)"])["ok"]
    assert sandbox.run_bounded([sys.executable, "-c", "import time;time.sleep(5)"], .1)["status"] == "timeout"
    env = sandbox.build_spec([sys.executable, "-c", "pass"])["env"]
    assert env["OMP_NUM_THREADS"] == "1"
    assert "LMHUB_METHOD_PATHS" not in env


def test_bwrap_mounts_no_host_root(tmp_path, monkeypatch):
    import lmhub.gym.sandbox as module
    monkeypatch.setattr(module.sys, "platform", "linux")
    monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/bwrap")
    command = ExecutionSandbox("bwrap").build_spec([sys.executable, "-c", "pass"], workdir=str(tmp_path))["command"]
    assert not any(command[i:i+3] == ["--ro-bind", "/", "/"] for i in range(len(command)))
    assert "--unshare-all" in command
    assert ["--bind", str(tmp_path), str(tmp_path)] == command[command.index("--bind"):command.index("--bind")+3]
