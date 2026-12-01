"""Executed cost accounting, cost-only calibration, and portable provenance."""
from dataclasses import FrozenInstanceError, asdict, replace
import hashlib
import json
from pathlib import Path

import pytest
from torch._subclasses.fake_tensor import FakeTensor

from lmhub.models.config import LMConfig
from lmhub.protocol.audit import build_run_audit
from lmhub.protocol.calibrate import admit_config, calibrate_to_anchor
from lmhub.protocol.compute import audit_model_cost, clear_cost_audit_cache
from lmhub.protocol.fingerprint import ast_source_hash
from lmhub.protocol.spec import PROTOCOLS, Protocol


def tiny(**changes):
    return LMConfig(vocab_size=16, seq_len=3, d_model=8, n_heads=2,
                    n_kv_heads=1, head_dim=4, n_layers=1, d_ff=16,
                    moe_num_experts=2, moe_top_k=1, moe_expert_dim=8,
                    hc_streams=2, chunk_size=2).with_updates(**changes)


@pytest.mark.parametrize("name", sorted(PROTOCOLS))
def test_protocol_fingerprints(name):
    protocol = PROTOCOLS[name]
    canonical = json.dumps(asdict(protocol), sort_keys=True, separators=(",", ":"))
    assert protocol.fingerprint == hashlib.sha256(canonical.encode()).hexdigest()
    assert Protocol(**asdict(protocol)).fingerprint == protocol.fingerprint
    assert replace(protocol, seed=protocol.seed + 1).fingerprint != protocol.fingerprint
    with pytest.raises(FrozenInstanceError):
        protocol.seed = 0


@pytest.mark.parametrize("changes", [
    {}, {"mixer": "gdn", "pe": "nope"},
    {"mixer": "gdn", "pe": "nope", "n_layers": 2, "hybrid_global_every": 2},
    {"ffn": "moe"}, {"residual": "mhc"},
], ids=["dense", "linear", "hybrid", "moe", "residual"])
def test_fake_cost_audit_has_no_unknown_operations(changes, monkeypatch):
    import lmhub.models.registry as registry
    original = registry.build_model
    observed = []

    def build_fake(*args, **kwargs):
        model = original(*args, **kwargs)
        observed.extend(isinstance(p, FakeTensor) for p in model.parameters())
        return model

    monkeypatch.setattr(registry, "build_model", build_fake)
    clear_cost_audit_cache()
    config = tiny(**changes)
    audit = audit_model_cost(config)
    assert observed and all(observed)
    assert audit["zero_real_weight_allocation"] is True
    assert audit["unknown_ops"] == {}
    assert audit["forward_flops"] > 0 and audit["backward_flops"] > 0
    assert audit["theory_flops"] == sum(audit[k] for k in
                                           ("forward_flops", "backward_flops", "optimizer_flops"))
    assert audit["flops_per_token"] == audit["theory_flops"] / config.seq_len
    assert audit["weight_bytes"] == 4 * audit["params_total"]
    assert 0 < audit["params_active"] <= audit["params_total"]
    assert audit["config_fingerprint"] == config.fingerprint
    if config.mixer == "gdn":
        assert audit["fixed_state_bytes"] > 0
    if changes.get("hybrid_global_every") or config.mixer == "gqa":
        assert audit["kv_or_state_bytes_per_token"] > 0


@pytest.fixture(scope="module")
def dense_cost():
    return audit_model_cost(tiny())


def test_calibration_matches_real_anchor_and_reports_unreachable_budget(dense_cost):
    anchor = dense_cost["flops_per_token"]
    result, report = calibrate_to_anchor(tiny(d_ff=24), anchor,
        step=8, min_mult=1, max_mult=3)
    assert report["matched"] and report["rel_error"] <= 0.01
    assert result.d_ff == 16
    assert report["adjusted_field"] == "d_ff"
    assert report["audit"]["unknown_ops"] == {}
    assert tiny(d_ff=24).d_ff == 24
    _, impossible = calibrate_to_anchor(tiny(), anchor * 100,
        step=8, min_mult=2, max_mult=2)
    assert not impossible["matched"] and impossible["reasons"]


@pytest.mark.parametrize("anchor", [0, -1, float("nan"), float("inf")])
def test_calibration_rejects_invalid_anchor(anchor):
    with pytest.raises(ValueError, match="finite and positive"):
        calibrate_to_anchor(tiny(), anchor)


def test_admission_accepts_verified_matching_cost(dense_cost):
    protocol = Protocol("test", "1", 3, 16, 6, 60)
    anchor = audit_model_cost(tiny(), optimizer_step_tokens=protocol.global_batch_tokens)
    verdict = admit_config(tiny(), anchor["flops_per_token"], protocol)
    assert verdict["audit"]["optimizer_step_tokens"] == protocol.global_batch_tokens
    assert verdict["admitted"] and verdict["reasons"] == []


@pytest.mark.parametrize("failure", ["unknown_ops", "exception", "optimizer", "budget", "dimensions", "precision", "invalid_anchor"])
def test_admission_fails_closed(failure, dense_cost, monkeypatch):
    import lmhub.protocol.calibrate as module
    cost = dict(dense_cost)
    protocol = Protocol("test", "1", 3, 16, 6, 60)
    anchor = cost["flops_per_token"]
    if failure == "unknown_ops":
        cost["unknown_ops"] = {"unverified_kernel": 1}
    elif failure == "optimizer":
        protocol = replace(protocol, optimizer="unverified")
    elif failure == "budget":
        anchor *= 2
    elif failure == "dimensions":
        protocol = replace(protocol, seq_len=6, vocab_size=32)
    elif failure == "precision":
        protocol = replace(protocol, precision="bf16")
    elif failure == "invalid_anchor":
        anchor = float("nan")

    def trace(*args, **kwargs):
        if failure == "exception":
            raise RuntimeError("backend " + "/" + "home/private/person/model.pt")
        return cost

    monkeypatch.setattr(module, "audit_model_cost", trace)
    verdict = admit_config(tiny(), anchor, protocol)
    assert not verdict["admitted"] and verdict["reasons"]
    assert ("/" + "home/") not in json.dumps(verdict)


def test_source_hash_ignores_documentation_formatting_and_path(tmp_path):
    first = tmp_path / "first.py"
    second = tmp_path / "renamed.py"
    first.write_text('"""Module docs."""\nclass A:\n    """Class docs."""\n    def f(self, x):\n        """Function docs."""\n        return x + 1\n')
    second.write_text('# comment\nclass A:\n def f( self,x ):\n  return x+1 # explanation\n')
    assert ast_source_hash([first]) == ast_source_hash([second])
    assert ast_source_hash([first, second]) == ast_source_hash([second, first])
    second.write_text('class A:\n def f(self,x):\n  return x+2\n')
    assert ast_source_hash([first]) != ast_source_hash([second])


def test_run_audit_redacts_paths_and_host_identity(monkeypatch, dense_cost):
    import lmhub.protocol.audit as module
    monkeypatch.setattr(module.getpass, "getuser", lambda: "private-person")
    monkeypatch.setattr(module.socket, "gethostname", lambda: "secret-host." + "local")
    metrics = {"loss": 1.25, "hostname": "secret-host." + "local", "nested": {
        "message": "private-person on secret-host." + "local opened " + "/" + "home/private-person/run.pt",
        "file": Path("/tmp/private/run.pt"), "windows": "C:\\private\\model.pt",
        "nonfinite": float("inf"), "cwd": "/private/work"}}
    record = build_run_audit(tiny(), PROTOCOLS["local-micro-v1"], dense_cost, metrics)
    encoded = json.dumps(record, allow_nan=False)
    for secret in ("/" + "home/", "/tmp/", "/private/", "C:\\", "private-person", "secret-host"):
        assert secret not in encoded
    assert "hostname" not in record["metrics"]
    assert record["metrics"]["loss"] == 1.25
    assert record["metrics"]["nested"]["nonfinite"] is None
    assert record["config_fingerprint"] == tiny().fingerprint
    assert record["schema"] == "lmhub-audit-v1"
    assert set(record["source_fingerprints"]) == {"models", "protocol"}
