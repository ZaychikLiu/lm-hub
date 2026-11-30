"""Integration tests for μP coordinate check, CLI subcommands, and benchmark export."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from lmhub.scaling.mup import run_coordinate_check


def test_mup_coordinate_check_runs_and_reports_slopes():
    res = run_coordinate_check(preset="dense_gqa", widths=(32, 64, 128), steps=4, seed=42)
    params = res["parameterizations"]
    assert [r["width"] for r in params["SP"]["widths"]] == [32, 64, 128]
    assert [r["width"] for r in params["muP"]["widths"]] == [32, 64, 128]
    for row in params["SP"]["widths"] + params["muP"]["widths"]:
        assert row["act_rms"] > 0
        assert row["delta_h_rms"] >= 0
        assert row["logit_rms"] > 0
    assert "delta_h_rms" in params["SP"]["slopes"] and "delta_h_rms" in params["muP"]["slopes"]


def test_cli_list_audit_roofline_and_parallelism(monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo)
    for args in (
        ["list"],
        ["audit", "--preset", "dense_gqa", "--seq-len", "32"],
        ["roofline", "--hw", "h100_sxm", "--arch", "gqa", "--seq-len", "8192"],
        ["parallelism", "--params-total", "70", "--params-active", "70", "--n-gpus", "32"],
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "lmhub", *args],
            # Permit posix_spawn: fork after OpenMP initialization can fail in
            # restricted macOS environments before the new interpreter starts.
            close_fds=False,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip()
        if args[0] != "list":
            payload = json.loads(proc.stdout)
            assert isinstance(payload, dict)
