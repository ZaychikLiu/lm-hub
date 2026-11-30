"""Finite JSON tracking with crash-safe metadata replacement."""
from __future__ import annotations

import json
import os
from pathlib import Path


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, indent=2) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class MetricsLogger:
    """Append events during training; discard uncommitted events on resume."""
    def __init__(self, output_dir):
        self.path = Path(output_dir) / "metrics.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event=None, **fields):
        payload = dict(event or {})
        payload.update(fields)
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())

    def rewind_events(self, step):
        if not self.path.exists():
            return 0
        retained, removed = [], 0
        lines = self.path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                removed += 1
                continue
            if event.get("step", 0) <= step:
                retained.append(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            else:
                removed += 1
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            stream.writelines(retained)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)
        return removed


def write_provenance(output_dir, payload):
    atomic_json(Path(output_dir) / "provenance.json", payload)


def write_run_status(output_dir, payload):
    atomic_json(Path(output_dir) / "run_status.json", payload)
