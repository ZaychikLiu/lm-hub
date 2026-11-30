"""Verified atomic checkpoint files; completion is the commit marker."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random

from .tracking import atomic_json


def _signature(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _save_tensor(path, payload):
    import torch
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _rng_state():
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def save_checkpoint(checkpoint_dir, model, optimizer, trainer_state, *,
                    model_hash, protocol_hash, mode, data_stream=None):
    """Commit a new checkpoint, then publish a relative latest pointer."""
    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "complete.json").exists():
        raise FileExistsError("A completed checkpoint cannot be overwritten")
    if mode not in {"research", "formal"}:
        raise ValueError("Unsupported checkpoint mode")
    state = dict(trainer_state)
    state.update(model_hash=model_hash, protocol_hash=protocol_hash, mode=mode)
    _save_tensor(path / "model.pt", model.state_dict())
    _save_tensor(path / "optimizer.pt", optimizer.state_dict())
    _save_tensor(path / "rng.pt", _rng_state())
    atomic_json(path / "trainer_state.json", state)
    names = ["model.pt", "optimizer.pt", "rng.pt", "trainer_state.json"]
    if data_stream is not None:
        _save_tensor(path / "data_stream.pt", data_stream.state_dict())
        names.append("data_stream.pt")
    manifest = {name: _signature(path / name) for name in names}
    atomic_json(path / "complete.json", {"version": 1, "files": manifest})
    atomic_json(path.parent / "latest.json", {
        "checkpoint": path.name, "complete": _signature(path / "complete.json")})
    return path


def verify_checkpoint(checkpoint_dir):
    path = Path(checkpoint_dir)
    manifest = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if manifest.get("version") != 1 or not {"model.pt", "optimizer.pt", "rng.pt", "trainer_state.json"} <= set(files):
        raise ValueError("Incomplete checkpoint manifest")
    allowed = {"model.pt", "optimizer.pt", "rng.pt", "trainer_state.json", "data_stream.pt"}
    for name, expected in files.items():
        if name not in allowed or _signature(path / name) != expected:
            raise ValueError("Checkpoint integrity verification failed")
    return manifest


def load_checkpoint(checkpoint_dir, model=None, optimizer=None, *, model_hash,
                    protocol_hash, mode, data_stream=None, map_location="cpu", restore_rng=True):
    import numpy as np
    import torch
    path = Path(checkpoint_dir)
    manifest = verify_checkpoint(path)
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    for key, expected in {"model_hash": model_hash, "protocol_hash": protocol_hash, "mode": mode}.items():
        if state.get(key) != expected:
            raise ValueError(f"Resume compatibility mismatch: {key}")
    if data_stream is not None and "data_stream.pt" not in manifest["files"]:
        raise ValueError("Checkpoint lacks required data stream state")
    if model is not None:
        model.load_state_dict(torch.load(path / "model.pt", map_location=map_location, weights_only=True))
    if optimizer is not None:
        optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location=map_location, weights_only=True))
    if data_stream is not None:
        data_stream.load_state_dict(torch.load(path / "data_stream.pt", map_location="cpu", weights_only=False))
    if restore_rng:
        rng = torch.load(path / "rng.pt", map_location="cpu", weights_only=False)
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            if not torch.cuda.is_available():
                raise ValueError("CUDA RNG state requires CUDA to resume")
            torch.cuda.set_rng_state_all(rng["cuda"])
    return state


def load_weights_for_transfer(
    checkpoint_dir,
    model=None,
    *,
    map_location="cpu",
    allowed_config_changes=("seq_len", "rope_base", "yarn_scale"),
    target_config=None,
) -> dict:
    """Load verified weights only for Stage-2 context extension or transfer.

    Verifies checkpoint integrity and rejects architectural mismatches outside
    ``allowed_config_changes``. Optimizer, RNG, and data stream state are not
    restored. Returns portable SHA-256 provenance without local host paths.
    """
    import torch
    path = Path(checkpoint_dir)
    manifest = verify_checkpoint(path)
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    allowed = set(allowed_config_changes) | {"description", "name", "lm_z_loss_coef"}
    target_cfg = target_config if target_config is not None else getattr(model, "config", None)
    if target_cfg is not None and "config" in state:
        parent_cfg = state["config"]
        target_dict = target_cfg.to_dict() if hasattr(target_cfg, "to_dict") else dict(target_cfg)
        mismatched = [
            key for key in set(parent_cfg) | set(target_dict)
            if key not in allowed and parent_cfg.get(key) != target_dict.get(key)
        ]
        if mismatched:
            raise ValueError(f"Transfer checkpoint structural mismatch on: {sorted(mismatched)}")
    if model is not None:
        weights = torch.load(path / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(weights)
    return {
        "parent_checkpoint_sha256": _signature(path / "complete.json")["sha256"],
        "parent_model_sha256": manifest["files"]["model.pt"]["sha256"],
        "parent_model_hash": state.get("model_hash"),
        "parent_protocol_hash": state.get("protocol_hash"),
        "parent_step": state.get("step"),
        "parent_tokens": state.get("tokens"),
    }


def resolve_checkpoint(output_dir, resume="auto"):
    if resume == "never":
        return None
    if resume != "auto":
        path = Path(resume)
        verify_checkpoint(path)
        return path
    root = Path(output_dir)
    for directory in (root / "checkpoints", root):
        latest = directory / "latest.json"
        if latest.exists():
            pointer = json.loads(latest.read_text(encoding="utf-8"))
            name = pointer["checkpoint"]
            if not isinstance(name, str) or Path(name).name != name or name in {".", ".."}:
                raise ValueError("Invalid checkpoint pointer")
            path = directory / name
            if _signature(path / "complete.json") != pointer["complete"]:
                raise ValueError("Checkpoint completion marker verification failed")
            verify_checkpoint(path)
            return path
    return None
