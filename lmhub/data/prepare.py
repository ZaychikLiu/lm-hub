"""Deterministic dataset preparation, local shard validation, and pinned manifests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

CLIMBMIX_DATASET = "karpathy/climbmix-400b-shuffle"
CLIMBMIX_REVISION = "915333b4f8b8684f39aeaafea600fea6f43fb703"
CLIMBMIX_TARGET_TOKENS = 49_152_000_000


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_synthetic(
    out_dir: Path,
    *,
    num_tokens: int,
    vocab_size: int,
    seed: int,
    dry_run: bool,
) -> dict[str, Any]:
    if num_tokens < 2:
        raise ValueError("num_tokens must be at least 2")
    if not 2 <= vocab_size <= 65536:
        raise ValueError("vocab_size for uint16 shards must be in [2, 65536]")

    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=num_tokens, dtype=np.dtype("<u2"))
    val_tokens = max(1, min(num_tokens - 1, num_tokens // 10))
    train_tokens = num_tokens - val_tokens

    train_bytes = tokens[:train_tokens].tobytes()
    val_bytes = tokens[train_tokens:].tobytes()

    shards = [
        {
            "split": "train",
            "filename": "train.bin",
            "dtype": "uint16",
            "num_tokens": int(train_tokens),
            "bytes": len(train_bytes),
            "sha256": _sha256_bytes(train_bytes),
        },
        {
            "split": "val",
            "filename": "val.bin",
            "dtype": "uint16",
            "num_tokens": int(val_tokens),
            "bytes": len(val_bytes),
            "sha256": _sha256_bytes(val_bytes),
        },
    ]

    manifest: dict[str, Any] = {
        "schema": "lmhub-data-manifest-v1",
        "source": "synthetic",
        "status": "dry_run" if dry_run else "prepared",
        "dry_run": bool(dry_run),
        "dtype": "uint16",
        "vocab_size": int(vocab_size),
        "seed": int(seed),
        "num_tokens": int(num_tokens),
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "shards": shards,
    }

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train.bin").write_bytes(train_bytes)
        (out_dir / "val.bin").write_bytes(val_bytes)
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return manifest


def _validate_local(target_dir: Path, *, dry_run: bool) -> dict[str, Any]:
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Local data directory does not exist: {target_dir.name}")
    candidates = sorted(
        p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".bin", ".jsonl"}
    )
    if not candidates:
        raise ValueError(f"No .bin or .jsonl files found in {target_dir.name}")

    entries: list[dict[str, Any]] = []
    total_bytes = 0
    total_tokens = 0
    for path in candidates:
        rel = path.relative_to(target_dir).as_posix()
        size = path.stat().st_size
        if size == 0:
            raise ValueError(f"Shard file is empty: {rel}")
        suffix = path.suffix.lower()
        if suffix == ".bin":
            if size % 2 != 0:
                raise ValueError(f"Binary uint16 shard size must be even: {rel}")
            n_tokens = size // 2
            entries.append({
                "file": rel,
                "format": "bin_uint16",
                "bytes": size,
                "num_tokens": n_tokens,
                "sha256": _sha256_file(path),
            })
            total_tokens += n_tokens
        else:
            records = 0
            tokens = 0
            token_records = 0
            text_records = 0
            def _reject_const(value):
                raise ValueError(f"Non-finite JSON constant in {rel}: {value}")
            with path.open("r", encoding="utf-8") as stream:
                for lineno, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line, parse_constant=_reject_const)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON on line {lineno} in {rel}: {exc.msg}") from exc
                    if not isinstance(record, dict):
                        raise ValueError(f"JSONL line {lineno} in {rel} is not an object")
                    if "input_ids" in record and record["input_ids"] is not None:
                        ids = record["input_ids"]
                        if not isinstance(ids, list) or any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in ids):
                            raise ValueError(f"Invalid input_ids on line {lineno} in {rel}")
                        tokens += len(ids)
                        token_records += 1
                    elif isinstance(record.get("text"), str):
                        text_records += 1
                    else:
                        raise ValueError(f"Line {lineno} in {rel} requires 'text' or 'input_ids'")
                    records += 1
            if records == 0:
                raise ValueError(f"JSONL shard has no records: {rel}")
            mixed = token_records > 0 and text_records > 0
            entries.append({
                "file": rel,
                "format": "jsonl",
                "bytes": size,
                "num_records": records,
                "num_token_records": token_records,
                "num_text_records": text_records,
                "mixed_record_types": mixed,
                "num_tokens": tokens if text_records == 0 else None,
                "pretokenized_tokens": tokens,
                "sha256": _sha256_file(path),
            })
            total_tokens += tokens
        total_bytes += size

    return {
        "schema": "lmhub-data-manifest-v1",
        "source": "local",
        "status": "validated",
        "dry_run": bool(dry_run),
        "total_files": len(entries),
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "files": entries,
    }


def _climbmix_manifest(out_dir: Path, *, dry_run: bool) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema": "lmhub-data-manifest-v1",
        "source": "climbmix",
        "status": "manifest_only",
        "dry_run": bool(dry_run),
        "download_skipped": True,
        "dataset": CLIMBMIX_DATASET,
        "revision": CLIMBMIX_REVISION,
        "target_tokens": CLIMBMIX_TARGET_TOKENS,
        "dtype": "uint16",
        "sharding": {
            "source_format": "parquet",
            "output_format": "bin_uint16",
            "recommended_shard_tokens": 100_000_000,
            "hub_url": f"https://huggingface.co/datasets/{CLIMBMIX_DATASET}/tree/{CLIMBMIX_REVISION}",
        },
        "note": "Pinned Climbmix revision manifest only; bulk 600 GB download is intentionally skipped.",
    }
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return manifest


def prepare_dataset(
    source: str = "synthetic",
    out_dir: Path = Path("data/prepared"),
    *,
    num_tokens: int = 4096,
    vocab_size: int = 256,
    seed: int = 42,
    dry_run: bool = False,
    data_dir: Path | None = None,
) -> dict:
    """Create synthetic uint16 shards, validate local data, or emit a Climbmix manifest."""
    out_dir = Path(out_dir)
    if source == "synthetic":
        return _prepare_synthetic(
            out_dir, num_tokens=num_tokens, vocab_size=vocab_size, seed=seed, dry_run=dry_run
        )
    if source == "local":
        target = Path(data_dir) if data_dir is not None else out_dir
        return _validate_local(target, dry_run=dry_run)
    if source == "climbmix":
        return _climbmix_manifest(out_dir, dry_run=dry_run)
    raise ValueError(f"Unknown dataset source {source!r}; choose 'synthetic', 'local', or 'climbmix'")
