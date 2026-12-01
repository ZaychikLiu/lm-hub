"""Deterministic dataset preparation, local shard validation, and pinned manifests."""
from __future__ import annotations

import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
from typing import Any

import numpy as np

CLIMBMIX_DATASET = "karpathy/climbmix-400b-shuffle"
CLIMBMIX_REVISION = "915333b4f8b8684f39aeaafea600fea6f43fb703"
CLIMBMIX_TARGET_TOKENS = 49_152_000_000
_SUPPORTED_LOCAL_SUFFIXES = frozenset({".bin", ".jsonl", ".txt", ".parquet"})
_BINARY_DTYPES = {
    "uint16": ("uint16", "<u2", 65536),
    "<u2": ("uint16", "<u2", 65536),
    "uint32": ("uint32", "<u4", 2**32),
    "<u4": ("uint32", "<u4", 2**32),
}


def _normalize_binary_dtype(binary_dtype: str) -> tuple[str, np.dtype, int]:
    if not isinstance(binary_dtype, str) or binary_dtype not in _BINARY_DTYPES:
        raise ValueError("binary_dtype must be 'uint16' or 'uint32' (little-endian)")
    norm_name, np_spec, max_vocab = _BINARY_DTYPES[binary_dtype]
    return norm_name, np.dtype(np_spec), max_vocab


def _write_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    if out_dir.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {out_dir.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _tally_record(record: Any, *, idx: int, rel: str) -> tuple[int, bool]:
    if not isinstance(record, dict):
        raise ValueError(f"Record {idx} in {rel} is not an object")
    if "input_ids" in record and record["input_ids"] is not None:
        ids = record["input_ids"]
        if not isinstance(ids, list) or any(
            isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in ids
        ):
            raise ValueError(f"Invalid input_ids on record {idx} in {rel}")
        return len(ids), True
    if isinstance(record.get("text"), str):
        return 0, False
    raise ValueError(f"Record {idx} in {rel} requires 'text' or 'input_ids'")


def _tabular_shard_entry(
    *,
    rel: str,
    fmt: str,
    size: int,
    records: int,
    token_records: int,
    text_records: int,
    tokens: int,
    path: Path,
) -> dict[str, Any]:
    if records == 0:
        raise ValueError(f"{fmt.upper()} shard has no records: {rel}")
    return {
        "file": rel,
        "format": fmt,
        "bytes": size,
        "num_records": records,
        "num_token_records": token_records,
        "num_text_records": text_records,
        "mixed_record_types": token_records > 0 and text_records > 0,
        "num_tokens": tokens if text_records == 0 else None,
        "pretokenized_tokens": tokens,
        "sha256": _sha256_file(path),
    }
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
    binary_dtype: str = "uint16",
) -> dict[str, Any]:
    norm_dtype, np_dtype, max_vocab = _normalize_binary_dtype(binary_dtype)
    if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens < 2:
        raise ValueError("num_tokens must be an integer >= 2")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or not 2 <= vocab_size <= max_vocab:
        raise ValueError(f"vocab_size for {norm_dtype} shards must be in [2, {max_vocab}]")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=num_tokens, dtype=np_dtype)
    val_tokens = max(1, min(num_tokens - 1, num_tokens // 10))
    train_tokens = num_tokens - val_tokens

    train_bytes = tokens[:train_tokens].tobytes()
    val_bytes = tokens[train_tokens:].tobytes()

    shards = [
        {
            "split": "train",
            "filename": "train.bin",
            "dtype": norm_dtype,
            "num_tokens": int(train_tokens),
            "bytes": len(train_bytes),
            "sha256": _sha256_bytes(train_bytes),
        },
        {
            "split": "val",
            "filename": "val.bin",
            "dtype": norm_dtype,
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
        "dtype": norm_dtype,
        "vocab_size": int(vocab_size),
        "seed": int(seed),
        "num_tokens": int(num_tokens),
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "shards": shards,
    }

    if not dry_run:
        _write_manifest(out_dir, manifest)
        (out_dir / "train.bin").write_bytes(train_bytes)
        (out_dir / "val.bin").write_bytes(val_bytes)
    return manifest


def _collect_local_shards(target_dir: Path) -> list[Path]:
    if target_dir.is_symlink():
        raise ValueError(f"Local data directory must not be a symlink: {target_dir.name}")
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Local data directory does not exist: {target_dir.name}")

    def _raise_walk_error(err: OSError) -> None:
        raise err

    candidates: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target_dir, followlinks=False, onerror=_raise_walk_error):
        cur = Path(dirpath)
        for name in dirnames + filenames:
            entry = cur / name
            if entry.is_symlink():
                raise ValueError(f"Symlinks are forbidden in local data directory: {entry.relative_to(target_dir).as_posix()}")
        for name in filenames:
            path = cur / name
            if path.suffix.lower() in _SUPPORTED_LOCAL_SUFFIXES:
                candidates.append(path)
    candidates.sort(key=lambda p: p.relative_to(target_dir).as_posix())
    return candidates


def _validate_local(
    target_dir: Path,
    out_dir: Path,
    *,
    dry_run: bool,
    binary_dtype: str = "uint16",
) -> dict[str, Any]:
    norm_dtype, np_dtype, _ = _normalize_binary_dtype(binary_dtype)
    candidates = _collect_local_shards(target_dir)
    if not candidates:
        raise ValueError(f"No .bin, .jsonl, .txt, or .parquet files found in {target_dir.name}")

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
            if size % np_dtype.itemsize != 0:
                raise ValueError(f"Binary {norm_dtype} shard size must be divisible by {np_dtype.itemsize}: {rel}")
            n_tokens = size // np_dtype.itemsize
            entries.append({
                "file": rel,
                "format": f"bin_{norm_dtype}",
                "dtype": norm_dtype,
                "bytes": size,
                "num_tokens": n_tokens,
                "sha256": _sha256_file(path),
            })
            total_tokens += n_tokens
        elif suffix == ".txt":
            records = 0
            try:
                with path.open("r", encoding="utf-8") as stream:
                    for _ in stream:
                        records += 1
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid UTF-8 in text shard {rel}") from exc
            if records == 0:
                raise ValueError(f"Text shard has no lines: {rel}")
            entries.append({
                "file": rel,
                "format": "txt",
                "bytes": size,
                "num_records": records,
                "num_tokens": None,
                "sha256": _sha256_file(path),
            })
        elif suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise ImportError("Parquet validation requires optional package 'pyarrow' (pip install pyarrow)") from exc
            records = 0
            tokens = 0
            token_records = 0
            text_records = 0
            with pq.ParquetFile(path) as parquet:
                col_names = getattr(parquet, "schema_arrow", parquet.schema).names
                columns = [k for k in ("text", "input_ids") if k in col_names]
                if not columns:
                    raise ValueError(f"Parquet shard has no 'text' or 'input_ids' column: {rel}")
                for batch in parquet.iter_batches(batch_size=65536, columns=columns):
                    for record in batch.to_pylist():
                        records += 1
                        tok_count, is_tok = _tally_record(record, idx=records, rel=rel)
                        if is_tok:
                            tokens += tok_count
                            token_records += 1
                        else:
                            text_records += 1
            entries.append(_tabular_shard_entry(
                rel=rel, fmt="parquet", size=size, records=records,
                token_records=token_records, text_records=text_records, tokens=tokens, path=path,
            ))
            total_tokens += tokens
        else:
            records = 0
            tokens = 0
            token_records = 0
            text_records = 0
            def _reject_const(value):
                raise ValueError(f"Non-finite JSON constant in {rel}: {value}")
            try:
                with path.open("r", encoding="utf-8") as stream:
                    for lineno, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line, parse_constant=_reject_const)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"Invalid JSON on line {lineno} in {rel}: {exc.msg}") from exc
                        tok_count, is_tok = _tally_record(record, idx=lineno, rel=rel)
                        if is_tok:
                            tokens += tok_count
                            token_records += 1
                        else:
                            text_records += 1
                        records += 1
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid UTF-8 in JSONL shard {rel}") from exc
            entries.append(_tabular_shard_entry(
                rel=rel, fmt="jsonl", size=size, records=records,
                token_records=token_records, text_records=text_records, tokens=tokens, path=path,
            ))
            total_tokens += tokens
        total_bytes += size

    manifest = {
        "schema": "lmhub-data-manifest-v1",
        "source": "local",
        "status": "validated",
        "dry_run": bool(dry_run),
        "dtype": norm_dtype,
        "total_files": len(entries),
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "files": entries,
    }
    if not dry_run:
        _write_manifest(out_dir, manifest)
    return manifest


def _climbmix_manifest(out_dir: Path, *, dry_run: bool, binary_dtype: str = "uint16") -> dict[str, Any]:
    norm_dtype, _, _ = _normalize_binary_dtype(binary_dtype)
    manifest: dict[str, Any] = {
        "schema": "lmhub-data-manifest-v1",
        "source": "climbmix",
        "status": "manifest_only",
        "dry_run": bool(dry_run),
        "download_skipped": True,
        "dataset": CLIMBMIX_DATASET,
        "revision": CLIMBMIX_REVISION,
        "target_tokens": CLIMBMIX_TARGET_TOKENS,
        "dtype": norm_dtype,
        "sharding": {
            "source_format": "parquet",
            "output_format": f"bin_{norm_dtype}",
            "recommended_shard_tokens": 100_000_000,
            "hub_url": f"https://huggingface.co/datasets/{CLIMBMIX_DATASET}/tree/{CLIMBMIX_REVISION}",
        },
        "note": "Pinned Climbmix revision manifest only; bulk 600 GB download is intentionally skipped.",
    }
    if not dry_run:
        _write_manifest(out_dir, manifest)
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
    binary_dtype: str = "uint16",
) -> dict:
    """Create synthetic uint16/uint32 shards, validate local data, or emit a Climbmix manifest."""
    if not isinstance(dry_run, bool):
        raise ValueError("dry_run must be a boolean")
    _normalize_binary_dtype(binary_dtype)
    if source not in ("synthetic", "local", "climbmix"):
        raise ValueError(f"Unknown dataset source {source!r}; choose 'synthetic', 'local', or 'climbmix'")
    out_dir = Path(out_dir)
    if source == "synthetic":
        return _prepare_synthetic(
            out_dir, num_tokens=num_tokens, vocab_size=vocab_size, seed=seed,
            dry_run=dry_run, binary_dtype=binary_dtype,
        )
    if source == "local":
        target = Path(data_dir) if data_dir is not None else out_dir
        return _validate_local(target, out_dir, dry_run=dry_run, binary_dtype=binary_dtype)
    return _climbmix_manifest(out_dir, dry_run=dry_run, binary_dtype=binary_dtype)
