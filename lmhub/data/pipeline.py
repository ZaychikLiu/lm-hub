"""Deterministic local shard streaming, boundary-aware packing and split isolation."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
import hashlib
import itertools
import math
from numbers import Integral
from pathlib import Path
import random

from torch.utils.data import IterableDataset

from .tokenizer import ByteTokenizer


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant in shard: {value}")


class ShardDataset(IterableDataset):
    """Re-iterable local documents in sorted shard order; no implicit shuffling.

    Text files stream one line/document at a time (newlines are preserved).
    JSONL/Parquet use ``text_key`` or a pre-tokenized ``tokens_key`` column.
    Headerless binary files require an explicit known uint16/uint32 layout;
    ``binary_dtype`` defaults to little-endian uint16. Binary chunk boundaries
    are storage boundaries, not known document boundaries. No EOS is inserted
    here. DataLoader workers partition shards deterministically; distributed
    ranks can use ``rank`` and ``world_size``.
    """

    def __init__(self, shards, tokenizer=None, *, binary_dtype="uint16", chunk_size=65536,
                 text_key="text", tokens_key="input_ids", rank=0, world_size=1):
        super().__init__()
        if isinstance(shards, (str, Path)):
            shards = [shards]
        self.shards = tuple(sorted((Path(p) for p in shards), key=str))
        if not self.shards:
            raise ValueError("At least one shard is required")
        if len({p.resolve() for p in self.shards}) != len(self.shards):
            raise ValueError("Duplicate shards")
        for path in self.shards:
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.suffix.lower() not in {".txt", ".jsonl", ".bin", ".parquet"}:
                raise ValueError(f"Unsupported shard format: {path.suffix}")
        dtypes = {"uint16": "<u2", "uint32": "<u4", "<u2": "<u2", "<u4": "<u4"}
        if binary_dtype not in dtypes:
            raise ValueError("binary_dtype must be uint16 or uint32 (little-endian)")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if (isinstance(world_size, bool) or isinstance(rank, bool)
                or not isinstance(world_size, int) or not isinstance(rank, int) or not 0 <= rank < world_size):
            raise ValueError("Require world_size > 0 and 0 <= rank < world_size")
        self.tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        self.binary_dtype, self.chunk_size = dtypes[binary_dtype], chunk_size
        self.text_key, self.tokens_key = text_key, tokens_key
        self.rank, self.world_size = rank, world_size
        self._cursor = 0

    def _record(self, record):
        if not isinstance(record, Mapping):
            raise ValueError("Each record must be a mapping")
        if self.tokens_key in record and record[self.tokens_key] is not None:
            tokens = record[self.tokens_key]
            if not isinstance(tokens, list) or any(isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in tokens):
                raise ValueError("Pre-tokenized records must contain a list of nonnegative integers")
            return [int(t) for t in tokens]
        text = record.get(self.text_key)
        if not isinstance(text, str):
            raise ValueError(f"Record requires string {self.text_key!r} or list {self.tokens_key!r}")
        return self.tokenizer.encode(text)

    def _stream_identity(self):
        digest = hashlib.sha256()
        for path in self.shards:
            content = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    content.update(chunk)
            digest.update(content.digest())
        return {"shards_hash": digest.hexdigest(), "rank": self.rank,
                "world_size": self.world_size, "binary_dtype": self.binary_dtype,
                "chunk_size": self.chunk_size, "text_key": self.text_key,
                "tokens_key": self.tokens_key,
                "tokenizer_hash": getattr(self.tokenizer, "fingerprint", None)}

    def state_dict(self):
        """Persist the next document for a single-process iterator.

        Checkpointable consumers must use num_workers=0; worker-local cursors
        cannot represent prefetched records owned by a parent DataLoader.
        """
        from torch.utils.data import get_worker_info
        if get_worker_info() is not None:
            raise RuntimeError("Checkpoint cursors require num_workers=0")
        return {"version": 1, "cursor": self._cursor, **self._stream_identity()}

    def load_state_dict(self, state):
        if not isinstance(state, Mapping) or state.get("version") != 1 or any(state.get(k) != v for k, v in self._stream_identity().items()):
            raise ValueError("Incompatible shard stream state")
        cursor = state.get("cursor")
        if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
            raise ValueError("Invalid shard stream cursor")
        self._cursor = cursor

    def __iter__(self):
        from torch.utils.data import get_worker_info
        if get_worker_info() is not None:
            if self._cursor:
                raise RuntimeError("Checkpoint cursors require num_workers=0")
            yield from self._records()
            return
        start = self._cursor
        count = 0
        for index, record in enumerate(self._records()):
            count = index + 1
            if index < start:
                continue
            self._cursor = index + 1
            yield record
        if start > count:
            raise ValueError("Shard stream cursor exceeds available records")
        self._cursor = 0

    def _records(self):
        import json
        # torch is a core dependency, but avoid loading it just to import data.
        from torch.utils.data import get_worker_info
        worker = get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        shards = self.shards[self.rank::self.world_size][worker_id::workers]
        for path in shards:
            suffix = path.suffix.lower()
            if suffix == ".bin":
                import numpy as np
                dtype = np.dtype(self.binary_dtype)
                if path.stat().st_size % dtype.itemsize:
                    raise ValueError(f"Binary shard size is not divisible by {dtype.itemsize}: {path.name}")
                with path.open("rb") as stream:
                    while True:
                        chunk = np.fromfile(stream, dtype=dtype, count=self.chunk_size)
                        if not len(chunk):
                            break
                        yield chunk.astype("int64").tolist()
            elif suffix == ".parquet":
                try:
                    import pyarrow.parquet as pq
                except ImportError as exc:
                    raise ImportError("Parquet shards require optional package 'pyarrow' (pip install pyarrow)") from exc
                with pq.ParquetFile(path) as parquet:
                    col_names = getattr(parquet, "schema_arrow", parquet.schema).names
                    columns = [k for k in (self.text_key, self.tokens_key) if k in col_names]
                    if not columns:
                        raise ValueError("Parquet shard has no text or token column")
                    for batch in parquet.iter_batches(batch_size=self.chunk_size, columns=columns):
                        for record in batch.to_pylist():
                            yield self._record(record)
            else:
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if suffix == ".txt":
                            yield self.tokenizer.encode(line)
                        elif line.strip():
                            yield self._record(json.loads(line, parse_constant=_reject_json_constant))


def pack_sequences_varlen(sequences: list[list[int]], max_seq_len: int, eos_id: int,
                          doc_mask_ratio: float = 0.0,
                          append_eos: bool | Sequence[bool] = True) -> dict:
    """Flatten aligned causal pairs with independent segments of at most max_seq_len.

    Each document gets a terminal EOS if absent when ``append_eos`` is True for
    that sequence (set False for prefix continuations of split documents).
    Chunking preserves every next-token transition (including the last token ->
    EOS), without predicting the next document's first token. ``cu_seqlens`` is
    int32 for varlen kernels; callers MUST pass it to a boundary-aware
    model/kernel to isolate attention. There is no padding or cross-document
    loss. Empty documents have no pairs. ``doc_mask_ratio`` independently inserts
    a block boundary before each interior input token with this probability,
    restricting causal attention to its block. Targets are preserved. Sampling
    uses the torch CPU RNG; zero consumes no RNG and retains the original
    packing. Callers must honor ``cu_seqlens``.
    """
    import torch
    if not isinstance(max_seq_len, int) or isinstance(max_seq_len, bool) or max_seq_len < 1:
        raise ValueError("max_seq_len must be a positive integer")
    if isinstance(eos_id, bool) or not isinstance(eos_id, Integral) or eos_id < 0:
        raise ValueError("eos_id must be a nonnegative integer")
    if isinstance(doc_mask_ratio, bool) or not isinstance(doc_mask_ratio, (int, float)) or not math.isfinite(doc_mask_ratio) or not 0.0 <= doc_mask_ratio <= 1.0:
        raise ValueError("doc_mask_ratio must be in [0, 1]")
    seq_list = list(sequences)
    if isinstance(append_eos, bool):
        append_flags = [append_eos] * len(seq_list)
    elif isinstance(append_eos, Sequence) and not isinstance(append_eos, (str, bytes)):
        if len(append_eos) != len(seq_list) or any(not isinstance(flag, bool) for flag in append_eos):
            raise ValueError("append_eos sequence must match sequences length and contain only bools")
        append_flags = list(append_eos)
    else:
        raise ValueError("append_eos must be a bool or sequence of bools")
    inputs, targets, cumulative = [], [], [0]
    for sequence, add_eos in zip(seq_list, append_flags):
        if any(isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in sequence):
            raise ValueError("Sequences must contain nonnegative integer token IDs")
        tokens = [int(t) for t in sequence]
        if not tokens:
            continue
        if add_eos and tokens[-1] != eos_id:
            tokens.append(int(eos_id))
        for start in range(0, len(tokens) - 1, max_seq_len):
            end = min(start + max_seq_len, len(tokens) - 1)
            offset = len(inputs)
            inputs.extend(tokens[start:end])
            targets.extend(tokens[start + 1:end + 1])
            if doc_mask_ratio > 0:
                boundaries = torch.rand(end - start - 1) < doc_mask_ratio
                cumulative.extend(offset + i + 1 for i, split in enumerate(boundaries.tolist()) if split)
            cumulative.append(len(inputs))
    lengths = [b - a for a, b in zip(cumulative, cumulative[1:])]
    return {"input_ids": torch.tensor(inputs, dtype=torch.long),
            "targets": torch.tensor(targets, dtype=torch.long),
            "cu_seqlens": torch.tensor(cumulative, dtype=torch.int32),
            "max_seqlen": max(lengths, default=0)}


class SplitManager:
    """Reject shared paths, symlinks/hardlinks and identical shard contents.

    This enforces shard-level separation, not semantic deduplication of documents
    across different shards. Manifests are mappings from the three split names
    to path iterables. Content hashing streams files and does not store paths in
    audit ledgers. Instances revalidate before returning a split to detect edits.
    """
    names = ("train", "dev", "heldout_val")

    def __init__(self, manifests=None, *, train=None, dev=None, heldout_val=None):
        if manifests is not None and any(v is not None for v in (train, dev, heldout_val)):
            raise ValueError("Supply either manifests or named split arguments")
        manifests = manifests if manifests is not None else dict(train=train, dev=dev, heldout_val=heldout_val)
        if set(manifests) != set(self.names):
            raise ValueError("Exactly train, dev and heldout_val manifests are required")
        self._manifests = {}
        for name in self.names:
            paths = manifests[name]
            if paths is None or isinstance(paths, (str, Path)):
                raise ValueError(f"{name} must be a nonempty iterable of shard paths")
            self._manifests[name] = tuple(sorted((Path(p).resolve() for p in paths), key=str))
            if not self._manifests[name]:
                raise ValueError(f"Empty {name} manifest")
        self._digest_cache = {}
        self.validate()

    def validate(self):
        seen_paths, seen_inodes, seen_hashes = {}, {}, {}
        for name, paths in self._manifests.items():
            for path in paths:
                stat = path.stat()
                if not path.is_file():
                    raise ValueError("Shard must be a file")
                signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                cached = self._digest_cache.get(path)
                if cached is None or cached[0] != signature:
                    digest = hashlib.sha256()
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(chunk)
                    after = path.stat()
                    if signature != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                        raise ValueError("Shard changed during validation")
                    cached = (signature, digest.hexdigest())
                    self._digest_cache[path] = cached
                for seen, key in ((seen_paths, path), (seen_inodes, (stat.st_dev, stat.st_ino)),
                                  (seen_hashes, cached[1])):
                    if key in seen:
                        raise ValueError(f"Shard overlap/duplicate between {seen[key]} and {name}")
                    seen[key] = name
        return True

    def get_shards(self, split):
        if split not in self.names:
            raise ValueError(f"Unknown split: {split}")
        self.validate()
        return self._manifests[split]

    def __getitem__(self, split):
        return self.get_shards(split)


class WeightedMixtureDataset(IterableDataset):
    """Deterministic weighted mixture over named token-sequence domains.

    Each domain maps to ``(source, weight)`` where ``source`` is an iterable of
    token sequences (e.g., ``ShardDataset``) or shard paths. Yields fixed-length
    ``seq_len`` token chunks, wraps exhausted domains while incrementing
    ``epochs_by_domain``, and supports exact deterministic checkpoint replay.
    """

    def __init__(self, domains: dict[str, tuple[Any, float]], seq_len: int, seed: int = 42):
        super().__init__()
        if not isinstance(domains, Mapping) or not domains:
            raise ValueError("domains must be a nonempty mapping")
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
            raise ValueError("seq_len must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        self.seq_len = seq_len
        self.seed = seed
        self._domain_names = tuple(sorted(domains))
        self._sources: dict[str, Any] = {}
        self._weights: dict[str, float] = {}
        for name in self._domain_names:
            if not isinstance(name, str) or not name:
                raise ValueError("Domain names must be nonempty strings")
            entry = domains[name]
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError(f"Domain {name!r} must map to a (source, weight) pair")
            source, weight = entry
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"Domain {name!r} weight must be finite and positive")
            if isinstance(source, (str, Path)):
                source = ShardDataset([source])
            elif isinstance(source, (list, tuple)) and source and all(isinstance(x, (str, Path)) for x in source):
                source = ShardDataset(source)
            elif isinstance(source, (Iterator, bytes, Mapping)) or not isinstance(source, Iterable):
                raise ValueError(f"Domain {name!r} source must be a re-iterable Iterable or shard paths")
            self._sources[name] = source
            self._weights[name] = float(weight)

        self._cumulative_weights = list(itertools.accumulate(self._weights[n] for n in self._domain_names))
        self._rng = random.Random(self.seed)
        self.tokens_by_domain: dict[str, int] = {n: 0 for n in self._domain_names}
        self.epochs_by_domain: dict[str, int] = {n: 0 for n in self._domain_names}
        self._buffers: dict[str, list[int]] = {n: [] for n in self._domain_names}
        self._raw_cursors: dict[str, int] = {n: 0 for n in self._domain_names}
        self._iterators: dict[str, Any] = {}
        for n in self._domain_names:
            it = iter(self._sources[n])
            if it is self._sources[n]:
                raise ValueError(f"Domain {n!r} source must be re-iterable, not a single-use Iterator")
            self._iterators[n] = it

    @staticmethod
    def _coerce_tokens(record: Any) -> list[int]:
        if hasattr(record, "tolist") and not isinstance(record, (list, tuple)):
            record = record.tolist()
        if not isinstance(record, Iterable) or isinstance(record, (str, bytes, Mapping)):
            raise ValueError("Domain records must be integer token sequences")
        tokens = []
        for t in record:
            if isinstance(t, bool) or not isinstance(t, Integral) or t < 0:
                raise ValueError("Domain tokens must be nonnegative integers")
            tokens.append(int(t))
        return tokens

    def _next_chunk(self, domain: str, iterators: dict[str, Any], buffers: dict[str, list[int]],
                    raw_cursors: dict[str, int], count_stats: bool) -> list[int]:
        buf = buffers[domain]
        empty_passes = 0
        got_tokens_this_pass = False
        while len(buf) < self.seq_len:
            try:
                record = next(iterators[domain])
            except StopIteration:
                if not got_tokens_this_pass:
                    empty_passes += 1
                    if empty_passes > 1:
                        raise ValueError(f"Domain {domain!r} yielded no tokens")
                else:
                    empty_passes = 0
                if count_stats:
                    self.epochs_by_domain[domain] += 1
                raw_cursors[domain] = 0
                iterators[domain] = iter(self._sources[domain])
                got_tokens_this_pass = False
                continue
            raw_cursors[domain] += 1
            tokens = self._coerce_tokens(record)
            if tokens:
                buf.extend(tokens)
                got_tokens_this_pass = True
                empty_passes = 0
        chunk = buf[:self.seq_len]
        del buf[:self.seq_len]
        if count_stats:
            self.tokens_by_domain[domain] += len(chunk)
        return chunk

    def state_dict(self) -> dict[str, Any]:
        from torch.utils.data import get_worker_info
        if get_worker_info() is not None:
            raise RuntimeError("Checkpoint cursors require num_workers=0")
        return {
            "version": 1,
            "seq_len": self.seq_len,
            "seed": self.seed,
            "weights": dict(self._weights),
            "rng_state": self._rng.getstate(),
            "tokens_by_domain": dict(self.tokens_by_domain),
            "epochs_by_domain": dict(self.epochs_by_domain),
            "buffers": {k: list(v) for k, v in self._buffers.items()},
            "raw_cursors": dict(self._raw_cursors),
            "domain_states": {
                k: ds.state_dict() if hasattr(ds, "state_dict") else None
                for k, ds in self._sources.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, Mapping)
            or state.get("version") != 1
            or state.get("seq_len") != self.seq_len
            or state.get("seed") != self.seed
            or state.get("weights") != self._weights
        ):
            raise ValueError("Incompatible mixture dataset state")
        expected_domains = set(self._domain_names)
        for field in ("tokens_by_domain", "epochs_by_domain", "buffers", "raw_cursors", "domain_states"):
            mapping = state.get(field)
            if not isinstance(mapping, Mapping) or set(mapping) != expected_domains:
                raise ValueError(f"Invalid or incomplete {field!r} in mixture dataset state")

        def _nonneg_int(val: Any, label: str) -> int:
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"Invalid {label} in mixture dataset state")
            return val

        new_tokens = {n: _nonneg_int(state["tokens_by_domain"][n], "tokens_by_domain") for n in self._domain_names}
        new_epochs = {n: _nonneg_int(state["epochs_by_domain"][n], "epochs_by_domain") for n in self._domain_names}
        new_cursors = {n: _nonneg_int(state["raw_cursors"][n], "raw_cursors") for n in self._domain_names}
        new_buffers: dict[str, list[int]] = {}
        for n in self._domain_names:
            raw_buf = state["buffers"][n]
            if not isinstance(raw_buf, list) or any(isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in raw_buf):
                raise ValueError("Invalid domain token buffer in mixture dataset state")
            new_buffers[n] = [int(t) for t in raw_buf]

        probe_rng = random.Random()
        try:
            probe_rng.setstate(state["rng_state"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid RNG state in mixture dataset state") from exc

        new_iterators: dict[str, Any] = {}
        for name in self._domain_names:
            ds = self._sources[name]
            ds_state = state["domain_states"][name]
            if hasattr(ds, "load_state_dict"):
                ds.load_state_dict(ds_state)
                new_iterators[name] = iter(ds)
            else:
                it = iter(ds)
                try:
                    for _ in range(new_cursors[name]):
                        next(it)
                except StopIteration as exc:
                    raise ValueError(f"Cursor for domain {name!r} exceeds available records") from exc
                new_iterators[name] = it

        self._rng.setstate(state["rng_state"])
        self.tokens_by_domain = new_tokens
        self.epochs_by_domain = new_epochs
        self._buffers = new_buffers
        self._raw_cursors = new_cursors
        self._iterators = new_iterators

    def __iter__(self):
        from torch.utils.data import get_worker_info
        worker = get_worker_info()
        if worker is not None:
            rng = random.Random(self.seed + worker.id)
            iterators = {n: iter(self._sources[n]) for n in self._domain_names}
            buffers = {n: [] for n in self._domain_names}
            raw_cursors = {n: 0 for n in self._domain_names}
            while True:
                domain = rng.choices(self._domain_names, cum_weights=self._cumulative_weights, k=1)[0]
                yield self._next_chunk(domain, iterators, buffers, raw_cursors, count_stats=False)
        while True:
            domain = self._rng.choices(self._domain_names, cum_weights=self._cumulative_weights, k=1)[0]
            yield self._next_chunk(domain, self._iterators, self._buffers, self._raw_cursors, count_stats=True)
