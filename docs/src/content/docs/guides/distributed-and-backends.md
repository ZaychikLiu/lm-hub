---
title: Distributed Training & Backends
description: Configure site paths, run DDP/FSDP2/TPU/XLA backends, and recover cleanly from preemption via watchdog scripts.
---

## Site Path Configuration (`site.example.json`)

Copy `site.example.json` to `site.local.json` (gitignored) to route persistent storage, Hugging Face cache, Triton/Inductor caches, and outputs:

```bash
cp site.example.json site.local.json
python3 -m lmhub train --preset dense_gqa --site-config site.local.json --output runs/local
```

Precedence: **CLI flags > `--site-config` > `LMHUB_*` env vars > defaults**.

## Backends (`lmhub train --backend`)

| Backend | Launcher | Checkpointing & State |
|---|---|---|
| `cpu` | `python3 -m lmhub train` | Deterministic single-thread CPU, atomic `.pt` + JSONL ledger |
| `ddp` | `launch/train_ddp.sh` (`torchrun`) | Supports CPU & CUDA, intermediate `no_sync()`, `all_reduce` validation, per-rank RNG/data cursor state |
| `fsdp2` | `launch/train_fsdp2.sh` | CUDA PyTorch FSDP2 (`apply_fsdp2`), portable full state gathering on save |
| `tpu_xla` | `lmhub/backends/tpu_xla.py` | SPMD controller + optional `torch-xla` tensor sharding |

## Watchdog & Resume Safety

`launch/watchdog.sh` automatically restarts transient failures with `--resume auto`, while halting immediately on graceful wall-budget exits (`exit code 3` after saving an atomic checkpoint). `lmhub/runtime/checkpoint.py` verifies `model_hash`, `protocol_hash`, `mode`, step count, and SHA-256 digests before rewinding `metrics.jsonl`.
