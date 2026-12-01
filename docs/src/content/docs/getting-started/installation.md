---
title: Installation
description: Install LM Hub for CPU development, GPU DDP/FSDP2 training, TPU XLA, and the web Observatory.
---

LM Hub 0.6.0 supports **Python 3.10–3.13**, **PyTorch >= 2.2**, and **Node.js 22.13+** (for building the Observatory and documentation site).

## Core CPU Installation

```bash
git clone https://github.com/ZaychikLiu/lm-hub.git
cd lm-hub
pip install -e ".[dev]"
```

Verify the installation cleanly:

```bash
python3 -m pytest -q
python3 -m lmhub list
python3 -m lmhub plugins --audit
```

## Optional Runtime Extras

| Extra | Purpose |
|---|---|
| `.[cpu]` | Baseline CPU verification and deterministic micro benchmarks |
| `.[gpu]` | PyTorch CUDA runtime and Triton kernel compatibility |
| `.[distributed]` | `accelerate` + FSDP2 multi-node launcher support |
| `.[tpu]` | `torch-xla` SPMD runtime (Linux / Cloud TPU VMs) |
| `.[data]` | `pyarrow` & `datasets` for parquet/tokenized shards |
| `.[tracking]` | Optional Weights & Biases telemetry integration (`WANDB_MODE`) |
| `.[dev]` | `pytest` and `pytest-xdist` for local verification |

## Site Paths Configuration (`site.local.json`)

Keep local storage paths outside git-tracked configs by copying `site.example.json`:

```bash
cp site.example.json site.local.json
```

CLI flags override `--site-config`, which overrides `LMHUB_*` environment variables and defaults. Model caches, compiler caches, and `TMPDIR` are redirected cleanly before backend initialization.

## Frontend & Docs Toolchains

```bash
cd website && npm ci && npm test && npm run typecheck && npm run build
cd ../docs && npm ci && npm run build
```
