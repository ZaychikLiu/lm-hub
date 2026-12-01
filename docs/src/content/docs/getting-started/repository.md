---
title: Repository Layout
description: Directory map across models, protocols, runtime, experiments, gym, checks, configs, website, and docs.
---

| Path | Role |
|---|---|
| `lmhub/models/` | Composable `LMConfig`, `ModularLM`, attention/linear/sparse mixers, residuals, MoE, looped depth, memory, presets & plugin loader |
| `lmhub/methods/` | Drop-in zero-edit architecture plugins (`method.json` manifests + hooks) |
| `lmhub/protocol/` | `Protocol` specs, `CostLedger` (`FakeTensorMode`), `calibrate`, per-method source `fingerprint`, `audit`, `FairnessLedger` (`lmhub-fairness-ledger-v1`) |
| `lmhub/runtime/` | Site config precedence, atomic SHA-256 checkpointing, JSONL `metrics.jsonl` tracking & resume rewinding |
| `lmhub/train.py`, `lmhub/evaluate.py` | Resumable trainer (`cpu`/`ddp`/`fsdp2`/`tpu_xla`) and checkpoint evaluator |
| `lmhub/audit_run.py`, `lmhub/export_run.py` | Post-run cumulative verification (`lmhub-run-audit-v1`) and immutable `results/` exporter/checker |
| `lmhub/checks/` | Public-content/leak scanner (`public.py`), config trap diagnostics (`doctor.py`), golden regression (`golden.py`), PR path classifier (`changes.py`) |
| `lmhub/data/` | Streaming tokenized mixtures, varlen boundary checks, tokenizer auditing & `MDS-6` (`lmhub-diag-v1`) diagnostics |
| `lmhub/optim/` | 30 optimizers (incl. `Pion`, `MuonH`), role routing, KV/PTQ quantization simulation, chunk/recurrent & doc-boundary parity, 14-signal + per-role norm telemetry + `SpikeForensicsTracker` |
| `lmhub/experiments/` | T0 / T0-v2 IsoFLOP/optimizer/parity suites (110 default candidates), 20 ablation matrices, 45 verification labs, Observatory exporter |
| `lmhub/scaling/` & `lmhub/systems/` | Universal Scaling Law (`universal.py`), Chinchilla & data-constrained fits, μP/completeP transfer, Theorem-1 horizon/batch LR scaling, 16 hardware profiles, micro-throughput (`throughput.py`), CP/EP/chunked goodput rooflines |
| `lmhub/backends/` & `lmhub/posttrain/` | Attention & TPU kernel dispatchers (`kernels.py`, `tpu_kernels.py`), `DPO`/`SimPO`/`ORPO`/`OPO` RL, `rsLoRA`/`LoRA+`/merge, `Eagle3DraftHead` |
| `lmhub/gym/` | Local 8-tool MCP/HTTP sandboxed research controller, SQLite `BudgetLedger`, AST packaging & HMAC signing |
| `configs/` | Calibrated preset configs (258 presets, 16 plugins) plus `configs/scaling/t2_50b.json` (10 open cells), `configs/scaling/t3.json` (16 open cells), and `configs/scaling/fixed_tpp_ladder.json` (80 open cells) |
| `results/` & `evidence/` | Committed immutable run records, method cards, Arena disclosures, cost proofs & audits |
| `launch/` | `torchrun` DDP, FSDP2, Accelerate, Slurm & watchdog scripts |
| `website/` | Vite + React 19 Observatory SPA with Zod runtime schemas and `node:test` verification |
| `docs/` | Astro Starlight bilingual documentation site and `docs/scripts/generate.py` drift checker |
| `tests/` | Pytest verification suites covering all mechanisms, runtime, checks, gym, CLI & exports |
