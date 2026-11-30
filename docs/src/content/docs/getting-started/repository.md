---
title: Repository Layout
description: Directory map across models, protocols, runtime, experiments, gym, checks, configs, website, and docs.
---

| Path | Role |
|---|---|
| `lmhub/models/` | Composable `LMConfig`, `ModularLM`, attention/linear/sparse mixers, residuals, MoE, looped depth, memory, presets & plugin loader |
| `lmhub/methods/` | Drop-in zero-edit architecture plugins (`method.json` manifests + hooks) |
| `lmhub/protocol/` | `Protocol` specs, `CostLedger` (`FakeTensorMode`), `calibrate`, per-method source `fingerprint`, `audit` |
| `lmhub/runtime/` | Site config precedence, atomic SHA-256 checkpointing, JSONL `metrics.jsonl` tracking & resume rewinding |
| `lmhub/train.py`, `lmhub/evaluate.py` | Resumable trainer (`cpu`/`ddp`/`fsdp2`/`tpu_xla`) and checkpoint evaluator |
| `lmhub/audit_run.py`, `lmhub/export_run.py` | Post-run cumulative verification and immutable `results/` exporter/checker |
| `lmhub/checks/` | Public-content/leak scanner (`public.py`), golden regression (`golden.py`), PR path classifier (`changes.py`) |
| `lmhub/optim/` | 19 optimizers, role routing, quantization/precision simulation, chunk/recurrent parity, 14-signal telemetry |
| `lmhub/experiments/` | T0 IsoFLOP/optimizer/parity suites, 10 ablation matrices, 24 verification labs, Observatory exporter |
| `lmhub/scaling/` & `lmhub/systems/` | Chinchilla power-law fits, μP check, hardware catalog, KV wall, prefill roofline, P/D, SpecDec, 3D+ parallelism |
| `lmhub/gym/` | Local MCP/HTTP sandboxed research controller, SQLite `BudgetLedger`, AST packaging & HMAC signing |
| `configs/` | Calibrated preset configs plus `configs/scaling/t3.json` 16-cell manifest |
| `results/` & `evidence/` | Committed immutable run records, method cards, Arena disclosures, cost proofs & audits |
| `launch/` | `torchrun` DDP, FSDP2, Accelerate, Slurm & watchdog scripts |
| `website/` | Vite + React 19 Observatory SPA with Zod runtime schemas and `node:test` verification |
| `docs/` | Astro Starlight bilingual documentation site and `docs/scripts/generate.py` drift checker |
| `tests/` | Pytest verification suites covering all mechanisms, runtime, checks, gym, CLI & exports |
