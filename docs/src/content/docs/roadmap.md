---
title: Roadmap
description: Public milestones from T0 reference observatory and isolated plugin execution to audited T3 scaling cells.
---

- **Completed (`v0.2.0`)**:
  - 143 presets + 8 zero-edit `method.json` plugins across 5 composable axes with fail-closed `FakeTensorMode` FLOPs audits and 19-optimizer cost keys.
  - 30 deterministic CPU verification labs + 14 controlled ablation suites (including Looped-MoE & cross-axis compositions).
  - Resumable `lmhub train` (`cpu`/`ddp`/`fsdp2`/`tpu_xla`), atomic SHA-256 checkpoints, `audit-run`, `export-run --check`, `check-public`, and CI gates.
  - Bilingual Starlight docs (`/docs/`) + Zod-validated Observatory (`01`–`06`).
- **Next Milestones**:
  - Populate open `T3` `10²⁰`-FLOPs cells (`configs/scaling/t3.json`) via reproducible multi-node GPU runs.
  - Expand optional CUDA/Triton accelerated linear & sparse kernel backends while preserving FP64/FP32 parity gates.
  - Preregistered `T4 → T5 → C200` scaling forecasts under `evidence/forecasts/`.
