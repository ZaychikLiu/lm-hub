---
title: Data & Export Schemas
description: Structure of benchmark_data.json, research_atlas.json, results/runs/*.json, and lmhub-audit-v1.
---

Observatory payloads (`website/src/data/benchmark_data.json` and `research_atlas.json`) are exported by `python3 -m lmhub export-site` and runtime-validated by Zod schemas (`website/src/lib/schemas.ts`).

- **`benchmark_data.json`**: strictly finite JSON containing `isoflop` (`tier: "T0"`, 22 runs with 7-point curves, parity preflight, 14-signal health telemetry, dual-basis FLOPs, and triple alignment), `optimizers`, `parity`, `scaling`, `mup`, `systems`, `ablations` (14 suites), `conjectures` (30 labs), and `vertical_tracks`.
- **`research_atlas.json`**: catalog of all 143 audited presets, 8 plugins, 12 research domains, 7 design principles, 31 engineering rules, T3 manifest summary, and Arena disclosure cards.
- **`results/runs/*.json`**: immutable per-run ledger records validated via `python3 -m lmhub export-run --check`.
