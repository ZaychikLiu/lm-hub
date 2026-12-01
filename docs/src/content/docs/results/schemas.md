---
title: Data & Export Schemas
description: Structure of benchmark_data.json, research_atlas.json, results/runs/*.json, lmhub-run-audit-v1, lmhub-diag-v1, and lmhub-fairness-ledger-v1.
---

Observatory payloads (`website/src/data/benchmark_data.json` and `research_atlas.json`) are exported by `python3 -m lmhub export-site` and runtime-validated by Zod schemas (`website/src/lib/schemas.ts`).

- **`benchmark_data.json`**: strictly finite JSON containing `isoflop` (`tier: "T0"` / `"T0-v2"`, 110 default candidates with trajectory curves, parity preflight, 14-signal health telemetry, dual-basis FLOPs, triple alignment, `MDS-6` diagnostics, and `FairnessLedger` status), `optimizers` (29 optimizers incl. `MuonH`), `parity`, `scaling`, `mup`, `systems` (16 hardware profiles), `ablations` (16 suites), `conjectures` (42 labs), and `vertical_tracks`.
- **`research_atlas.json`**: catalog of all 258 audited presets (with explicit `tier`), 16 plugins, 12 research domains, 7 design principles, engineering rules, T2-50B/T3 manifest summaries, and Arena disclosure cards.
- **`results/runs/*.json` & post-run/diagnostic schemas**: immutable per-run ledger records validated via `python3 -m lmhub export-run --check`, accompanied by `lmhub-run-audit-v1` (`lmhub audit-run`), `lmhub-audit-v1` (preflight cost audit), `lmhub-diag-v1` (`run_mds6_diagnostics`), and `lmhub-fairness-ledger-v1` (`evaluate_fairness_ledger`).
