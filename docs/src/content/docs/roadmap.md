---
title: Roadmap
description: Public milestones from T0 reference observatory and isolated plugin execution to audited T3 scaling cells.
---

- **Completed (`v0.8`)**:
  - Redesigned the web Observatory around the "Archival Instrument × Observatory Slate" 4-workspace architecture (`Benchmarks`, `Ablations & Labs`, `Scaling & Systems`, `Atlas & Ecosystem`) with lazy split JSON payloads (`core_results.json`, `ablations_data.json`, `labs_tracks_data.json`, `scaling_systems_data.json`, `search_index.json`, `research_atlas.json`), accessible overlays, unified 106-cell Open Cluster Registry (`T2-50B`, `T3 10²⁰ FLOPs`, `Fixed-TPP`), and interactive Universal Scaling prefix forecasting.
  - Hardened optimizer and numerical semantics across `Pion` (`newton_schulz_5` + Lie-algebra retraction), `HyperballOptimizer` (`O(1)` muP width LR transfer), `ZeroCenteredRMSNorm`, `kv_quant_mode` STE, `precision_sim_context`, fail-closed anchor checks in `FairnessLedger`, and synchronized Starlight documentation.
- **Completed (`v0.7`)**:
  - Added spectrum-preserving `Pion` (`pion`, `30` registered optimizers), per-role Frobenius norm telemetry (`weight_frobenius_by_role`, `detect_role_norm_anomalies`), and the local synthetic micro-throughput harness (`lmhub throughput`).
  - Added Universal Scaling Law trajectory collapse & 20% early-stop forecasting (`lmhub/scaling/universal.py`, `lmhub universal-fit`), Theorem-1 `sqrt_t` / `completep` horizon LR/WD scaling (`lmhub/scaling/batch_lr.py`), and the 80-cell open `Fixed-TPP` extrapolation ladder (`configs/scaling/fixed_tpp_ladder.json`, `status: "open"`, zero T0 cluster extrapolation).
  - Expanded controlled ablations to `20` suites (`pe_longctx_ablation`, `norm_ffn_ablation`, `precision_kv_quant_ablation`, `optimizer_pion_horizon_ablation`) and deterministic verification labs to `45` labs, with Observatory `UniversalScalingPanel` integration.
- **Completed (`v0.6`)**:
  - 258 presets (110 T0-v2 default IsoFLOP candidates, explicit `flagship` / `reference` / `study` / `archive` tiers), 16 zero-edit `method.json` plugins (`hydra`, `canon_depth_lab`, `ngram_canon_attnres`, `sconv_out`, `sconv_dynamic_out`, `mla_qknorm`, `mla_nope_qknorm`, `ihc`, and `v0.5` plugins), 29 optimizers (adding norm-preserving `MuonH` alongside `psgd_kron`, `shampoo_hybrid`, `polar_express_hybrid`, `newton_muon`), and 16 hardware profiles (`vera_rubin_nvl72`, `tpu_v7_ironwood`).
  - 42 deterministic CPU verification labs + 16 controlled ablation suites (adding `moe_residual_240tpp` and `canon_shortconv_ablation`), `MDS-6` 6-axis diagnostics (`lmhub-diag-v1`), `FairnessLedger` (`lmhub-fairness-ledger-v1`), `paired_clustered_bootstrap` + noise-floor comparison, and 8-tool MCP/HTTP Signed Gym.
  - Production/pretraining & post-training stack: `WSD` schedules, varlen document packing & boundary isolation checks, `WeightedMixtureDataset`, `CORE-22` / long-context eval (`core_eval.py`), `prepare.py`, `backends/kernels.py` & `tpu_kernels.py`, `DPO`/`SimPO`/`ORPO`/`OPO`/`Implicit PRM`, `rsLoRA`/`LoRA+`, `Eagle3DraftHead` tree verification, `SpikeForensicsTracker`, `lmhub doctor`, `diff`, `new-method`, and `merge-checkpoints`.
  - Open `T2-50B` manifest (`configs/scaling/t2_50b.json`, 10 open cells) alongside `T3` (`10²⁰` FLOPs, `configs/scaling/t3.json`), bilingual Starlight docs (`/docs/`), and Zod-validated Observatory.
- **Next Milestones**:
  - Populate open `T2-50B` and `T3` (`10²⁰` FLOPs) scaling cells via reproducible multi-node GPU/TPU runs.
  - Expand optional CUDA/Triton/TPU accelerated linear & sparse kernel backends while preserving FP64/FP32 parity gates.
  - Preregistered `T4 → T5 → C200` scaling forecasts under `evidence/forecasts/`.
