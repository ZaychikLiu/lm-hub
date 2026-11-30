---
title: Roadmap
description: Public milestones from T0 reference observatory and isolated plugin execution to audited T3 scaling cells.
---

- **Completed (`v0.5`)**:
  - 244 presets (65 default IsoFLOP candidates, explicit `flagship` / `reference` / `study` / `archive` tiers) + 8 zero-edit `method.json` plugins + 28 optimizers (`psgd_kron`, `shampoo_hybrid`, `polar_express_hybrid`, `newton_muon`) + 16 hardware profiles (`vera_rubin_nvl72`, `tpu_v7_ironwood`).
  - 42 deterministic CPU verification labs + 14 controlled ablation suites, plus frontier primitives (`chunk_attn`, `irope`/`ssmax`/`yarn_mscale`, heterogeneous global/local RoPE & KV tying, `SequentialMTPModule`, `PoPE`, `output_z_loss`, talking-heads muP).
  - Production/pretraining & post-training stack: `WSD` schedules, varlen document packing & boundary isolation checks, `WeightedMixtureDataset`, `CORE-22` / long-context eval (`core_eval.py`), `prepare.py`, `backends/kernels.py` & `tpu_kernels.py`, `DPO`/`SimPO`/`ORPO`/`OPO`/`Implicit PRM`, `rsLoRA`/`LoRA+`, `Eagle3DraftHead` tree verification, `SpikeForensicsTracker`, `lmhub doctor`, `diff`, `new-method`, and `merge-checkpoints`.
  - Open `T2-50B` manifest (`configs/scaling/t2_50b.json`, 10 open cells) alongside `T3` (`10²⁰` FLOPs, `configs/scaling/t3.json`), bilingual Starlight docs (`/docs/`), and Zod-validated Observatory (`01`–`06`).
- **Next Milestones**:
  - Populate open `T2-50B` and `T3` (`10²⁰` FLOPs) scaling cells via reproducible multi-node GPU/TPU runs.
  - Expand optional CUDA/Triton/TPU accelerated linear & sparse kernel backends while preserving FP64/FP32 parity gates.
  - Preregistered `T4 → T5 → C200` scaling forecasts under `evidence/forecasts/`.
