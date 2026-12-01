---
title: 路线图
description: 从 T0 架构与数值验证台走向开放 T3 10²⁰ FLOPs 扩展与 GPU/Triton 后端的里程碑。
---

- **已完成（`v0.6`）**：
  - 258 规范预设（含 110 个 `T0-v2` 默认 IsoFLOP 候选与 `flagship`/`reference`/`study`/`archive` 分层）+ 16 个零改动插件（新增 `hydra`、`canon_depth_lab`、`ngram_canon_attnres`、`sconv_out`、`sconv_dynamic_out`、`mla_qknorm`、`mla_nope_qknorm`、`ihc`）+ 29 种优化器（新增保持 Frobenius 范数的 `MuonH`，并涵盖 `psgd_kron`、`shampoo_hybrid`、`polar_express_hybrid`、`newton_muon`）+ 16 套硬件规格（含 `vera_rubin_nvl72`、`tpu_v7_ironwood`）；
  - 42 项确定性 CPU 验证实验与 16 组受控消融（新增 `moe_residual_240tpp`、`canon_shortconv_ablation`），配合 6 维 `MDS-6` 诊断（`lmhub-diag-v1`）、`FairnessLedger` 公平门禁（`lmhub-fairness-ledger-v1`）、`paired_clustered_bootstrap` 与噪声底限对照及 8 工具 MCP/HTTP 签名 Gym；
  - 预训练与后训练工具栈：WSD 学习率调度、变长文档边界隔离检查、`WeightedMixtureDataset`、`CORE-22` / 长上下文评测、`prepare.py`、注意力与 TPU 后端分发（`kernels.py` / `tpu_kernels.py`）、`DPO`/`SimPO`/`ORPO`/`OPO`/`Implicit PRM`、`rsLoRA`/`LoRA+`、`Eagle3DraftHead`、`SpikeForensicsTracker` 以及 `doctor` / `diff` / `new-method` / `merge-checkpoints` CLI；
  - 开放 `T2-50B`（`configs/scaling/t2_50b.json`，10 个 `open` 单元）与 `T3`（`configs/scaling/t3.json`，16 个 `open` 单元）清单、双语 Starlight 文档与 Zod 强校验观测台。
- **下一步里程碑**：
  - 协同社区逐格推进 `T2-50B` 与 `T3` `10²⁰` FLOPs 开放单元的多机 GPU/TPU 实测；
  - 扩展可选高性能 CUDA/Triton/TPU 融合内核并保持 FP64/FP32 严格精度等价；
  - 在 `evidence/forecasts/` 开展事前提注册的 `T4 → T5 → C200` 缩放外推预测检验。
