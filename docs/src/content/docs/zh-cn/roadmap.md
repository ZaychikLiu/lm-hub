---
title: 路线图
description: 从 T0 架构与数值验证台走向开放 T3 10²⁰ FLOPs 扩展与 GPU/Triton 后端的里程碑。
---

- **已完成（`v0.8`）**：
  - 全新重构 4 工作区 Web 观测台（`Benchmarks`、`Ablations & Labs`、`Scaling & Systems`、`Atlas & Ecosystem`），采用按需拆分 JSON 负载（`core_results.json`、`ablations_data.json`、`labs_tracks_data.json`、`scaling_systems_data.json`、`search_index.json`、`research_atlas.json`）、无障碍抽屉/对比弹窗、统一 106 单元开放集群认领表（`T2-50B`、`T3 10²⁰ FLOPs`、`Fixed-TPP`）与交互式 Universal Scaling 早期前缀预测面板；
  - 深化工程与公平协议：加固 `Pion`、`HyperballOptimizer` μP `O(1)` 宽度学习率迁移、`ZeroCenteredRMSNorm`、`kv_quant_mode` STE、`precision_sim_context`、`FairnessLedger` 锚点失败阻断及双语 Starlight 文档同步。
- **已完成（`v0.7`）**：
  - 新增保谱正交等价优化器 `Pion`（`pion`，共 `30` 种注册优化器）、分角色 Frobenius 权重范数遥测（`weight_frobenius_by_role`、`detect_role_norm_anomalies`）及本地合成微吞吐基准工具（`lmhub throughput`）；
  - 新增通用缩放律轨迹坍缩 $\Phi(x)$ 与 20% 早期截断预测（`lmhub/scaling/universal.py`、`lmhub universal-fit`）、定理 1 `sqrt_t` / `completep` 时程 LR/WD 缩放（`lmhub/scaling/batch_lr.py`）以及 80 单元开放 `Fixed-TPP` 外推阶梯（`configs/scaling/fixed_tpp_ladder.json`，全部 `open`，绝不从 T0 微基准外推）；
  - 将受控消融矩阵扩展至 `20` 组（新增 `pe_longctx_ablation`、`norm_ffn_ablation`、`precision_kv_quant_ablation`、`optimizer_pion_horizon_ablation`）、确定性验证实验室扩展至 `45` 项，并在观测台接入 `UniversalScalingPanel`。
- **已完成（`v0.6`）**：
  - 258 规范预设（含 110 个 `T0-v2` 默认 IsoFLOP 候选与 `flagship`/`reference`/`study`/`archive` 分层）+ 16 个零改动插件（新增 `hydra`、`canon_depth_lab`、`ngram_canon_attnres`、`sconv_out`、`sconv_dynamic_out`、`mla_qknorm`、`mla_nope_qknorm`、`ihc`）+ 29 种优化器（新增保持 Frobenius 范数的 `MuonH`，并涵盖 `psgd_kron`、`shampoo_hybrid`、`polar_express_hybrid`、`newton_muon`）+ 16 套硬件规格（含 `vera_rubin_nvl72`、`tpu_v7_ironwood`）；
  - 42 项确定性 CPU 验证实验与 16 组受控消融（新增 `moe_residual_240tpp`、`canon_shortconv_ablation`），配合 6 维 `MDS-6` 诊断（`lmhub-diag-v1`）、`FairnessLedger` 公平门禁（`lmhub-fairness-ledger-v1`）、`paired_clustered_bootstrap` 与噪声底限对照及 8 工具 MCP/HTTP 签名 Gym；
  - 预训练与后训练工具栈：WSD 学习率调度、变长文档边界隔离检查、`WeightedMixtureDataset`、`CORE-22` / 长上下文评测、`prepare.py`、注意力与 TPU 后端分发（`kernels.py` / `tpu_kernels.py`）、`DPO`/`SimPO`/`ORPO`/`OPO`/`Implicit PRM`、`rsLoRA`/`LoRA+`、`Eagle3DraftHead`、`SpikeForensicsTracker` 以及 `doctor` / `diff` / `new-method` / `merge-checkpoints` CLI；
  - 开放 `T2-50B`（`configs/scaling/t2_50b.json`，10 个 `open` 单元）与 `T3`（`configs/scaling/t3.json`，16 个 `open` 单元）清单、双语 Starlight 文档与 Zod 强校验观测台。
- **下一步里程碑**：
  - 协同社区逐格推进 `T2-50B` 与 `T3` `10²⁰` FLOPs 开放单元的多机 GPU/TPU 实测；
  - 扩展可选高性能 CUDA/Triton/TPU 融合内核并保持 FP64/FP32 严格精度等价；
  - 在 `evidence/forecasts/` 开展事前提注册的 `T4 → T5 → C200` 缩放外推预测检验。
