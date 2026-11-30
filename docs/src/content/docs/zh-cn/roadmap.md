---
title: 路线图
description: 从 T0 架构与数值验证台走向开放 T3 10²⁰ FLOPs 扩展与 GPU/Triton 后端的里程碑。
---

- **已完成（`v0.4`）**：
  - 五轴正交组合 212 预设 + 8 个零改动 `method.json` 插件 + 24 种优化器全覆盖算力审计；
  - 36 项确定性 CPU 数值/机理验证实验室与 14 组受控消融矩阵（含 Looped-MoE 与跨轴前沿组合，以及科学空间/speedrun 相关机制）；
  - 可断点续训 `lmhub train`（`cpu`/`ddp`/`fsdp2`/`tpu_xla`）、SHA-256 原子检查点、`audit-run`、`export-run --check`、`check-public` 与 CI 门禁；
  - 中英双语 Astro Starlight 文档站与 Zod 运行时强校验观测台。
- **下一步里程碑**：
  - 协同社区逐格推进 `T3` `10²⁰` FLOPs 开放单元（`configs/scaling/t3.json`）集群实测；
  - 补充可选高性能 CUDA/Triton 内核并保持 FP64/FP32 严格精度等价；
  - 在 `evidence/forecasts/` 开展事前提注册的 `T4 → T5 → C200` 缩放外推预测检验。
