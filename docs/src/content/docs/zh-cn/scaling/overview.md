---
title: 规模扩展总览
description: 严格区分 T0 合成宽度诊断、μP 坐标迁移检查与开放认领的 T3 10²⁰ FLOPs 16 单元计划。
---

LM Hub 对两类规模扩展工作流保持清晰边界：

1. **T0 合成宽度诊断与 μP 迁移（`lmhub/scaling/{isoflop,mup}.py`）**：
   - 使用等算力对齐的宽度序列（`48, 64, 96, 128`）配合 cosine 学习率调度，检验功率律单调收敛与 `verify_scaling_ladder()`。
   - 在 `d_model = (128, 256, 512, 1024)` 上检验 SP 与 μP 激活/输出 RMS 的宽度不变性（`python3 -m lmhub mup-check`）。
2. **T3 `10²⁰` FLOPs 固定算力研究（`configs/scaling/t3.json`）**：
   - 在 2,048 上下文下预注册 4 大家族 × 4 深度的 **16 个开放研究单元**（`nextt-scale-2k-v1`），所有尚未实际集群实跑的单元均诚实标注为 **`open`**。
