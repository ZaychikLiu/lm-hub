---
title: 规模扩展总览
description: 严格区分 T0 合成宽度诊断、completeP/μP 迁移检查、数据受限拟合与开放认领的 T2-50B / T3 扩展计划。
---

LM Hub 对机制验证与大尺度扩展工作流保持清晰边界：

1. **T0 合成宽度诊断、数据受限幂律与 CompleteP/μP（`lmhub/scaling/{isoflop,mup,batch_lr}.py`）**：
   - 使用等算力对齐的宽度序列（`48, 64, 96, 128`）检验功率律单调收敛与 `verify_scaling_ladder()`，支持重复数据受限幂律（`fit_data_constrained_law`、`effective_repeated_tokens`）与批大小/学习率缩放（`batch_lr.py`）。
   - 在宽度与深度上检验 SP、μP 与 CompleteP（`apply_completep_scaling`、`verify_hp_transfer_grid`）激活/输出 RMS 不变性（`python3 -m lmhub mup-check`）。
2. **开放 `T2-50B` 与 `T3`（`10²⁰` FLOPs）扩展矩阵（`configs/scaling/{t2_50b,t3}.json`）**：
   - 包含 `T2-50B`（`t2_50b.json`，10 单元，`nextt-reference-50b-v1`）与 `T3`（`t3.json`，16 单元，`nextt-scale-2k-v1`），所有尚未集群实跑的单元均诚实标注为 **`open`**。
