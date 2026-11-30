---
title: 健康遥测与 19 种优化器
description: 19 种受控优化器、参数角色分组与 14 项连续内部健康监测信号。
---

`build_optimizer` 完整支持 **19 种优化器**，且全部纳入 `OPTIMIZER_COST_KEYS` 算力核算模型：

- **一阶与自适应优化器**：`adamw`、`adam_atan2`、`cautious_adamw`、`lion`、`schedule_free`、`galore_hybrid`；
- **正交化与矩阵几何优化器**：`muon_hybrid`、`normuon_hybrid`、`contra_soft_muon`、`hyperball_hybrid`、`sso_hybrid`、`soap_hybrid`、`dion_hybrid`、`mars_hybrid`、`polar_adamw`、`scion_hybrid`、`transport_muon`、`muonr_hybrid`、`echelon_hybrid`。

`model.parameter_groups_by_role()` 严格保证矩阵正交更新仅作用于 2D 隐层投影权重，而 `norm_1d`、`gate_1d` 与 `memory_no_wd` 维持零权重衰减。

## 14 项训练期健康监测指标（`lmhub/optim/telemetry.py`）

涵盖：`grad_norm`、`lm_head_grad_norm`、`update_to_weight_rms`、`max_attn_logit`、`attn_entropy`、`hidden_rms_max`、`absmax_to_rms`、`moe_max_vio`、`moe_load_cv`、`moe_dead_frac`、`moe_tie_ratio`、`effective_rank`、`nll_p99` 以及自动异常报警标签 `alerts`。
