---
title: 健康遥测与已支持的优化器
description: 已支持的受控优化器、参数角色分组与 14 项连续内部健康监测信号。
---

## 支持的优化器（lmhub/optim/optimizers.py）

`build_optimizer` 支持 **30 个注册优化器**，且全部纳入 `OPTIMIZER_COST_KEYS` 算力核算模型：

- **一阶与自适应优化器**，`adamw`、`ademamix`、`adam_atan2`、`cautious_adamw`、`lion`、`schedule_free`、`galore_hybrid`；
- **正交化、Kronecker 与矩阵几何优化器**，`muon_hybrid`、`muon_clip`、`cautious_muon`、`normuon_hybrid`、`contra_soft_muon`、`hyperball_hybrid`、`sso_hybrid`、`soap_hybrid`、`dion_hybrid`、`mars_hybrid`、`polar_adamw`、`polar_express_hybrid`、`newton_muon`、`scion_hybrid`、`transport_muon`、`muonr_hybrid`、`echelon_hybrid`、`anvil_hybrid`、`streaming_muon`、`psgd_kron`、`shampoo_hybrid`、`muonh`、`pion`。

`pion` 对 2D `matrix_muon` 权重使用左右反对称生成元（`m_out`、`m_in`）并结合 `exp` 或 `cayley` 回缩执行保谱正交等价更新（强制 `weight_decay = 0.0`）。`muonh` 在矩阵与向量参数组上应用保持 Frobenius 范数的 `MuonH` / `AdamH` 更新，并保持受保护嵌入/归一化/门控参数组互斥。`model.parameter_groups_by_role()` 严格保证矩阵正交更新仅作用于 2D 隐层投影权重，而 `norm_1d`、`gate_1d` 与 `memory_no_wd` 维持零权重衰减；`apply_qk_clip` 同时兼容标准线性投影与 BitNet 参数化三值层。

`anvil_hybrid` 混合快慢动量，经过 Frobenius 裕量归一化后执行六次 minimax 五次多项式映射，并按慢动量与权重是否同号决定谨慎衰减。`streaming_muon` 缓存右子空间，使用带偏移的 Cholesky QR（SCQR），检查失败时回退到标准 QR。两者均为受保护参数角色保留 AdamW。

Stiefel 解析函数通过 QR 将高矩阵的 skew-sign 运算缩到最多 `2m × 2m`，矩形结果不保证求解谱最速下降的对偶问题。对 `(m,n)=(out,in)` 权重，Moonlight 缩放为 `0.2 sqrt(max(m,n))`；本地 `spectral_mup` 包含官方版下限，使用 `sqrt(max(1,m/n))`。Adam 的等 beta 设置需要实验判断。epsilon 可忽略时，恒定正数梯度缩放在 beta 不相等时也会抵消，随时间变化的任意缩放则需要单独分析。公式与公开来源见[优化器机制及限制](../../methods/optimizers-and-precision/)。

## 训练期健康监测指标与尖刺归因（`lmhub/optim/telemetry.py`）

每个测量步记录 14 项健康遥测信号：涵盖 `grad_norm`、`lm_head_grad_norm`、`update_to_weight_rms`、`max_attn_logit`、`attn_entropy`、`hidden_rms_max`、`absmax_to_rms`、`moe_max_vio`、`moe_load_cv`、`moe_dead_frac`、`moe_tie_ratio`、`effective_rank`、`nll_p99` 以及自动异常报警标签 `alerts`。`InternalHealthMonitor` 同时记录按参数角色拆分的 Frobenius 范数与相对初始锚点的漂移（`weight_frobenius_total`、`weight_frobenius_by_role`、`weight_frobenius_init_by_role`、`weight_frobenius_delta_by_role`，覆盖 `matrix_muon`、`lm_head`、`norm_1d`、`q_norm_k_norm` 与 `moe_router`），并由 `normalized_weight_norm_trajectories` 与 `detect_role_norm_anomalies` 自动检出偏离正常轨迹的参数角色。`SpikeForensicsTracker` 结合稳健 MAD Z 分数对损失/梯度/注意力 logit 异常尖刺进行自动归因（例如 `bad_batch_data_outlier`）。
