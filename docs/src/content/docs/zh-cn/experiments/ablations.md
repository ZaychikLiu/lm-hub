---
title: 受控消融实验矩阵
description: 10 套单因子受控消融套件、三指标对齐与因果反事实对比。
---

`lmhub/experiments/ablations.py` 中的每套消融实验均锁定数据顺序、随机种子、初始化与摊销算力（锚点容差 `1.5%` 预检、`2.0%` 累计），仅改变单个架构或优化器轴：

1. **`short_conv_placement`** —— `None`（锚点）对比 Q/K/V 短卷积布置与动态卷积。
2. **`hybrid_ratio`** —— `Pure GDN` 到 `Pure GQA` 的层间混布比例扫描。
3. **`attention_modifiers`** —— `QK-Norm`、`LearnableSink`、`HeadwiseGate`、`XSA`、`DiffAttnV2`、`CanonABCD`、`Smear+Backout`。
4. **`residual_highways`** —— `PreNorm` 对比 `PeriNorm`、`AttnRes`、`Block AttnRes`、`Model Carving`、`HC`、`mHC`、`mHC-lite`、`MHAR`、`SimpleHC` 与 `nGPT`。
5. **`attnres_2x2x2_factorial`** —— 2×2×2 全因子析因拆解并汇报主效应对比。
6. **`moe_balancing`** —— 7 种 MoE 负载均衡策略对比与负载均衡误差统计。
7. **`loop_depth_triple_aligned`** —— `Dense (1x)` 对比 `ABCABC`、`Huginn PRC`、`Ouro`、`URM (ConvSwiGLU+TBPTL)`、`DeepLoop`、`UT-ACT`、`PLT`、`DiscoLoop` 并报告激活参数与缓存倍数。
8. **`optimizer_comparison`** —— 12 种代表性优化器在等构 `Dense GQA` 上的横向对照。
9. **`linear_families_isoflop`** —— NoPE 线性注意力与快权重家族（含 `Stable GDN-2`）等算力对比。
10. **`sparse_and_kv_families`** —— `MLA`、`YOCO`、`DSA`、`NSA`、`MoBA`、`SeerAttn`、`HySparse2`、`IndexCache`、`QSA`、`COBS`、`WallAttn`、`FoX`、`Entmax`。

```bash
python3 -m lmhub ablate --suite residual_highways --fast
python3 -m lmhub ablate --all
```
