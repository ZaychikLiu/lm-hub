---
title: 算力核验与校准
description: 基于 FakeTensor __torch_dispatch__ 的精确算子计数、已支持的优化器开销模型与宽度校准。
---

`lmhub/protocol/compute.py` 在 PyTorch `FakeTensorMode` 中拦截实际执行图的所有 ATen 算子并精确累计理论 FLOPs（零真实显存分配）。

## 计费覆盖范围（`CostLedger`）

- **矩阵乘法**（`mm`、`addmm`、`bmm`、`matmul`），精确计入 $2MNK$（前向 `1x` + 反向 `2x`）。
- **因果注意力**，按严格因果三角计算量累计，并支持基于 `cu_seqlens` 的打包序列隔离。
- **一维短卷积与因果深度卷积**（含 Q/K/V 短卷积与 `ConvSwiGLU`），按通道数、分组与核宽精确计数。
- **三角求逆与正交分解**（`linalg_solve_triangular`、`cholesky`、`lu`、`matrix_exp`、`svd`、`qr`），覆盖分块 `(I + L)^{-1}` 与 Householder 计算开销。
- **已支持的优化器一步更新成本（`OPTIMIZER_COST_KEYS`）**，覆盖全部注册优化器（含 AdamW、Cautious AdamW、Adam-atan2、Lion、Schedule-Free 与各类 Muon / SOAP / Hyperball / MARS / GaLore / Dion 混合策略）。

一旦遇到未知浮点算子，`unknown_ops` 将直接阻断导出与账本准入。

## 命令行使用

```bash
python3 -m lmhub audit --preset model_carving_attnres --seq-len 128
python3 -m lmhub calibrate --preset moe_aux_free --anchor dense_gqa --tol 0.01
```
