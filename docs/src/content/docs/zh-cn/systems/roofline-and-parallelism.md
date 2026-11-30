---
title: 推理 Roofline、KV 显存墙与 3D+ 并行
description: 解析 10 硬件规格、12 类注意力 KV/状态账本、投机解码并集膨胀、P/D 分离与通信切分。
---

:::note
`lmhub/systems/` 输出的全部数值均为**解析模型计算结果，而非实测 GPU 内核跑分**。
:::

## 内置硬件与 KV 显存墙

- **10 种加速器档案（`hardware.py`）**：`a100_80gb`、`h100_sxm`、`h200_sxm`、`b200_sxm`、`gb200_nvl72`、`gb300_nvl144`、`h20_96gb`、`rtx_5090`、`apple_m4_max`、`apple_m3_ultra`。
- **12 种 KV / 线性状态结构（`kv_cache.py`）**：覆盖 `1K → 1024K` 上下文长度；默认 `70B` 在 `b200_sxm`（`192 GB` HBM）上给出正并发序列数，同时提供 `7B @ h100_sxm` 对照与严格相等交叉点长度。

```bash
python3 -m lmhub roofline --hw b200_sxm --arch mla --seq-len 32768 --params-total 70 --params-active 70
python3 -m lmhub parallelism --n-gpus 64 --params-total 671 --params-active 37 --ep 8 --cp 2 --cp-mode ring
```
