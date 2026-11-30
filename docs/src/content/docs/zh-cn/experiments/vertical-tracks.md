---
title: 垂直赛道（DLM · RLVR · 后训练 · 推理）
description: 扩散语言模型、RLVR 训推一致性、低秩微调蒸馏与投机/并行解码诊断工具。
---

## 扩散语言模型（`lmhub/dlm/diffusion.py`）

`run_dlm_vs_ar_multiepoch(...)` 在相同有限语料上对照自回归 `AR`、掩码扩散 `MDM` 与块扩散 `Block Diffusion` 的多轮训练表现，量化随机掩码的隐式正则效果。

```bash
python3 -m lmhub dlm-demo --fast
```

## RLVR 训推一致性（`lmhub/rl/{algorithms,trainer}.py`）

内置 **10 种可验证奖励策略优化算法**：`grpo`、`dapo`、`reinforce_pp`、`rloo`、`maxrl`、`gspo`、`cispo`、`sapo`、`reinforce_zero`、`vimco`，支持重要度采样校正（`TIS`）、分布偏移噪声注入（`--mismatch-noise`）以及 `opo_length_weighted_baseline`。

```bash
python3 -m lmhub rl-demo --algorithm grpo --mismatch-noise 0.6
```

## 后训练合并与加速解码

- **后训练（`lmhub/posttrain/peft_distill_merge.py`）**：提供 LoRA、NoRA、PISSA、OFT、OPD 与 WSM 合并工具。
- **推理加速（`lmhub/inference/decoding.py`）**：提供投机解码与 Jacobi 并行解码工具，并与 `lmhub generate` 命令行直接集成。
