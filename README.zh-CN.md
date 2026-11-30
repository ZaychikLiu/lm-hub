<div align="center">

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/banner.svg" alt="LM Hub: 等算力大模型架构、缩放律与系统观测台" width="100%"></a>

<h3>等算力对齐的开源大模型架构框架、30 项数值与机制验证实验室、<br>T3 规模扩展阶梯、HMAC 签名研究 Gym 与交互式观测台</h3>

<p>
<a href="https://zaychikliu.github.io/lm-hub/"><img alt="观测台" src="https://img.shields.io/badge/%E4%BA%A4%E4%BA%92%E5%BC%8F%E8%A7%82%E6%B5%8B%E5%8F%B0-live-526B85?style=for-the-badge&amp;labelColor=EEF4F9" height="32"></a>&nbsp;
<a href="https://zaychikliu.github.io/lm-hub/docs/zh-cn/"><img alt="中文文档" src="https://img.shields.io/badge/%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-Starlight-74638C?style=for-the-badge&amp;labelColor=F4F1F8" height="32"></a>&nbsp;
<a href="#%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B"><img alt="快速开始" src="https://img.shields.io/badge/%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B-CLI%20%E4%B8%8E%E8%AE%AD%E7%BB%83-3F6F65?style=for-the-badge&amp;labelColor=EEF6F4" height="32"></a>
</p>

<p>
<a href="https://github.com/ZaychikLiu/lm-hub/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/badge/CI-verified-3F6F65?style=flat" height="20"></a>&thinsp;
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img alt="排行榜" src="https://img.shields.io/badge/T0%20%E6%8E%92%E8%A1%8C%E6%A6%9C-22%20%E6%9D%A1%E8%BF%90%E8%A1%8C-526B85?style=flat" height="20"></a>&thinsp;
<img alt="架构预设" src="https://img.shields.io/badge/%E6%9E%B6%E6%9E%84%E9%A2%84%E8%AE%BE-143%20%E4%B8%AA%20%C2%B7%2010%20%E5%A4%A7%E5%AE%B6%E6%97%8F-74638C?style=flat" height="20">&thinsp;
<img alt="验证实验" src="https://img.shields.io/badge/%E9%AA%8C%E8%AF%81%E5%AE%9E%E9%AA%8C%E5%AE%A4-30-965C66?style=flat" height="20">&thinsp;
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-A4CBEB?style=flat&amp;logo=python&amp;logoColor=345B86" height="20">&thinsp;
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-%E2%89%A52.5-F4AF98?style=flat&amp;logo=pytorch&amp;logoColor=9D4436" height="20">&thinsp;
<a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-E3D7F4?style=flat" height="20"></a>&thinsp;
<a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-E9EFF6?style=flat" height="20"></a>&nbsp;<img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-526B85?style=flat" height="20">
</p>

</div>

**固定训练预算下，语言模型应当如何分配每一分计算？** LM Hub 提供统一的五轴模块化外壳（`ModularLM`）、基于 `FakeTensorMode` 的零权重分配 FLOPs 审计（覆盖 19 种优化器）、30 项可复现数值与机理验证实验室、开放认领的 16 单元 `T3`（`10²⁰` FLOPs）扩展规格、面向自主 Agent 的 HMAC 签名研究 Gym 以及双语交互式观测台。

## 核心亮点

- **10 大家族共 143 个规范预设 + 8 个即插即用 `method.json` 插件**：覆盖稠密基线、线性注意力与状态空间、稀疏块注意力、混合架构、KV 高效潜在压缩、循环深度、Looped-MoE 与跨轴前沿组合、多流残差、MoE 路由、外部关联记忆及位置/修饰算子（支持通过 `LMHUB_METHOD_PATHS` 外部扩展）。
- **等算力公平契约（预检 `±1%`、累计 `±2%`）**：同步披露 `algorithmic_top_k` 与 `executed_reference` 双口径 FLOPs、总参数 / 激活参数 / 稠密等效参数 / 有效展开深度与 KV/状态字节数，强约束 FP32 分块与递归前向误差 `< 1e-4`，并采集 14 项数值健康指标。
- **30 个确定性验证实验室与 14 组受控消融矩阵**：涵盖 Looped-MoE 步级路由分化与坍缩、KV 增强幂等性、残差通道深度稳定性、Householder $\beta < 2$ 稳定性上界、V 量化因果泄露、Expert-Choice 与双向 DLM 对比、`QKVO-RoPE` 旋转位置、角学习率对齐、`Model Carving` 与 DLM/RLVR 垂直赛道。
- **16 格 `T3`（`10²⁰` FLOPs）规模扩展计划与 10 核 GPU Roofline**：内含 12 种架构长上下文 KV 显存墙、Prefill/Decode 拐点、P/D 分离、MoE 投机解码并集膨胀与 3D+ 并行显存切分器。
- **竞技场披露卡（`L0–L3`）与签名 Gym（`lmhub/gym/`）**：配备 `BudgetLedger` 预算锁、AST 静态安检、子进程/Linux `bwrap` 隔离执行与 HMAC-SHA256 防篡改凭据。

## 交互式观测台

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/observatory-preview.png" alt="LM Hub 观测台总览" width="100%"></a>

访问 **[zaychikliu.github.io/lm-hub](https://zaychikliu.github.io/lm-hub/)** 查看训练曲线、同步步进排行榜、30 项实验室详情、竞技场披露卡、五轴组合器与结构图谱，并可在 **[中文文档站](https://zaychikliu.github.io/lm-hub/docs/zh-cn/)** 查阅完整规范。

## 基准结果（T0 微型参考套）

<!-- generated:leaderboard -->
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img src="assets/isoflop-results-zh.svg" alt="T0 IsoFLOP 微型参考基准图" width="100%"></a>

> **Tier 披露**：下表全部运行属于 **T0 Micro-CPU Reference（60 步、合成序列，非 50B GPU 训练成绩）**。每行均与 `dense_gqa` 完成 1% 预检 / 2% 累计 FLOPs 对齐。

| 排名 | 预设 | 家族 | Val BPB ↓ | Δ BPB | MQAR ↑ | 归纳 ↑ | 激活参数 |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `engram_gqa` | `memory` | 2.944 | -0.177 | 3.1% | 4.7% | 55,808 |
| 2 | `yoco` | `kv_friendly` | 3.009 | -0.112 | 20.3% | 12.5% | 49,376 |
| 3 | `moe_aux_free` | `moe` | 3.096 | -0.025 | 18.8% | 15.6% | 40,032 |
| 4 | `dense_mha` | `baseline` | 3.113 | -0.008 | 15.6% | 9.4% | 46,560 |
| 5 | `mhc` | `residual` | 3.120 | -0.001 | 4.7% | 12.5% | 38,048 |
| 6 | `dense_gqa` | `baseline` | 3.121 | +0.000 | 10.9% | 6.2% | 47,456 |
| 7 | `block_attnres` | `residual` | 3.135 | +0.013 | 17.2% | 20.3% | 45,032 |
| 8 | `loop_attnres_moe` | `looped` | 3.262 | +0.141 | 17.2% | 26.6% | 20,908 |
| 9 | `loop_engram_moe` | `looped` | 3.308 | +0.187 | 3.1% | 1.6% | 33,168 |
| 10 | `loop_prc` | `looped` | 3.368 | +0.247 | 7.8% | 12.5% | 24,480 |
| 11 | `loop_prc_moe` | `looped` | 3.396 | +0.275 | 18.8% | 7.8% | 22,816 |
| 12 | `loop_latent_moe` | `looped` | 3.406 | +0.285 | 0.0% | 20.3% | 23,456 |
| 13 | `loop_loom_moe` | `looped` | 3.477 | +0.356 | 0.0% | 4.7% | 23,968 |
| 14 | `mla` | `kv_friendly` | 3.489 | +0.368 | 0.0% | 14.1% | 38,400 |
| 15 | `loop_hybrid_kda_mla_moe` | `looped` | 3.513 | +0.392 | 18.8% | 10.9% | 26,244 |
| 16 | `dsa` | `sparse` | 3.521 | +0.400 | 18.8% | 6.2% | 31,600 |
| 17 | `t3_looped_moe` | `looped` | 3.561 | +0.440 | 0.0% | 20.3% | 27,288 |
| 18 | `loop_foil` | `looped` | 3.626 | +0.505 | 0.0% | 21.9% | 10,128 |
| 19 | `hybrid_kda_mla_3_1` | `hybrid` | 3.669 | +0.548 | 4.7% | 3.1% | 54,492 |
| 20 | `deltanet` | `linear` | 3.751 | +0.630 | 9.4% | 3.1% | 60,400 |
| 21 | `kda` | `linear` | 4.063 | +0.942 | 9.4% | 0.0% | 56,144 |
| 22 | `gdn` | `linear` | 4.138 | +1.017 | 3.1% | 0.0% | 58,096 |

[查看完整排行榜文档](https://zaychikliu.github.io/lm-hub/docs/zh-cn/results/leaderboard/) · [在观测台交互回放](https://zaychikliu.github.io/lm-hub/#leaderboard)
<!-- /generated:leaderboard -->

## 架构与机理图解

<p align="center">
  <img src="assets/five_axis_architecture.svg" alt="LM Hub 五轴模块化架构图" width="100%">
</p>

<details>
<summary><b>展开序列混合器分类与残差/优化器图解</b></summary>

<p align="center">
  <img src="assets/mixer_taxonomy.svg" alt="序列混合器分类图" width="100%">
</p>
<p align="center">
  <img src="assets/residual_and_optim.svg" alt="残差通道与矩阵优化器" width="100%">
</p>

</details>

## 快速开始

### 1. 安装与本地验证（CPU）

```bash
git clone https://github.com/ZaychikLiu/lm-hub.git && cd lm-hub
python3 -m pip install -e ".[cpu,dev]"
OMP_NUM_THREADS=1 python3 -m pytest -q
```

### 2. 成本审计、验证实验室与插件检查

```bash
python3 -m lmhub list
python3 -m lmhub audit --preset kda
python3 -m lmhub calibrate --preset stable_gdn2 --anchor dense_gqa
python3 -m lmhub conjectures --lab rope_slash_pattern_and_drope
python3 -m lmhub plugins --audit
python3 -m lmhub check-public
```

### 3. 可断点续训、事后审计与不可变账本导出

```bash
cp site.example.json site.local.json
python3 -m lmhub train --preset dense_gqa --steps 60 --out runs/dense_gqa --resume auto
python3 -m lmhub audit-run runs/dense_gqa --output audit.json
python3 -m lmhub export-run --run-dir runs/dense_gqa --run-id t0_local \
  --title "Dense GQA Local" --method-id dense_gqa --audit-path audit.json --tier T0
python3 -m lmhub export-run --check
```

### 4. 多卡 / 多机分布式启动脚本

```bash
bash launch/train_ddp.sh --preset dense_gqa --output runs/ddp_dense --resume auto
bash launch/train_fsdp2.sh --preset gdn --output runs/fsdp_gdn --resume auto
sbatch launch/slurm.sbatch
```

## 模型库（10 大家族共 143 个预设）

<details open>
<summary><b>按家族浏览架构清单</b></summary>

<!-- generated:model-zoo -->
| 家族 | 数量 | 代表预设（全部 143 项完整清单元于文档） |
|---|---:|---|
| <img src="https://img.shields.io/badge/稠密基线-5E6268?style=flat-square" alt="稠密基线"> | 4 | `dense_gqa` · `dense_mha` · `dense_full` · `mha_no_ve` |
| <img src="https://img.shields.io/badge/线性%20/%20状态空间-416590?style=flat-square" alt="线性 / 状态空间"> | 29 | `gdn` · `kda` · `deltanet` · `gla` · `mamba2` · `retnet` · (+23) |
| <img src="https://img.shields.io/badge/稀疏注意力-935661?style=flat-square" alt="稀疏注意力"> | 6 | `dsa` · `nsa` · `moba` · `qsa` · `seer` · `cobs_sparse` |
| <img src="https://img.shields.io/badge/混合架构-A85C49?style=flat-square" alt="混合架构"> | 9 | `hybrid_kda_mla_3_1` · `hybrid_gdn_full_3_1` · `deltanet_hybrid` · `gdn_hybrid_swa` · `qsa_hybrid` · `moba_hybrid` · (+3) |
| <img src="https://img.shields.io/badge/KV%20高效-3F6F65?style=flat-square" alt="KV 高效"> | 10 | `mla` · `yoco` · `yoco_pp` · `dense_mqa` · `mla_nope` · `mla_qknorm` · (+4) |
| <img src="https://img.shields.io/badge/循环深度-6F5D88?style=flat-square" alt="循环深度"> | 28 | `loop_prc` · `loop_ouro` · `loop_mor` · `loop_deeploop` · `t3_looped_moe` · `loop_fixed_recursive` · (+22) |
| <img src="https://img.shields.io/badge/残差通道-2F3C62?style=flat-square" alt="残差通道"> | 20 | `hc` · `mhc` · `attnres` · `block_attnres` · `residual_standard` · `simplehc` · (+14) |
| <img src="https://img.shields.io/badge/混合专家-52598C?style=flat-square" alt="混合专家"> | 9 | `moe_aux_free` · `latent_moe` · `moe_hash` · `moe_quantile` · `moe_mqb` · `moe_zero_top_p` · (+3) |
| <img src="https://img.shields.io/badge/外部记忆-8F5E38?style=flat-square" alt="外部记忆"> | 9 | `engram_gqa` · `memory_attn_gqa` · `xgram_gqa` · `pkm_gqa` · `ple_stem_gqa` · `cartridge_gqa` · (+3) |
| <img src="https://img.shields.io/badge/位置与修饰算子-84621C?style=flat-square" alt="位置与修饰算子"> | 19 | `dense_sssl` · `swa` · `fox` · `fix` · `wall_attn` · `multimax` · (+13) |
<!-- /generated:model-zoo -->

完整 143 项预设的五轴配置、论文编号、算力账本与工程边界见[中文模型库文档](https://zaychikliu.github.io/lm-hub/docs/zh-cn/methods/zoo/)及[交互图谱](https://zaychikliu.github.io/lm-hub/#atlas)。

</details>

## 公平评测协议核心约束

| 维度 | 规范要点 |
|---|---|
| **算力准入** | 相对基线锚点满足预检 `±1%`（受控消融 `±1.5%`）、累计 FLOPs `±2%` |
| **理论成本** | 零权重分配 `FakeTensorMode` 全算子计数，含 19 种优化器更新代理开销 |
| **三维度披露** | 同步报告 `params_total`、`params_active`、`params_effective`、每 Token KV 与固定状态字节 |
| **一致与稳定** | 线性算子 FP32 分块 vs 递归误差 `< 1e-4` + 批不变性 + 14 项训练遥测 |
| **层级诚实披露** | 当前已运行实验属于 **T0 Micro-CPU Reference（60 步）**；`T3`（`10²⁰` FLOPs）为开放认领计划 |

## 竞技场、签名 Gym 与贡献方式

1. **提出新方法或认领 T3 格子**：通过 [GitHub Issue 表单](https://github.com/ZaychikLiu/lm-hub/issues/new/choose) 预登记插件或认领 `configs/scaling/t3.json` 中的扩展单元。
2. **使用签名 Gym 沙箱测试**：调用 `python3 -m lmhub gym-demo` 或 6 个标准 MCP 工具完成算力预算锁、多步 dev 验证与 HMAC 凭据签发。
3. **审计并提交 Pull Request**：运行 `audit-run`、`export-run --check` 与 `check-public` 通过后向主仓库发起 PR，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 路线图与社区

- **`T3` 2K 规模扩展研究（`10²⁰` FLOPs）**：开放 Dense、MoE、KDA–DSA 与 Looped 四大家族 16 个网格单元，验证外推后再推进至 `T4` / `T5` 与留出测试 `C200`。
- **高性能算子后端**：逐步引入兼容严格误差闸门的 Triton / CUDA 融合内核，并与 PyTorch 参考路径对齐。
- **参与交流**：[GitHub Issues](https://github.com/ZaychikLiu/lm-hub/issues) · [Pull Requests](https://github.com/ZaychikLiu/lm-hub/pulls) · [行为准则](CODE_OF_CONDUCT.md) · [安全规范](SECURITY.md)。

## 引用

```bibtex
@software{lmhub2026,
  title   = {LM Hub: Open Compute-Matched LLM Architecture Framework and Observatory},
  author  = {{LM Hub contributors}},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/ZaychikLiu/lm-hub}
}
```

## 致谢

LM Hub 为独立重写的清洁室模块化架构与系统评测平台，致敬高效序列建模、稀疏注意力、循环计算、残差通道与公平算力对齐研究领域的诸位开源作者。项目采用 [MIT 协议](LICENSE) 发布，第三方说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
