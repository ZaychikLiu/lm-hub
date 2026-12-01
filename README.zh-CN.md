<div align="center">

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/banner.svg" alt="LM Hub — 零委员会架构观测台" width="100%"></a>

<h1>LM Hub — 零委员会架构观测台</h1>

<h3>等算力对齐的开源大模型架构框架、42 项数值验证实验室、<br>开放 T2-50B 与 T3 扩展计划、HMAC 签名研究 Gym 与交互式观测台</h3>

<p>
<a href="https://zaychikliu.github.io/lm-hub/"><img alt="观测台" src="https://img.shields.io/badge/%E4%BA%A4%E4%BA%92%E5%BC%8F%E8%A7%82%E6%B5%8B%E5%8F%B0-live-526B85?style=for-the-badge&amp;labelColor=EEF4F9" height="32"></a>&nbsp;
<a href="https://zaychikliu.github.io/lm-hub/docs/zh-cn/"><img alt="中文文档" src="https://img.shields.io/badge/%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-Starlight-74638C?style=for-the-badge&amp;labelColor=F4F1F8" height="32"></a>&nbsp;
<a href="#%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B"><img alt="快速开始" src="https://img.shields.io/badge/%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B-CLI%20%E4%B8%8E%E8%AE%AD%E7%BB%83-3F6F65?style=for-the-badge&amp;labelColor=EEF6F4" height="32"></a>
</p>

<p>
<a href="https://github.com/ZaychikLiu/lm-hub/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/badge/CI-verified-3F6F65?style=flat" height="20"></a>&thinsp;
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img alt="排行榜" src="https://img.shields.io/badge/T0%20%E6%8E%92%E8%A1%8C%E6%A6%9C-65%20runs-526B85?style=flat" height="20"></a>&thinsp;
<img alt="架构预设" src="https://img.shields.io/badge/%E6%9E%B6%E6%9E%84%E9%A2%84%E8%AE%BE-244-74638C?style=flat" height="20">&thinsp;
<img alt="验证实验" src="https://img.shields.io/badge/%E9%AA%8C%E8%AF%81%E5%AE%9E%E9%AA%8C%E5%AE%A4-42-965C66?style=flat" height="20">&thinsp;
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-A4CBEB?style=flat&amp;logo=python&amp;logoColor=345B86" height="20">&thinsp;
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-%E2%89%A52.5-F4AF98?style=flat&amp;logo=pytorch&amp;logoColor=9D4436" height="20">&thinsp;
<a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-E3D7F4?style=flat" height="20"></a>&thinsp;
<a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-E9EFF6?style=flat" height="20"></a>&nbsp;<img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-526B85?style=flat" height="20">
</p>

</div>

> **没有评测委员会，也不容许隐含捷径。** 本仓库的每个数字都绑定单一不可变 SHA-256 `LMConfig`、闭环 `FakeTensorMode` 算力审计、FP32 分块与递归一致性门禁，以及完整参数/缓存字节披露。
>
> **拒绝跨尺度粉饰。** 当前实测榜单仅反映确定性 **T0 Micro-CPU Reference**（`65` 个 IsoFLOP 候选、`42` 项验证实验）；生产规模 `T2-50B`（`configs/scaling/t2_50b.json`）与 `T3`（`10²⁰` FLOPs，`configs/scaling/t3.json`）在真实集群数据落盘前均严格标注为 `open`。
>
> **先验机制，后投算力。** 在相同算力预算下正面比较稠密、线性/SSM、稀疏、低 KV、残差、MoE、循环与后训练设计，让结论可证伪。

## 核心亮点

v0.5 已注册 **244 个预设、28 种优化器、16 套硬件配置、42 项验证实验与 65 个默认 IsoFLOP 候选模型**。注册代表完成规范化架构与算力核验，不代表已跑完集群训练。

- **前沿序列、位置编码与深度机制（`244` 预设 + `method.json` 插件）**——局部块注意力（`chunk_attn`）、注意力温度缩放（`irope`、`ssmax`、`yarn_mscale`）、异构局部/全局 RoPE 与 KV 共享、层级标量、`SequentialMTPModule` 多步草稿、`PoPE` + CLA/CED、`output_z_loss`、Talking-Heads muP 恒等保持以及多模态 `PatchEmbedProjector`。
- **28 种优化器与闭环等算力协议（预检 `±1%`、累计 `±2%`）**——新增 `psgd_kron`、`shampoo_hybrid`、`polar_express_hybrid`、`newton_muon`，支持 `BitNet` `apply_qk_clip`、WSD 学习率调度、变长文档边界隔离（`check_doc_boundary_isolation`）、`WeightedMixtureDataset`、`CORE-22` 评测、`SpikeForensicsTracker` 与 KV/PTQ 量化仿真。
- **RLVR、后训练、Eagle-3 解码与系统边界（`16` 套硬件档案）**——覆盖 `DPO`/`SimPO`/`ORPO`/`Implicit PRM`/`Decoupled GAE`/`OPO`、`Sampled OPD`/`Generalized JSD`/`Tail SFT`、`rsLoRA`/`DoRA`/`LoRA+`、`Eagle3DraftHead` + 树状投机验证、`BoundedPrefixCacheSimulator`、新增 `vera_rubin_nvl72` 与 `tpu_v7_ironwood`、CP 策略对比、EP All-to-All Roofline 与 Sarathi 分块好吞吐。
- **可分发算子 / TPU 后端与 CLI 工程体验**——支持矩形因果一致性检查的 `dispatch_attention` 与 `tpu_splash_attention`、XLA 分桶、可选 `--speedups exact`（`check-speedups`）、`lmhub megatron-export`、`launch/scaling/` 多机脚本、`lmhub doctor`、`lmhub diff`、`lmhub new-method`、`lmhub merge-checkpoints`、`prepare.py` 与 `Makefile`。
- **42 项确定性验证实验室、竞技场档案与签名 Gym（`lmhub/gym/`）**——配备 `BudgetLedger` 预算锁、AST 静态安检、多层隔离（`subprocess_rlimit` / Linux `bwrap` / Landlock 探测 / 非 root 加固 `Dockerfile`）与 HMAC-SHA256 防篡改凭据，并在观测台内置 `CORE-22` 任务拆解面板与步进名次跃迁图。

## 交互式观测台

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/observatory-preview.png" alt="LM Hub 观测台总览" width="100%"></a>

访问 **[zaychikliu.github.io/lm-hub](https://zaychikliu.github.io/lm-hub/)** 查看训练曲线、同步步进排行榜、验证实验详情、竞技场披露卡、五轴组合器与结构图谱，并可在 **[中文文档站](https://zaychikliu.github.io/lm-hub/docs/zh-cn/)** 查阅完整规范。

## 基准结果（T0 微型参考套）

<!-- generated:leaderboard -->
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img src="https://zaychikliu.github.io/lm-hub/docs/charts/isoflop-results-zh.svg" alt="T0 IsoFLOP 微型参考基准图" width="100%"></a>

> **Tier 披露**：下表全部运行属于 **T0 Micro-CPU Reference（60 步、合成序列，非 50B GPU 训练成绩）**。每行均与 `dense_gqa` 完成 1% 预检 / 2% 累计 FLOPs 对齐。

| 排名 | 预设 | 家族 | Val BPB ↓ | Δ BPB | MQAR ↑ | 归纳 ↑ | 激活参数 |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | [`stickbreaking_attn`](https://zaychikliu.github.io/lm-hub/#results?run=stickbreaking_attn) | `others` | 2.801 | -0.320 | 20.3% | 17.2% | 42,848 |
| 2 | [`attnres_canon_abcd`](https://zaychikliu.github.io/lm-hub/#results?run=attnres_canon_abcd) | `residual` | 2.801 | -0.320 | 20.3% | 21.9% | 45,896 |
| 3 | [`gated_attention`](https://zaychikliu.github.io/lm-hub/#results?run=gated_attention) | `others` | 2.886 | -0.235 | 18.8% | 12.5% | 47,712 |
| 4 | [`nanogpt_speedrun`](https://zaychikliu.github.io/lm-hub/#results?run=nanogpt_speedrun) | `residual` | 2.921 | -0.200 | 7.8% | 12.5% | 44,552 |
| 5 | [`engram_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=engram_gqa) | `memory` | 2.944 | -0.177 | 3.1% | 4.7% | 55,808 |
| 6 | [`gated_mla`](https://zaychikliu.github.io/lm-hub/#results?run=gated_mla) | `kv_friendly` | 2.970 | -0.151 | 20.3% | 18.8% | 39,168 |
| 7 | [`denseformer_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=denseformer_gqa) | `residual` | 2.973 | -0.148 | 9.4% | 6.2% | 46,376 |
| 8 | [`situ_glu_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=situ_glu_gqa) | `others` | 2.993 | -0.128 | 17.2% | 6.2% | 46,304 |
| 9 | [`tpa`](https://zaychikliu.github.io/lm-hub/#results?run=tpa) | `kv_friendly` | 3.000 | -0.121 | 15.6% | 28.1% | 46,880 |
| 10 | [`yoco`](https://zaychikliu.github.io/lm-hub/#results?run=yoco) | `kv_friendly` | 3.009 | -0.112 | 20.3% | 12.5% | 49,376 |
| 11 | [`attnres`](https://zaychikliu.github.io/lm-hub/#results?run=attnres) | `residual` | 3.037 | -0.084 | 7.8% | 6.2% | 43,880 |
| 12 | [`yoco_pp`](https://zaychikliu.github.io/lm-hub/#results?run=yoco_pp) | `kv_friendly` | 3.041 | -0.081 | 25.0% | 7.8% | 46,696 |
| 13 | [`parallax`](https://zaychikliu.github.io/lm-hub/#results?run=parallax) | `others` | 3.041 | -0.080 | 9.4% | 7.8% | 25,440 |
| 14 | [`laurel_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=laurel_gqa) | `residual` | 3.058 | -0.063 | 12.5% | 20.3% | 45,792 |
| 15 | [`cla_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=cla_gqa) | `kv_friendly` | 3.080 | -0.041 | 6.2% | 20.3% | 47,312 |
| 16 | [`deepseek_v3_group_moe`](https://zaychikliu.github.io/lm-hub/#results?run=deepseek_v3_group_moe) | `moe` | 3.082 | -0.039 | 20.3% | 18.8% | 40,032 |
| 17 | [`llama4_irope`](https://zaychikliu.github.io/lm-hub/#results?run=llama4_irope) | `hybrid` | 3.091 | -0.030 | 18.8% | 6.2% | 47,456 |
| 18 | [`moe_aux_free`](https://zaychikliu.github.io/lm-hub/#results?run=moe_aux_free) | `moe` | 3.096 | -0.025 | 18.8% | 15.6% | 40,032 |
| 19 | [`powlu_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=powlu_gqa) | `others` | 3.108 | -0.013 | 14.1% | 17.2% | 46,700 |
| 20 | [`dense_mha`](https://zaychikliu.github.io/lm-hub/#results?run=dense_mha) | `baseline` | 3.113 | -0.008 | 15.6% | 9.4% | 46,560 |
| 21 | [`mhc`](https://zaychikliu.github.io/lm-hub/#results?run=mhc) | `residual` | 3.120 | -0.001 | 4.7% | 12.5% | 38,048 |
| 22 | [`mamba2`](https://zaychikliu.github.io/lm-hub/#results?run=mamba2) | `linear` | 3.121 | -0.000 | 6.2% | 26.6% | 59,760 |
| 23 | [`dense_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=dense_gqa) | `baseline` | 3.121 | +0.000 | 10.9% | 6.2% | 47,456 |
| 24 | [`moe_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=moe_attnres) | `moe` | 3.134 | +0.013 | 6.2% | 9.4% | 39,144 |
| 25 | [`block_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=block_attnres) | `residual` | 3.135 | +0.013 | 17.2% | 20.3% | 45,032 |
| 26 | [`hnet_chunk_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=hnet_chunk_gqa) | `memory` | 3.202 | +0.081 | 10.9% | 6.2% | 72,065 |
| 27 | [`seer`](https://zaychikliu.github.io/lm-hub/#results?run=seer) | `sparse` | 3.211 | +0.090 | 12.5% | 6.2% | 43,360 |
| 28 | [`mhc_lite`](https://zaychikliu.github.io/lm-hub/#results?run=mhc_lite) | `residual` | 3.211 | +0.090 | 12.5% | 20.3% | 41,504 |
| 29 | [`remoe`](https://zaychikliu.github.io/lm-hub/#results?run=remoe) | `moe` | 3.215 | +0.094 | 7.8% | 9.4% | 49,248 |
| 30 | [`loop_attnres_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_attnres_moe) | `looped` | 3.262 | +0.141 | 17.2% | 26.6% | 20,908 |
| 31 | [`dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=dsa_moe) | `sparse` | 3.287 | +0.166 | 20.3% | 9.4% | 30,704 |
| 32 | [`gemma4_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=gemma4_hybrid) | `hybrid` | 3.298 | +0.177 | 17.2% | 17.2% | 44,644 |
| 33 | [`loop_engram_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_engram_moe) | `looped` | 3.308 | +0.187 | 3.1% | 1.6% | 33,168 |
| 34 | [`hymba`](https://zaychikliu.github.io/lm-hub/#results?run=hymba) | `hybrid` | 3.331 | +0.210 | 3.1% | 26.6% | 44,128 |
| 35 | [`loop_prc`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc) | `looped` | 3.368 | +0.247 | 7.8% | 12.5% | 24,480 |
| 36 | [`loop_prc_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc_moe) | `looped` | 3.396 | +0.275 | 18.8% | 7.8% | 22,816 |
| 37 | [`loop_latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_latent_moe) | `looped` | 3.406 | +0.285 | 0.0% | 20.3% | 23,456 |
| 38 | [`moba`](https://zaychikliu.github.io/lm-hub/#results?run=moba) | `sparse` | 3.476 | +0.355 | 15.6% | 17.2% | 45,088 |
| 39 | [`loop_loom_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_loom_moe) | `looped` | 3.477 | +0.356 | 0.0% | 4.7% | 23,968 |
| 40 | [`mla`](https://zaychikliu.github.io/lm-hub/#results?run=mla) | `kv_friendly` | 3.489 | +0.368 | 0.0% | 14.1% | 38,400 |
| 41 | [`mudd_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=mudd_gqa) | `residual` | 3.511 | +0.390 | 20.3% | 10.9% | 47,144 |
| 42 | [`nsa`](https://zaychikliu.github.io/lm-hub/#results?run=nsa) | `sparse` | 3.514 | +0.393 | 9.4% | 9.4% | 28,304 |
| 43 | [`dsa`](https://zaychikliu.github.io/lm-hub/#results?run=dsa) | `sparse` | 3.521 | +0.400 | 18.8% | 6.2% | 31,600 |
| 44 | [`loop_hybrid_kda_mla_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_hybrid_kda_mla_moe) | `looped` | 3.534 | +0.413 | 17.2% | 9.4% | 26,244 |
| 45 | [`latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=latent_moe) | `moe` | 3.542 | +0.421 | 0.0% | 12.5% | 42,976 |
| 46 | [`paired_head_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=paired_head_gqa) | `others` | 3.550 | +0.429 | 0.0% | 6.2% | 24,032 |
| 47 | [`t3_hybrid_kda_dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_hybrid_kda_dsa_moe) | `hybrid` | 3.555 | +0.434 | 9.4% | 1.6% | 45,784 |
| 48 | [`t3_looped_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_looped_moe) | `looped` | 3.561 | +0.440 | 0.0% | 20.3% | 27,288 |
| 49 | [`hybrid_gdn_full_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_gdn_full_3_1) | `hybrid` | 3.600 | +0.479 | 6.2% | 0.0% | 55,340 |
| 50 | [`qwen3_next_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=qwen3_next_hybrid) | `hybrid` | 3.607 | +0.486 | 1.6% | 6.2% | 49,196 |
| 51 | [`loop_foil`](https://zaychikliu.github.io/lm-hub/#results?run=loop_foil) | `looped` | 3.626 | +0.505 | 0.0% | 21.9% | 10,128 |
| 52 | [`deltanet`](https://zaychikliu.github.io/lm-hub/#results?run=deltanet) | `linear` | 3.673 | +0.552 | 6.2% | 4.7% | 59,856 |
| 53 | [`hybrid_kda_mla_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_kda_mla_3_1) | `hybrid` | 3.680 | +0.559 | 4.7% | 0.0% | 54,492 |
| 54 | [`gla`](https://zaychikliu.github.io/lm-hub/#results?run=gla) | `linear` | 3.891 | +0.770 | 6.2% | 0.0% | 62,672 |
| 55 | [`derf_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=derf_gqa) | `others` | 3.947 | +0.826 | 0.0% | 0.0% | 47,657 |
| 56 | [`momentum_deltanet`](https://zaychikliu.github.io/lm-hub/#results?run=momentum_deltanet) | `linear` | 3.960 | +0.839 | 9.4% | 4.7% | 58,624 |
| 57 | [`gdn`](https://zaychikliu.github.io/lm-hub/#results?run=gdn) | `linear` | 3.962 | +0.841 | 4.7% | 0.0% | 58,096 |
| 58 | [`k3`](https://zaychikliu.github.io/lm-hub/#results?run=k3) | `hybrid` | 4.010 | +0.889 | 0.0% | 0.0% | 44,388 |
| 59 | [`kda`](https://zaychikliu.github.io/lm-hub/#results?run=kda) | `linear` | 4.017 | +0.896 | 4.7% | 0.0% | 56,144 |
| 60 | [`mamba3`](https://zaychikliu.github.io/lm-hub/#results?run=mamba3) | `linear` | 4.041 | +0.920 | 1.6% | 0.0% | 32,176 |
| 61 | [`precond_gdn`](https://zaychikliu.github.io/lm-hub/#results?run=precond_gdn) | `linear` | 4.110 | +0.989 | 4.7% | 0.0% | 61,840 |
| 62 | [`rwkv7`](https://zaychikliu.github.io/lm-hub/#results?run=rwkv7) | `linear` | 4.143 | +1.022 | 4.7% | 0.0% | 47,568 |
| 63 | [`gka`](https://zaychikliu.github.io/lm-hub/#results?run=gka) | `linear` | 4.184 | +1.063 | 3.1% | 4.7% | 49,264 |
| 64 | [`stable_gdn2`](https://zaychikliu.github.io/lm-hub/#results?run=stable_gdn2) | `linear` | 4.303 | +1.182 | 4.7% | 3.1% | 46,064 |
| 65 | [`stable_gdn2_jproj`](https://zaychikliu.github.io/lm-hub/#results?run=stable_gdn2_jproj) | `linear` | 4.452 | +1.331 | 1.6% | 1.6% | 56,432 |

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

### 2. 成本核验、验证实验室与插件检查

```bash
python3 -m lmhub list
python3 -m lmhub audit --preset kda
python3 -m lmhub diff dense_gqa mla
python3 -m lmhub doctor --preset dense_gqa
python3 -m lmhub calibrate --preset stable_gdn2 --anchor dense_gqa
python3 -m lmhub conjectures --lab rope_slash_pattern_and_drope
python3 -m lmhub plugins --audit
python3 -m lmhub check-public
```

### 3. 可断点续训、事后核验与不可变账本导出

```bash
cp site.example.json site.local.json
python3 -m lmhub train --preset dense_gqa --steps 60 --output runs/dense_gqa --resume auto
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

## 模型库

<details open>
<summary><b>按家族浏览架构清单</b></summary>

<!-- generated:model-zoo -->
| 家族 | 数量 | 代表预设（全部 244 项完整清单元于文档） |
|---|---:|---|
| <img src="https://img.shields.io/badge/稠密基线-5E6268?style=flat-square" alt="稠密基线"> | 4 | `dense_gqa` · `dense_mha` · `dense_full` · `mha_no_ve` |
| <img src="https://img.shields.io/badge/线性%20/%20状态空间-416590?style=flat-square" alt="线性 / 状态空间"> | 52 | `gdn` · `kda` · `deltanet` · `gla` · `mamba2` · `retnet` · (+46) |
| <img src="https://img.shields.io/badge/稀疏注意力-935661?style=flat-square" alt="稀疏注意力"> | 17 | `dsa` · `nsa` · `moba` · `qsa` · `seer` · `cobs_sparse` · (+11) |
| <img src="https://img.shields.io/badge/混合架构-A85C49?style=flat-square" alt="混合架构"> | 23 | `hybrid_kda_mla_3_1` · `hybrid_gdn_full_3_1` · `deltanet_hybrid` · `gdn_hybrid_swa` · `qsa_hybrid` · `moba_hybrid` · (+17) |
| <img src="https://img.shields.io/badge/KV%20高效-3F6F65?style=flat-square" alt="KV 高效"> | 19 | `mla` · `yoco` · `yoco_pp` · `dense_mqa` · `mla_nope` · `mla_qknorm` · (+13) |
| <img src="https://img.shields.io/badge/循环深度-6F5D88?style=flat-square" alt="循环深度"> | 28 | `loop_prc` · `loop_ouro` · `loop_mor` · `loop_deeploop` · `t3_looped_moe` · `loop_fixed_recursive` · (+22) |
| <img src="https://img.shields.io/badge/残差通道-2F3C62?style=flat-square" alt="残差通道"> | 29 | `hc` · `mhc` · `attnres` · `block_attnres` · `residual_standard` · `simplehc` · (+23) |
| <img src="https://img.shields.io/badge/混合专家-52598C?style=flat-square" alt="混合专家"> | 19 | `moe_aux_free` · `latent_moe` · `moe_hash` · `moe_quantile` · `moe_mqb` · `moe_zero_top_p` · (+13) |
| <img src="https://img.shields.io/badge/外部记忆-8F5E38?style=flat-square" alt="外部记忆"> | 13 | `engram_gqa` · `memory_attn_gqa` · `xgram_gqa` · `pkm_gqa` · `ple_stem_gqa` · `cartridge_gqa` · (+7) |
| <img src="https://img.shields.io/badge/位置与修饰算子-84621C?style=flat-square" alt="位置与修饰算子"> | 40 | `dense_sssl` · `swa` · `fox` · `fix` · `wall_attn` · `multimax` · (+34) |
<!-- /generated:model-zoo -->

完整预设清单的五轴配置、论文编号、算力账本与工程边界见[中文模型库文档](https://zaychikliu.github.io/lm-hub/docs/zh-cn/methods/zoo/)及[交互图谱](https://zaychikliu.github.io/lm-hub/#atlas)。

</details>

## 公平评测协议核心约束

| 维度 | 规范要点 |
|---|---|
| **算力准入** | 相对基线锚点满足预检 `±1%`（受控消融 `±1.5%`）、累计 FLOPs `±2%` |
| **理论成本** | 零权重分配 `FakeTensorMode` 全算子计数，包含已支持优化器的更新代理开销 |
| **三维度披露** | 同步报告 `params_total`、`params_active`、`params_effective`、每 Token KV 与固定状态字节 |
| **一致与稳定** | 线性算子 FP32 分块 vs 递归误差 `< 1e-4` + 批不变性 + 训练遥测 |
| **层级诚实披露** | 当前已运行实验属于 **T0 Micro-CPU Reference（60 步）**；`T2-50B`（`configs/scaling/t2_50b.json`）与 `T3`（`10²⁰` FLOPs，`configs/scaling/t3.json`）均为开放认领计划 |

## 竞技场、签名 Gym 与贡献方式

1. **提出新方法或认领 T3 格子**，通过 [GitHub Issue 表单](https://github.com/ZaychikLiu/lm-hub/issues/new/choose) 预登记插件或认领 `configs/scaling/t3.json` 中的扩展单元。
2. **使用签名 Gym 沙箱测试**，调用 `python3 -m lmhub gym-demo` 或 标准 MCP 工具完成算力预算锁、多步 dev 验证与 HMAC 凭据签发。
3. **核验并提交 Pull Request**，运行 `audit-run`、`export-run --check` 与 `check-public` 通过后向主仓库发起 PR，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 路线图与社区

- **开放 `T2-50B` 与 `T3`（`10²⁰` FLOPs）扩展矩阵**：在 Dense、MoE、KDA–DSA 与 Looped 家族上认领实验单元（`configs/scaling/t2_50b.json`、`configs/scaling/t3.json`），结合 completeP 深度/宽度超参迁移与数据受限幂律拟合后推进至 `T4` / `T5` 与留出测试 `C200`。
- **算子与 TPU 后端**：`lmhub/backends/kernels.py` 与 `tpu_kernels.py` 提供矩形因果注意力核验、稀疏 `FlexAttention` 钩子、XLA 分桶与 `FakeTensorMode` 安全回退。
- **参与交流**：[GitHub Issues](https://github.com/ZaychikLiu/lm-hub/issues) · [Pull Requests](https://github.com/ZaychikLiu/lm-hub/pulls) · [行为准则](CODE_OF_CONDUCT.md) · [安全规范](SECURITY.md)。

## 引用

```bibtex
@software{lmhub2026,
  title   = {LM Hub: The Zero-Committee Architecture Observatory},
  author  = {{LM Hub contributors}},
  year    = {2026},
  version = {0.5.0},
  url     = {https://github.com/ZaychikLiu/lm-hub}
}
```

## 致谢

LM Hub 为独立重写的清洁室模块化架构与系统评测平台，致敬高效序列建模、稀疏注意力、循环计算、残差通道与公平算力对齐研究领域的诸位开源作者。项目采用 [MIT 协议](LICENSE) 发布，第三方说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
