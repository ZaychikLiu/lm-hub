# LM Hub

<div align="center">

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/banner.svg" alt="LM Hub：大模型架构、缩放律与系统评测观测台" width="100%"></a>

<h3>模块化开源大模型框架、受控消融套件、<br>缩放律实验平台与系统推理边界观测台</h3>

<p>
<a href="https://zaychikliu.github.io/lm-hub/"><img alt="观测台" src="https://img.shields.io/badge/%E8%A7%82%E6%B5%8B%E5%8F%B0-%E5%9C%A8%E7%BA%BF-526B85?style=flat&amp;labelColor=EEF4F9" height="20"></a>&thinsp;
<a href="docs/README.md"><img alt="文档" src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3-11%20%E7%AF%87-74638C?style=flat&amp;labelColor=F4F1F8" height="20"></a>&thinsp;
<a href="#快速开始"><img alt="快速开始" src="https://img.shields.io/badge/%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B-CLI-965C66?style=flat&amp;labelColor=FBF2F3" height="20"></a>&thinsp;
<img alt="预设 129" src="https://img.shields.io/badge/%E9%A2%84%E8%AE%BE-129-4D7C72?style=flat&amp;labelColor=EFF6F4" height="20">&thinsp;
<img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-526B85?style=flat&amp;labelColor=EEF4F9" height="20">&thinsp;
<a href="LICENSE"><img alt="MIT 许可" src="https://img.shields.io/badge/License-MIT-74638C?style=flat&amp;labelColor=F4F1F8" height="20"></a>&thinsp;
<a href="CITATION.cff"><img alt="引用格式" src="https://img.shields.io/badge/Cite-CITATION.cff-926F23?style=flat&amp;labelColor=F6F3ED" height="20"></a>&thinsp;
<a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-switch-EEF4F9?style=flat" height="20"></a>&nbsp;<img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-%E5%BD%93%E5%89%8D-526B85?style=flat" height="20">
</p>

</div>

**当训练预算、数据顺序与优化器参数角色全部固定时，语言模型应该把算力花在何处？** LM Hub 将序列混合器、位置编码、残差通道、归一化与 FFN/MoE 拆解为正交五轴（覆盖 `129` 个标准架构预设与 `8` 个基于 `method.json` 清单协议的即插即用插件），通过 PyTorch 算子级 dispatch hook 校准理论 FLOPs/token（IsoFLOP 预检 `<= 1%`、消融套件预检 `<= 1.5%`、累计 `<= 2%`），并在同一套可复现协议下统一审计训练-推理一致性、缩放律迁移与部署推理边界。

## 核心亮点

- **10 大家族共 129 个规范预设**：涵盖稠密基线（`dense_gqa`、`dense_mha`）、线性递归与快权重（`deltanet`、`gdn`、`gdn2`、`stable_gdn2`、`kda`、`gla`、`gsa`、`retnet`、`hgrn2`、`mamba2`、`mamba3`、`rwkv7`、`titans`、`ttt_mlp`、`lact`、`comba`）、稀疏注意力（`dsa`、`nsa`、`moba`、`qsa`、`seer`）、混合架构（`hybrid_kda_mla_3_1`、`t3_hybrid_kda_dsa_moe`）、KV 压缩（`mla`、`yoco`、`gva`）、循环深度（`loop_ouro`、`loop_urm`、`loop_prc`、`loop_deeploop`、`loop_circle`）、残差通道（`attnres`、`model_carving`、`model_carving_attnres`、`attnres_canon_abcd`、`mhc`、`msar`、`simplehc`）、MoE 路由策略（`moe_aux_free`、`moe_quantile`、`moe_mqb`、`moe_shared_pool`）与外部记忆（`engram_gqa`、`ple_stem_gqa`、`pkm_gqa`）。
- **8 个即插即用方法插件**：基于 `method.json` 清单协议，位于 [`lmhub/methods/`](lmhub/methods)（`attnres_canon_abcd`、`attnres_full_canon_abcd`、`gated_attention`、`gated_attention_headwise`、`inkling_rel`、`msar`、`simplehc`、`xsa`）。
- **10 组受控消融、24 项验证实验与垂直赛道**：包含短卷积位置、混布比例、残差机制、`AttnRes 2x2x2` 全因子、MoE 均衡策略、循环深度对齐与 12 种优化器消融矩阵，并配套 24 项 CPU 可直接复现的确定性验证实验以及扩散语言模型（DLM）/ RLVR / Signed Gym 赛道。
- **面向真实推理的系统边界建模**：最高 `1024K` 上下文 KV 显存墙、`H100 SXM` / `B200 SXM` / `H20 96GB` / `Apple M4 Max` 预填充/解码拐点、120 组（10 硬件 × 12 架构）Roofline 扫描、MoE 投机解码并集膨胀、P/D 分离与 3D+ 并行显存切分模型。

## 交互式观测台

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/observatory-preview.png" alt="LM Hub 交互式观测台预览" width="100%"></a>

由真实导出的 `benchmark_data.json` 与 `research_atlas.json` 驱动，包含六个交互式工作区：
`01 基准结果` · `02 排行榜` · `03 消融与实验` · `04 缩放与系统` · `05 模型图谱` · `06 文档与手册`。

## 实测 IsoFLOP 基准快照（40 步确定性对照套件）

全部 14 个 IsoFLOP 候选运行均相对 `dense_gqa` 基线通过等算力准入（`rel_flops_err <= 0.63%`，严格满足 1% 预检容差）：

| 预设 | 家族 | Val BPB | 相对算力误差 | 准入 |
|---|---|---:|---:|:---:|
| `loop_prc` | `looped` | `6.9895` | `0.03%` | 通过 |
| `engram_gqa` | `memory` | `7.1266` | `0.16%` | 通过 |
| `mla` | `kv_friendly` | `7.1425` | `0.17%` | 通过 |
| `yoco` | `kv_friendly` | `7.1670` | `0.05%` | 通过 |
| `moe_aux_free` | `moe` | `7.1915` | `0.63%` | 通过 |
| `dense_mha` | `baseline` | `7.2030` | `0.13%` | 通过 |
| `dense_gqa` *（基线）* | `baseline` | `7.2051` | `0.00%` | 锚点 |
| `dsa` | `sparse` | `7.2294` | `0.09%` | 通过 |
| `mhc` | `residual` | `7.2376` | `0.05%` | 通过 |
| `block_attnres` | `residual` | `7.2628` | `0.03%` | 通过 |

*（说明：CPU 参考套件用于受控微基准与算力/显存对齐核验，并非大规模预训练结论。完整 14 组指标与曲线见 `website/src/data/benchmark_data.json`。）*

## 快速开始

```bash
git clone https://github.com/ZaychikLiu/lm-hub.git && cd lm-hub
pip install -e ".[dev]"
python3 -m pytest -q

# 查询架构预设、执行算力审计与校准、前向一致性检查及导出观测台数据
python3 -m lmhub list
python3 -m lmhub audit --preset hybrid_kda_mla_3_1
python3 -m lmhub calibrate --preset moe_aux_free
python3 -m lmhub parity --preset gdn
python3 -m lmhub plugins --audit
python3 -m lmhub bench --fast
python3 -m lmhub export-site --out-dir website/src/data

# 本地构建并预览观测台网页
cd website && npm install && npm run typecheck && npm run build && npm run preview
```

## 五轴架构组合结构

<img src="assets/five_axis_architecture.svg" alt="五轴架构组合图解" width="100%">

<details open>
<summary><b>按 10 大家族浏览代表架构预设</b></summary>

| 家族 | 代表预设 ID |
|---|---|
| `baseline` | `dense_gqa` · `dense_mha` · `dense_full` · `mha_no_ve` |
| `linear` | `deltanet` · `gdn` · `gdn2` · `kda` · `gla` · `gsa` · `retnet` · `hgrn2` · `mamba2` · `mamba3` · `rwkv7` · `titans` · `ttt_linear` · `ttt_mlp` · `lact` · `comba` · `mesanet` |
| `sparse` | `dsa` · `nsa` · `moba` · `qsa` · `seer` · `cobs_sparse` |
| `hybrid` | `gdn_hybrid` · `kda_hybrid` · `hybrid_gdn_full_3_1` · `hybrid_kda_mla_3_1` · `t3_hybrid_kda_dsa_moe` |
| `kv_friendly` | `mla` · `mla_nope` · `mla_qknorm` · `gva` · `yoco` · `yoco_pp` · `mova` · `kv_mirror` |
| `looped` | `loop_prc` · `loop_ouro` · `loop_huginn` · `loop_deeploop` · `loop_ut_act` · `loop_circle` · `loop_plt` · `loop_discoloop` · `loop_mor` |
| `residual` | `attnres` · `block_attnres` · `attnres_canon_abcd` · `attnres_full_canon_abcd` · `hc` · `mhc` · `msar` · `simplehc` · `mhar` |
| `moe` | `moe_aux_free` · `latent_moe` · `moe_quantile` · `moe_mqb` · `moe_hash` · `moe_shared_pool` · `moe_zero_top_p` |
| `memory` | `engram_gqa` · `ple_stem_gqa` · `xgram_gqa` · `pkm_gqa` · `cartridge_gqa` · `memory_attn_gqa` |
| `others` | `drope_gqa` · `grape_gqa` · `rope2d_gqa` · `fox` · `swa` · `diff_attn_v2_gqa` · `xsa` · `gated_attention` · `inkling_rel` |

</details>

## 文档导航与开源协议

- [文档总览](docs/README.md)
- [快速开始](docs/getting-started/quick-start.md)
- [公平评测协议](docs/protocol/overview.md) 与 [算力审计与校准](docs/protocol/compute.md)
- [模型图谱（129 预设）](docs/methods/zoo.md) 与 [即插即用插件（8 个）](docs/methods/plugins.md)
- [受控消融（10 组）](docs/experiments/ablations.md) 与 [验证实验室（24 项）](docs/experiments/verification-labs.md)
- [Roofline、KV 墙与 3D+ 并行](docs/systems/roofline-and-parallelism.md)
- [工程实践手册（7 原则与 31 规范）](docs/guides/engineering-playbook.md)
- [签名研究 Gym](docs/arena/gym.md)
- [贡献指南](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md) · [安全策略](SECURITY.md)

观测台界面组织与 `method.json` 插件清单规范借鉴并致敬 [NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer)。本项目基于 [MIT License](LICENSE) 开源，引用格式见 [CITATION.cff](CITATION.cff)。
