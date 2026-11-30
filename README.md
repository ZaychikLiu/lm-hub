# LM Hub

<div align="center">

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/banner.svg" alt="LM Hub: Modular Architecture, Scaling & Systems Observatory" width="100%"></a>

<h3>The modular open-source framework, controlled ablation suite,<br>scaling law kit, and ML systems observatory for modern LLMs</h3>

<p>
<a href="https://zaychikliu.github.io/lm-hub/"><img alt="Observatory" src="https://img.shields.io/badge/Observatory-live-526B85?style=flat&amp;labelColor=EEF4F9" height="20"></a>&thinsp;
<a href="docs/README.md"><img alt="Docs" src="https://img.shields.io/badge/Docs-11%20guides-74638C?style=flat&amp;labelColor=F4F1F8" height="20"></a>&thinsp;
<a href="#quick-start"><img alt="Quick Start" src="https://img.shields.io/badge/Quick%20Start-CLI-965C66?style=flat&amp;labelColor=FBF2F3" height="20"></a>&thinsp;
<img alt="Presets 129" src="https://img.shields.io/badge/Presets-129-4D7C72?style=flat&amp;labelColor=EFF6F4" height="20">&thinsp;
<img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-526B85?style=flat&amp;labelColor=EEF4F9" height="20">&thinsp;
<a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-74638C?style=flat&amp;labelColor=F4F1F8" height="20"></a>&thinsp;
<a href="CITATION.cff"><img alt="Cite LM Hub" src="https://img.shields.io/badge/Cite-CITATION.cff-926F23?style=flat&amp;labelColor=F6F3ED" height="20"></a>&thinsp;
<img alt="English" src="https://img.shields.io/badge/English-active-526B85?style=flat" height="20">&nbsp;<a href="README.zh-CN.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-switch-EEF4F9?style=flat" height="20"></a>
</p>

</div>

**When training compute, data order, and optimizer routing are held fixed, how should a language model spend its budget?** LM Hub composes sequence mixers, positional encodings, residual highways, normalization layers, and FFN/MoE blocks along five orthogonal axes (`129` canonical presets + `8` drop-in `method.json` plugins), calibrates theoretical FLOPs/token via PyTorch dispatch hooks (`<= 1%` IsoFLOP preflight, `<= 1.5%` ablation preflight, `<= 2%` cumulative), and audits train–infer parity, scaling laws, and deployment rooflines under one reproducible protocol.

## Highlights

- **129 Presets Across 10 Architectural Families**: Dense baselines (`dense_gqa`, `dense_mha`), linear/fast-weight mixers (`deltanet`, `gdn`, `gdn2`, `stable_gdn2`, `kda`, `gla`, `gsa`, `retnet`, `hgrn2`, `mamba2`, `mamba3`, `rwkv7`, `titans`, `ttt_mlp`, `lact`, `comba`), sparse attention (`dsa`, `nsa`, `moba`, `qsa`, `seer`), hybrids (`hybrid_kda_mla_3_1`, `t3_hybrid_kda_dsa_moe`), KV-friendly designs (`mla`, `yoco`, `gva`), looped depth (`loop_ouro`, `loop_urm`, `loop_prc`, `loop_deeploop`, `loop_circle`), residual highways (`attnres`, `model_carving`, `model_carving_attnres`, `attnres_canon_abcd`, `mhc`, `msar`, `simplehc`), MoE routing policies (`moe_aux_free`, `moe_quantile`, `moe_mqb`, `moe_shared_pool`), and decoupled parametric memory (`engram_gqa`, `ple_stem_gqa`, `pkm_gqa`).
- **8 Drop-in Method Plugins**: Standalone `method.json` manifest plugins in [`lmhub/methods/`](lmhub/methods) (`attnres_canon_abcd`, `attnres_full_canon_abcd`, `gated_attention`, `gated_attention_headwise`, `inkling_rel`, `msar`, `simplehc`, `xsa`).
- **10 Controlled Ablations & 20 Verification Labs**: Controlled ablation matrices reporting parameter/cache/FLOPs alignment diagnostics (short-conv placement, hybrid ratios, attention modifiers, residuals, `AttnRes 2x2x2` factorial, MoE balancing, looped depth, 12-optimizer ablation sweep, linear & sparse families) paired with 20 deterministic CPU verification labs and Diffusion LM / RLVR / Signed Gym tracks.
- **Systems-First Deployment Models**: Context KV Wall (up to `1024K` tokens), prefill/decode crossover curves (`H100 SXM`, `B200 SXM`, `H20 96GB`, `Apple M4 Max`), 120 `(hardware, architecture)` roofline sweeps, MoE speculative-decoding union inflation, P/D disaggregation, and 3D+ parallelism sharding plans.

## The Observatory

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/observatory-preview.png" alt="LM Hub Interactive Observatory" width="100%"></a>

Six interactive workspaces rendered directly from verified exports (`benchmark_data.json` & `research_atlas.json`):
`01 Results` · `02 Leaderboard` · `03 Ablations & Labs` · `04 Scaling & Systems` · `05 Model Atlas` · `06 Docs & Playbook`.

## Verified IsoFLOP Benchmark Snapshot (Deterministic 40-Step Reference Suite)

All 14 IsoFLOP candidate runs pass strict compute admission (`rel_flops_err <= 0.63%`, within the 1% preflight bound) against the calibrated `dense_gqa` baseline:

| Preset | Family | Val BPB | Rel FLOPs Err | Admitted |
|---|---|---:|---:|:---:|
| `loop_prc` | `looped` | `6.9895` | `0.03%` | Yes |
| `engram_gqa` | `memory` | `7.1266` | `0.16%` | Yes |
| `mla` | `kv_friendly` | `7.1425` | `0.17%` | Yes |
| `yoco` | `kv_friendly` | `7.1670` | `0.05%` | Yes |
| `moe_aux_free` | `moe` | `7.1915` | `0.63%` | Yes |
| `dense_mha` | `baseline` | `7.2030` | `0.13%` | Yes |
| `dense_gqa` *(baseline)* | `baseline` | `7.2051` | `0.00%` | Anchor |
| `dsa` | `sparse` | `7.2294` | `0.09%` | Yes |
| `mhc` | `residual` | `7.2376` | `0.05%` | Yes |
| `block_attnres` | `residual` | `7.2628` | `0.03%` | Yes |

*(Synthetic CPU suite measures architectural inductive bias and compute/memory accounting over 40 steps; it is a controlled micro-benchmark, not a multi-billion-token LLM claim. Full numbers across all 14 runs live in `website/src/data/benchmark_data.json`.)*

## Quick Start

```bash
git clone https://github.com/ZaychikLiu/lm-hub.git && cd lm-hub
pip install -e ".[dev]"
python3 -m pytest -q

# Inspect presets, run compute audit/calibration, parity & benchmark suites
python3 -m lmhub list
python3 -m lmhub audit --preset hybrid_kda_mla_3_1
python3 -m lmhub calibrate --preset moe_aux_free
python3 -m lmhub parity --preset gdn
python3 -m lmhub plugins --audit
python3 -m lmhub bench --fast
python3 -m lmhub export-site --out-dir website/src/data

# Preview the Observatory web UI locally
cd website && npm install && npm run typecheck && npm run build && npm run preview
```

## Five-Axis Architecture Composition

<img src="assets/five_axis_architecture.svg" alt="Five-axis architecture diagram" width="100%">

<details open>
<summary><b>Browse architectures across all 10 families</b></summary>

| Family | Representative Models |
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

## Documentation

- [Documentation Home](docs/README.md)
- [Quick Start](docs/getting-started/quick-start.md)
- [Protocol Overview](docs/protocol/overview.md) & [Compute Calibration](docs/protocol/compute.md)
- [Model Zoo (129 Presets)](docs/methods/zoo.md) & [Drop-in Plugins](docs/methods/plugins.md)
- [Controlled Ablations (10 Suites)](docs/experiments/ablations.md) & [Verification Labs (24 Labs)](docs/experiments/verification-labs.md)
- [Roofline, KV Wall & Parallelism](docs/systems/roofline-and-parallelism.md)
- [Engineering Playbook (7 Principles & 31 Rules)](docs/guides/engineering-playbook.md)
- [Signed Research Gym](docs/arena/gym.md)
- [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md)

## Acknowledgment & License

The Observatory layout and `method.json` plugin conventions take inspiration from [NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer). Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) to cite this repository.
