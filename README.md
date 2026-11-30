<div align="center">

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/banner.svg" alt="LM Hub: Compute-Matched LLM Architecture, Scaling &amp; Systems Observatory" width="100%"></a>

<h3>An open, compute-matched LLM architecture framework, 30 numerical verification labs,<br>T3 scaling ladder, signed agent research gym, and interactive observatory</h3>

<p>
<a href="https://zaychikliu.github.io/lm-hub/"><img alt="Observatory" src="https://img.shields.io/badge/Interactive%20Observatory-live-526B85?style=for-the-badge&amp;labelColor=EEF4F9" height="32"></a>&nbsp;
<a href="https://zaychikliu.github.io/lm-hub/docs/"><img alt="Docs" src="https://img.shields.io/badge/Documentation-Starlight-74638C?style=for-the-badge&amp;labelColor=F4F1F8" height="32"></a>&nbsp;
<a href="#quick-start"><img alt="Quick Start" src="https://img.shields.io/badge/Quick%20Start-CLI%20%26%20Train-3F6F65?style=for-the-badge&amp;labelColor=EEF6F4" height="32"></a>
</p>

<p>
<a href="https://github.com/ZaychikLiu/lm-hub/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/badge/CI-verified-3F6F65?style=flat" height="20"></a>&thinsp;
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img alt="Leaderboard" src="https://img.shields.io/badge/T0%20Leaderboard-22%20runs-526B85?style=flat" height="20"></a>&thinsp;
<img alt="Presets" src="https://img.shields.io/badge/Presets-143%20across%2010%20families-74638C?style=flat" height="20">&thinsp;
<img alt="Labs" src="https://img.shields.io/badge/Verification%20Labs-30-965C66?style=flat" height="20">&thinsp;
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-A4CBEB?style=flat&amp;logo=python&amp;logoColor=345B86" height="20">&thinsp;
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-%E2%89%A52.5-F4AF98?style=flat&amp;logo=pytorch&amp;logoColor=9D4436" height="20">&thinsp;
<a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-E3D7F4?style=flat" height="20"></a>&thinsp;
<img alt="English" src="https://img.shields.io/badge/English-526B85?style=flat" height="20">&nbsp;<a href="README.zh-CN.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-E9EFF6?style=flat" height="20"></a>
</p>

</div>

**When training compute is fixed, how should a language model spend it?** LM Hub provides one shared five-axis architecture shell (`ModularLM`), preflight `FakeTensorMode` FLOPs accounting across 19 optimizers, 30 deterministic numerical/mechanism verification labs, an open 16-cell `T3` (`10²⁰` FLOPs) scaling specification, an HMAC-signed research gym for autonomous coding agents, and a bilingual browser Observatory.

## Highlights

- **143 canonical presets across 10 architecture families + 8 drop-in `method.json` plugins** — dense attention baselines, linear/SSM recurrences, sparse block attention, hybrids, KV-friendly latents, looped depth, multi-stream residuals, MoE routing, Looped-MoE & cross-axis compositions, external associative memory, and positional/output modifiers (`LMHUB_METHOD_PATHS` external extension ready).
- **Compute-matched protocol (`±1%` preflight, `±2%` cumulative)** — zero-allocation `FakeTensorMode` cost auditing reporting both `algorithmic_top_k` and `executed_reference` FLOPs, triple-alignment disclosure (total params, active params, dense-equivalent & effective params, effective depth, KV/fixed state bytes), FP32 chunkwise-vs-recurrent parity (`< 1e-4`), and 14-metric health telemetry.
- **30 deterministic verification labs & 14 triple-aligned ablation suites** — covering Looped-MoE router specialization vs collapse, KV augmentation idempotence, depth stability across residual highways, Householder $\beta < 2$ stability, causal quantization leakage, Expert-Choice vs bidirectional DLM leakage, `QKVO-RoPE` placement, optimizer angular LR control, `Model Carving`, and multi-epoch DLM/RLVR tracks.
- **16 open `T3` (`10²⁰` FLOPs) scaling cells + 10-GPU analytical systems roofline** — 12-architecture long-context KV walls, prefill/decode crossovers, P/D disaggregation, speculative decoding MoE inflation, and 3D+ sharding plans.
- **Arena disclosure cards (`L0–L3`) & Signed Research Gym (`lmhub/gym/`)** — budget-metered `BudgetLedger`, AST-screened sandboxed plugin execution (`subprocess_rlimit` / Linux `bwrap`), and HMAC-SHA256 evidence receipts.

## The Observatory

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/observatory-preview.png" alt="LM Hub Observatory: Pareto Constellation, Learning Curves, Leaderboard, 30 Labs, Arena & Gym, T3 Scaling & Model Atlas" width="100%"></a>

Explore IsoFLOP learning curves, synchronized step replay with FLIP rank animations, all 30 verification labs, Arena disclosures, interactive 5-axis cost composition, and clickable per-family architecture diagrams directly at **[zaychikliu.github.io/lm-hub](https://zaychikliu.github.io/lm-hub/)** and **[zaychikliu.github.io/lm-hub/docs](https://zaychikliu.github.io/lm-hub/docs/)**.

## Results (T0 Micro-CPU Reference)

<!-- generated:leaderboard -->
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img src="assets/isoflop-results-en.svg" alt="T0 IsoFLOP Micro-CPU Benchmark Results" width="100%"></a>

> **Tier disclosure**: All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks; not full-scale 50B GPU pretraining)**, matched within 1% preflight / 2% cumulative FLOPs.

| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params |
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

[Full T0 leaderboard](https://zaychikliu.github.io/lm-hub/docs/results/leaderboard/) · [Interactive training replay](https://zaychikliu.github.io/lm-hub/#leaderboard)
<!-- /generated:leaderboard -->

## Architecture & Mechanism Overview

<p align="center">
  <img src="assets/five_axis_architecture.svg" alt="LM Hub 5-Axis Modular Architecture" width="100%">
</p>

<details>
<summary><b>Mixer taxonomy &amp; residual/optimizer visual guides</b></summary>

<p align="center">
  <img src="assets/mixer_taxonomy.svg" alt="Sequence Mixer Taxonomy" width="100%">
</p>
<p align="center">
  <img src="assets/residual_and_optim.svg" alt="Residual Highways and Matrix Optimizers" width="100%">
</p>

</details>

## Quick Start

### 1. Install & Verify Locally (CPU)

```bash
git clone https://github.com/ZaychikLiu/lm-hub.git && cd lm-hub
python3 -m pip install -e ".[cpu,dev]"
OMP_NUM_THREADS=1 python3 -m pytest -q
```

### 2. Inspect Cost Audits, Labs & Plugins

```bash
python3 -m lmhub list
python3 -m lmhub audit --preset kda
python3 -m lmhub calibrate --preset stable_gdn2 --anchor dense_gqa
python3 -m lmhub conjectures --lab rope_slash_pattern_and_drope
python3 -m lmhub plugins --audit
python3 -m lmhub check-public
```

### 3. Train, Audit & Export Immutable Ledgers

```bash
cp site.example.json site.local.json   # configure optional local checkpoints/data paths
python3 -m lmhub train --preset dense_gqa --steps 60 --out runs/dense_gqa --resume auto
python3 -m lmhub audit-run runs/dense_gqa --output audit.json
python3 -m lmhub export-run --run-dir runs/dense_gqa --run-id t0_local \
  --title "Dense GQA Local" --method-id dense_gqa --audit-path audit.json --tier T0
python3 -m lmhub export-run --check
```

### 4. Multi-GPU Distributed Launchers

```bash
bash launch/train_ddp.sh --preset dense_gqa --output runs/ddp_dense --resume auto
bash launch/train_fsdp2.sh --preset gdn --output runs/fsdp_gdn --resume auto
sbatch launch/slurm.sbatch
```

## Model Zoo (143 Presets across 10 Families)

<details open>
<summary><b>Browse architectures by family</b></summary>

<!-- generated:model-zoo -->
| Family | Count | Representative Presets (all 143 in Docs) |
|---|---:|---|
| <img src="https://img.shields.io/badge/Baseline-5E6268?style=flat-square" alt="Baseline"> | 4 | `dense_gqa` · `dense_mha` · `dense_full` · `mha_no_ve` |
| <img src="https://img.shields.io/badge/Linear%20/%20SSM-416590?style=flat-square" alt="Linear / SSM"> | 29 | `gdn` · `kda` · `deltanet` · `gla` · `mamba2` · `retnet` · (+23) |
| <img src="https://img.shields.io/badge/Sparse-935661?style=flat-square" alt="Sparse"> | 6 | `dsa` · `nsa` · `moba` · `qsa` · `seer` · `cobs_sparse` |
| <img src="https://img.shields.io/badge/Hybrid-A85C49?style=flat-square" alt="Hybrid"> | 9 | `hybrid_kda_mla_3_1` · `hybrid_gdn_full_3_1` · `deltanet_hybrid` · `gdn_hybrid_swa` · `qsa_hybrid` · `moba_hybrid` · (+3) |
| <img src="https://img.shields.io/badge/KV-Friendly-3F6F65?style=flat-square" alt="KV-Friendly"> | 10 | `mla` · `yoco` · `yoco_pp` · `dense_mqa` · `mla_nope` · `mla_qknorm` · (+4) |
| <img src="https://img.shields.io/badge/Looped-6F5D88?style=flat-square" alt="Looped"> | 28 | `loop_prc` · `loop_ouro` · `loop_mor` · `loop_deeploop` · `t3_looped_moe` · `loop_fixed_recursive` · (+22) |
| <img src="https://img.shields.io/badge/Residual-2F3C62?style=flat-square" alt="Residual"> | 20 | `hc` · `mhc` · `attnres` · `block_attnres` · `residual_standard` · `simplehc` · (+14) |
| <img src="https://img.shields.io/badge/MoE-52598C?style=flat-square" alt="MoE"> | 9 | `moe_aux_free` · `latent_moe` · `moe_hash` · `moe_quantile` · `moe_mqb` · `moe_zero_top_p` · (+3) |
| <img src="https://img.shields.io/badge/Memory-8F5E38?style=flat-square" alt="Memory"> | 9 | `engram_gqa` · `memory_attn_gqa` · `xgram_gqa` · `pkm_gqa` · `ple_stem_gqa` · `cartridge_gqa` · (+3) |
| <img src="https://img.shields.io/badge/Modifiers%20&%20PE-84621C?style=flat-square" alt="Modifiers & PE"> | 19 | `dense_sssl` · `swa` · `fox` · `fix` · `wall_attn` · `multimax` · (+13) |
<!-- /generated:model-zoo -->

Papers, 5-axis configurations, audited FLOPs/state footprints, and design caveats live in the [Model Zoo Docs](https://zaychikliu.github.io/lm-hub/docs/methods/zoo/) and [Interactive Atlas](https://zaychikliu.github.io/lm-hub/#atlas).

</details>

## The Protocol at a Glance

| Axis / Control | Contract |
|---|---|
| **Admission** | Calibrated within `±1%` preflight (`1.5%` for controlled ablations) and `±2%` cumulative FLOPs against anchor |
| **Compute Audit** | Zero-allocation `FakeTensorMode` trace covering forward, backward, and optimizer update proxies (19 optimizers) |
| **Disclosure** | Reports `params_total`, `params_active`, `params_effective`, `kv_or_state_bytes_per_token`, and `fixed_state_bytes` side by side |
| **Train–Infer Parity** | Canonical FP32 chunkwise-vs-recurrent `max_abs_diff < 1e-4` plus batch-invariance & quantization checks |
| **Tiers** | Current empirical runs = **T0 Micro-CPU Reference (60 steps)**; large-scale `T3` (`10²⁰` FLOPs, 16 cells) = open for claims |

## Arena, Signed Gym & Contributing

1. **Add a method or claim a T3 cell**: Open an [Issue Form](https://github.com/ZaychikLiu/lm-hub/issues/new/choose) to preregister your plugin or `T3` cell (`configs/scaling/t3.json`).
2. **Test under the Signed Gym (`lmhub/gym/`)**: Use `python3 -m lmhub gym-demo` or the 6 MCP-compatible tools (`list_methods`, `audit_candidate`, `calibrate_candidate`, `submit_candidate_run`, `verify_evidence`, `get_budget`).
3. **Export & Submit a PR**: Audit with `lmhub audit-run`, export with `lmhub export-run`, run `lmhub check-public`, and open a Pull Request following [CONTRIBUTING.md](CONTRIBUTING.md).

See [Arena Overview](https://zaychikliu.github.io/lm-hub/docs/arena/overview/) and [`docs/public/arena/card.template.json`](docs/public/arena/card.template.json).

## Roadmap & Community

- **T3 2K Scaling Sweep (`10²⁰` FLOPs)**: 16 open cells across Dense, MoE, KDA–DSA, and Looped families (`configs/scaling/t3.json`) before advancing to `T4` / `T5` / held-out `C200`.
- **Kernel Backends**: Integrating fused Triton / CUDA linear-attention and sparse kernels with bit-exact parity gates against the PyTorch reference backend.
- **Discussions & Contributions**: [GitHub Issues](https://github.com/ZaychikLiu/lm-hub/issues) · [GitHub Pull Requests](https://github.com/ZaychikLiu/lm-hub/pulls) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security Policy](SECURITY.md).

## Citation

```bibtex
@software{lmhub2026,
  title   = {LM Hub: Open Compute-Matched LLM Architecture Framework and Observatory},
  author  = {{LM Hub contributors}},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/ZaychikLiu/lm-hub}
}
```

## Acknowledgments

LM Hub is a clean-room modular research framework and benchmark observatory inspired by open research across efficient sequence modeling, sparse attention, looped computation, residual highways, matrix optimizers, and fair compute-matched evaluation protocols. Released under the [MIT License](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
