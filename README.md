<div align="center">

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/banner.svg" alt="LM Hub — The Zero-Committee Architecture Observatory" width="100%"></a>

<h1>LM Hub — The Zero-Committee Architecture Observatory</h1>

<h3>Compute-matched LLM architecture framework, 42 numerical verification labs,<br>open T2-50B &amp; T3 scaling plans, signed research gym, and interactive observatory</h3>

<p>
<a href="https://zaychikliu.github.io/lm-hub/"><img alt="Observatory" src="https://img.shields.io/badge/Interactive%20Observatory-live-526B85?style=for-the-badge&amp;labelColor=EEF4F9" height="32"></a>&nbsp;
<a href="https://zaychikliu.github.io/lm-hub/docs/"><img alt="Docs" src="https://img.shields.io/badge/Documentation-Starlight-74638C?style=for-the-badge&amp;labelColor=F4F1F8" height="32"></a>&nbsp;
<a href="#quick-start"><img alt="Quick Start" src="https://img.shields.io/badge/Quick%20Start-CLI%20%26%20Train-3F6F65?style=for-the-badge&amp;labelColor=EEF6F4" height="32"></a>
</p>

<p>
<a href="https://github.com/ZaychikLiu/lm-hub/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/badge/CI-verified-3F6F65?style=flat" height="20"></a>&thinsp;
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img alt="Leaderboard" src="https://img.shields.io/badge/T0%20Leaderboard-65%20runs-526B85?style=flat" height="20"></a>&thinsp;
<img alt="Presets" src="https://img.shields.io/badge/Presets-244-74638C?style=flat" height="20">&thinsp;
<img alt="Labs" src="https://img.shields.io/badge/Verification%20Labs-42-965C66?style=flat" height="20">&thinsp;
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-A4CBEB?style=flat&amp;logo=python&amp;logoColor=345B86" height="20">&thinsp;
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-%E2%89%A52.5-F4AF98?style=flat&amp;logo=pytorch&amp;logoColor=9D4436" height="20">&thinsp;
<a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-E3D7F4?style=flat" height="20"></a>&thinsp;
<img alt="English" src="https://img.shields.io/badge/English-526B85?style=flat" height="20">&nbsp;<a href="README.zh-CN.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-E9EFF6?style=flat" height="20"></a>
</p>

</div>

> **No benchmark committee. No silent shortcuts.** Every number binds one frozen SHA-256 `LMConfig` spec to fail-closed `FakeTensorMode` FLOPs accounting, FP32 chunk-vs-recurrent parity gates, and side-by-side parameter/cache disclosure.
>
> **Zero cross-scale pretense.** Current empirical tables report deterministic **T0 Micro-CPU Reference** (`65` IsoFLOP candidates, `42` verification labs) only; production-scale `T2-50B` (`configs/scaling/t2_50b.json`) and `T3` (`10²⁰` FLOPs, `configs/scaling/t3.json`) cells remain strictly `open` until real cluster runs land.
>
> **Mechanisms before hype.** Compare dense, linear/SSM, sparse, KV-friendly, residual, MoE, looped, and post-training designs on matched compute before committing GPU hours.

## Highlights

Version 0.5 registers **244 presets, 28 optimizers, 16 hardware profiles, 42 verification labs, and 65 default IsoFLOP candidates**. Preset registration establishes audited mechanism specifications, not completed cluster benchmarks.

- **Frontier sequence, positional &amp; depth mechanisms (`244` presets + `method.json` plugins)** — chunked local attention (`chunk_attn`), attention temperature scaling (`irope`, `ssmax`, `yarn_mscale`), heterogeneous local/global RoPE &amp; KV-equal sharing, layer scalars, `SequentialMTPModule` drafting, `PoPE` + CLA/CED, `output_z_loss`, talking-heads muP stability, and multimodal `PatchEmbedProjector`.
- **28 optimizers &amp; fail-closed compute protocol (`±1%` preflight, `±2%` cumulative)** — adds `psgd_kron`, `shampoo_hybrid`, `polar_express_hybrid`, and `newton_muon`, `BitNet` `apply_qk_clip`, WSD LR schedules, varlen document-boundary isolation, `WeightedMixtureDataset`, `CORE-22` eval (`core_eval.py`), `SpikeForensicsTracker`, KV-cache quantization, and PTQ simulation.
- **RLVR, post-training, Eagle-3 decoding &amp; systems ceilings (`16` hardware profiles)** — `DPO`, `SimPO`, `ORPO`, `Implicit PRM`, `Decoupled GAE`, `OPO`, `Sampled OPD`, `Generalized JSD`, `Tail SFT`, `rsLoRA`/`DoRA`/`LoRA+`, `Eagle3DraftHead` TTT unroll + tree speculative verification, `BoundedPrefixCacheSimulator`, `vera_rubin_nvl72` &amp; `tpu_v7_ironwood`, CP strategy comparison, EP all-to-all roofline, and Sarathi chunked goodput.
- **Dispatchable kernel &amp; TPU stack + developer CLI UX** — `dispatch_attention` (rectangular causal parity + `FakeTensorMode` reference safety), `tpu_splash_attention` + XLA bucket padding, opt-in `--speedups exact` (`check-speedups`), `lmhub megatron-export`, `launch/scaling/`, `lmhub doctor`, `lmhub diff`, `lmhub new-method`, `lmhub merge-checkpoints`, `prepare.py`, and `Makefile` workflows.
- **42 deterministic verification labs, Arena cards &amp; Signed Research Gym (`lmhub/gym/`)** — budget-metered `BudgetLedger`, AST-screened child sandbox (`subprocess_rlimit` / Linux `bwrap` / Landlock probe / hardened Docker `Dockerfile`), HMAC-SHA256 receipts, plus an interactive `CORE-22` breakdown &amp; rank trajectory delta view in the Observatory.

## The Observatory

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/observatory-preview.png" alt="LM Hub Observatory: Pareto Constellation, Learning Curves, Leaderboard, Verification Labs, Arena & Gym, T3 Scaling & Model Atlas" width="100%"></a>

Explore IsoFLOP learning curves, synchronized step replay with FLIP rank animations, verification labs, Arena disclosures, interactive 5-axis cost composition, and clickable per-family architecture diagrams directly at **[zaychikliu.github.io/lm-hub](https://zaychikliu.github.io/lm-hub/)** and **[zaychikliu.github.io/lm-hub/docs](https://zaychikliu.github.io/lm-hub/docs/)**.

## Results (T0 Micro-CPU Reference)

<!-- generated:leaderboard -->
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img src="https://zaychikliu.github.io/lm-hub/docs/charts/isoflop-results-en.svg" alt="T0 IsoFLOP Micro-CPU Benchmark Results" width="100%"></a>

> **Tier disclosure**: All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks; not full-scale 50B GPU pretraining)**, matched within 1% preflight / 2% cumulative FLOPs.

| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params |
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
python3 -m lmhub diff dense_gqa mla
python3 -m lmhub doctor --preset dense_gqa
python3 -m lmhub calibrate --preset stable_gdn2 --anchor dense_gqa
python3 -m lmhub conjectures --lab rope_slash_pattern_and_drope
python3 -m lmhub plugins --audit
python3 -m lmhub check-public
```

### 3. Train, Audit & Export Immutable Ledgers

```bash
cp site.example.json site.local.json   # configure optional local checkpoints/data paths
python3 -m lmhub train --preset dense_gqa --steps 60 --output runs/dense_gqa --resume auto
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

## Model Zoo

<details open>
<summary><b>Browse architectures by family</b></summary>

<!-- generated:model-zoo -->
| Family | Count | Representative Presets (all 244 in Docs) |
|---|---:|---|
| <img src="https://img.shields.io/badge/Baseline-5E6268?style=flat-square" alt="Baseline"> | 4 | `dense_gqa` · `dense_mha` · `dense_full` · `mha_no_ve` |
| <img src="https://img.shields.io/badge/Linear%20/%20SSM-416590?style=flat-square" alt="Linear / SSM"> | 52 | `gdn` · `kda` · `deltanet` · `gla` · `mamba2` · `retnet` · (+46) |
| <img src="https://img.shields.io/badge/Sparse-935661?style=flat-square" alt="Sparse"> | 17 | `dsa` · `nsa` · `moba` · `qsa` · `seer` · `cobs_sparse` · (+11) |
| <img src="https://img.shields.io/badge/Hybrid-A85C49?style=flat-square" alt="Hybrid"> | 23 | `hybrid_kda_mla_3_1` · `hybrid_gdn_full_3_1` · `deltanet_hybrid` · `gdn_hybrid_swa` · `qsa_hybrid` · `moba_hybrid` · (+17) |
| <img src="https://img.shields.io/badge/KV-Friendly-3F6F65?style=flat-square" alt="KV-Friendly"> | 19 | `mla` · `yoco` · `yoco_pp` · `dense_mqa` · `mla_nope` · `mla_qknorm` · (+13) |
| <img src="https://img.shields.io/badge/Looped-6F5D88?style=flat-square" alt="Looped"> | 28 | `loop_prc` · `loop_ouro` · `loop_mor` · `loop_deeploop` · `t3_looped_moe` · `loop_fixed_recursive` · (+22) |
| <img src="https://img.shields.io/badge/Residual-2F3C62?style=flat-square" alt="Residual"> | 29 | `hc` · `mhc` · `attnres` · `block_attnres` · `residual_standard` · `simplehc` · (+23) |
| <img src="https://img.shields.io/badge/MoE-52598C?style=flat-square" alt="MoE"> | 19 | `moe_aux_free` · `latent_moe` · `moe_hash` · `moe_quantile` · `moe_mqb` · `moe_zero_top_p` · (+13) |
| <img src="https://img.shields.io/badge/Memory-8F5E38?style=flat-square" alt="Memory"> | 13 | `engram_gqa` · `memory_attn_gqa` · `xgram_gqa` · `pkm_gqa` · `ple_stem_gqa` · `cartridge_gqa` · (+7) |
| <img src="https://img.shields.io/badge/Modifiers%20&%20PE-84621C?style=flat-square" alt="Modifiers & PE"> | 40 | `dense_sssl` · `swa` · `fox` · `fix` · `wall_attn` · `multimax` · (+34) |
<!-- /generated:model-zoo -->

Papers, 5-axis configurations, audited FLOPs/state footprints, and design caveats live in the [Model Zoo Docs](https://zaychikliu.github.io/lm-hub/docs/methods/zoo/) and [Interactive Atlas](https://zaychikliu.github.io/lm-hub/#atlas).

</details>

## The Protocol at a Glance

| Axis / Control | Contract |
|---|---|
| **Admission** | Calibrated within `±1%` preflight (`1.5%` for controlled ablations) and `±2%` cumulative FLOPs against anchor |
| **Compute Audit** | Zero-allocation `FakeTensorMode` trace covering forward, backward, and optimizer update proxies (supported optimizers) |
| **Disclosure** | Reports `params_total`, `params_active`, `params_effective`, `kv_or_state_bytes_per_token`, and `fixed_state_bytes` side by side |
| **Train–Infer Parity** | Canonical FP32 chunkwise-vs-recurrent `max_abs_diff < 1e-4` plus batch-invariance & quantization checks |
| **Tiers** | Current empirical runs = **T0 Micro-CPU Reference (60 steps)**; `T2-50B` (`configs/scaling/t2_50b.json`) &amp; `T3` (`10²⁰` FLOPs, `configs/scaling/t3.json`) = open for claims |

## Arena, Signed Gym & Contributing

1. **Add a method or claim a T3 cell**: Open an [Issue Form](https://github.com/ZaychikLiu/lm-hub/issues/new/choose) to preregister your plugin or `T3` cell (`configs/scaling/t3.json`).
2. **Test under the Signed Gym (`lmhub/gym/`)**: Use `python3 -m lmhub gym-demo` or the MCP-compatible tools (`list_methods`, `audit_candidate`, `calibrate_candidate`, `submit_candidate_run`, `verify_evidence`, `get_budget`).
3. **Export & Submit a PR**: Audit with `lmhub audit-run`, export with `lmhub export-run`, run `lmhub check-public`, and open a Pull Request following [CONTRIBUTING.md](CONTRIBUTING.md).

See [Arena Overview](https://zaychikliu.github.io/lm-hub/docs/arena/overview/) and [`docs/public/arena/card.template.json`](docs/public/arena/card.template.json).

## Roadmap & Community

- **Open `T2-50B` &amp; `T3` (`10²⁰` FLOPs) Scaling Matrices**: claim cells across Dense, MoE, KDA–DSA, and Looped families (`configs/scaling/t2_50b.json`, `configs/scaling/t3.json`) with completeP/muP width-depth transfer (`apply_completep_scaling`) and data-constrained fits before advancing to `T4` / `T5` / `C200`.
- **Kernel &amp; TPU Backends**: `lmhub/backends/kernels.py` &amp; `tpu_kernels.py` dispatchers with rectangular causal parity, `FlexAttention` hooks, XLA bucketing, and `FakeTensorMode` reference fallbacks.
- **Discussions &amp; Contributions**: [GitHub Issues](https://github.com/ZaychikLiu/lm-hub/issues) · [GitHub Pull Requests](https://github.com/ZaychikLiu/lm-hub/pulls) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security Policy](SECURITY.md).

## Citation

```bibtex
@software{lmhub2026,
  title   = {LM Hub: The Zero-Committee Architecture Observatory},
  author  = {{LM Hub contributors}},
  year    = {2026},
  version = {0.5.0},
  url     = {https://github.com/ZaychikLiu/lm-hub}
}
```

## Acknowledgments

LM Hub is a clean-room modular research framework and benchmark observatory inspired by open research across efficient sequence modeling, sparse attention, looped computation, residual highways, matrix optimizers, and fair compute-matched evaluation protocols. Released under the [MIT License](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
