<div align="center">

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/banner.svg" alt="LM Hub — The Zero-Committee Architecture Observatory" width="100%"></a>

<h1>LM Hub — The Zero-Committee Architecture Observatory</h1>

<h3>Compute-matched LLM architecture framework, 45 numerical verification labs,<br>open T2-50B, T3 &amp; Fixed-TPP scaling plans, signed research gym, and interactive observatory</h3>

<p>
<a href="https://zaychikliu.github.io/lm-hub/"><img alt="Observatory" src="https://img.shields.io/badge/Interactive%20Observatory-live-526B85?style=for-the-badge&amp;labelColor=EEF4F9" height="32"></a>&nbsp;
<a href="https://zaychikliu.github.io/lm-hub/docs/"><img alt="Docs" src="https://img.shields.io/badge/Documentation-Starlight-74638C?style=for-the-badge&amp;labelColor=F4F1F8" height="32"></a>&nbsp;
<a href="#quick-start"><img alt="Quick Start" src="https://img.shields.io/badge/Quick%20Start-CLI%20%26%20Train-3F6F65?style=for-the-badge&amp;labelColor=EEF6F4" height="32"></a>
</p>

<p>
<a href="https://github.com/ZaychikLiu/lm-hub/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/badge/CI-verified-3F6F65?style=flat" height="20"></a>&thinsp;
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img alt="Leaderboard" src="https://img.shields.io/badge/T0%20Leaderboard-110%20runs-526B85?style=flat" height="20"></a>&thinsp;
<img alt="Presets" src="https://img.shields.io/badge/Presets-258-74638C?style=flat" height="20">&thinsp;
<img alt="Labs" src="https://img.shields.io/badge/Verification%20Labs-45-965C66?style=flat" height="20">&thinsp;
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-A4CBEB?style=flat&amp;logo=python&amp;logoColor=345B86" height="20">&thinsp;
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-%E2%89%A52.2-F4AF98?style=flat&amp;logo=pytorch&amp;logoColor=9D4436" height="20">&thinsp;
<a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-E3D7F4?style=flat" height="20"></a>&thinsp;
<img alt="English" src="https://img.shields.io/badge/English-526B85?style=flat" height="20">&nbsp;<a href="README.zh-CN.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-E9EFF6?style=flat" height="20"></a>
</p>

</div>

> **No benchmark committee. No silent shortcuts.** Every number binds one frozen SHA-256 `LMConfig` spec to fail-closed `FakeTensorMode` FLOPs accounting, FP32 chunk-vs-recurrent parity gates, `MDS-6` diagnostics, `FairnessLedger` admission, and side-by-side parameter/cache disclosure.
>
> **Zero cross-scale pretense.** Current empirical tables report deterministic **T0 / T0-v2 Micro-CPU Reference** (`110` IsoFLOP candidates, `20` ablation suites, `45` verification labs) only; production-scale `T2-50B` (`configs/scaling/t2_50b.json`), `T3` (`10²⁰` FLOPs, `configs/scaling/t3.json`), and `Fixed-TPP` (`configs/scaling/fixed_tpp_ladder.json`, `80` cells) remain strictly `open` until real cluster runs land, and Universal Scaling Laws are never extrapolated from T0 micro-CPU runs.
>
> **Mechanisms before hype.** Compare dense, linear/SSM, sparse, KV-friendly, residual, MoE, looped, and post-training designs on matched compute before committing GPU hours.

## Highlights

Version 0.8 registers **258 presets, 30 optimizers, 16 plugins, 20 ablation suites, 16 hardware profiles, 45 verification labs, and 110 T0-v2 IsoFLOP candidates**. Preset registration establishes audited mechanism specifications, not completed cluster benchmarks.

- **Frontier sequence, positional &amp; depth mechanisms (`258` presets + `16` `method.json` plugins)** — includes `hydra`, `canon_depth_lab`, `ngram_canon_attnres`, `sconv_out`, `sconv_dynamic_out`, `mla_qknorm`, `mla_nope_qknorm`, `ihc` (Identity Hyper-Connections), `gdn_hybrid_swa512`, `gdn_hybrid_1_1`, `pko_gqa`, and the `grug_moe` residual family (`hc`, `mhc`, `simplehc`, `ihc`), alongside `chunk_attn`, `irope`/`ssmax`/`yarn_mscale`, `SequentialMTPModule`, `PoPE` + CLA/CED, and `PatchEmbedProjector`.
- **30 optimizers (`Pion` &amp; `MuonH`), `T0-v2` &amp; fail-closed compute protocol (`±1%` preflight, `±2%` cumulative)** — fixes Lie-algebra `msign` descent in `Pion` (`pion`, orthogonal-equivalence updates via skew-symmetric momentum + `exp`/`cayley` retraction), alongside `muonh`, `psgd_kron`, `shampoo_hybrid`, `polar_express_hybrid`, and `newton_muon`; enforces `FairnessLedger` protocol validity decoupled from effect direction (`ANCHOR` / `ADMITTED` / `WITHIN_NOISE` / `INFERIOR` / `DISQUALIFIED`), seed-clustered CRN pairing, pre-clip gradient norm gates, `MDS-6` (`lmhub-diag-v1`), per-role Frobenius norm telemetry, `SpikeForensicsTracker`, causal KV-cache quantization, and PTQ simulation.
- **Universal Scaling Law, Fixed-TPP open ladder &amp; micro-throughput harness** — adds closed-form $\Phi(x)$ trajectory collapse &amp; 20% early-stop forecasting (`lmhub/scaling/universal.py`, `lmhub universal-fit`), Theorem-1 $\sqrt{T}$ / `completep` horizon LR/WD scaling (`lmhub/scaling/batch_lr.py`), the `80`-cell open `Fixed-TPP` ladder (`configs/scaling/fixed_tpp_ladder.json`), and local synthetic micro-throughput benchmarking (`lmhub throughput`).
- **RLVR, post-training, Eagle-3 decoding &amp; systems ceilings (`16` hardware profiles)** — `DPO`, `SimPO`, `ORPO`, `Implicit PRM`, `Decoupled GAE`, `OPO`, `Sampled OPD`, `Generalized JSD`, `Tail SFT`, `rsLoRA`/`DoRA`/`LoRA+`, `Eagle3DraftHead` TTT unroll + tree speculative verification, `BoundedPrefixCacheSimulator`, `vera_rubin_nvl72` &amp; `tpu_v7_ironwood`, CP strategy comparison, EP all-to-all roofline, and Sarathi chunked goodput.
- **Dispatchable kernel &amp; TPU stack + developer CLI UX** — `dispatch_attention` (rectangular causal parity + `FakeTensorMode` reference safety), `tpu_splash_attention` + XLA bucket padding, opt-in `--speedups exact` (`check-speedups`), `lmhub megatron-export`, `launch/scaling/`, `lmhub doctor`, `lmhub diff`, `lmhub new-method`, `lmhub merge-checkpoints`, `prepare.py`, and `Makefile` workflows.
- **45 deterministic verification labs, Arena cards &amp; Signed Research Gym (`lmhub/gym/`)** — budget-metered `BudgetLedger`, AST-screened child sandbox (`subprocess_rlimit` / Linux `bwrap` / Landlock probe / hardened Docker `Dockerfile`), HMAC-SHA256 receipts, plus an interactive `CORE-22` breakdown &amp; rank trajectory delta view in the Observatory.

## The Observatory

<a href="https://zaychikliu.github.io/lm-hub/"><img src="assets/observatory-preview.png" alt="LM Hub Observatory: Pareto Constellation, Learning Curves, Leaderboard, Verification Labs, Arena & Gym, T3 Scaling & Model Atlas" width="100%"></a>

Explore IsoFLOP learning curves, synchronized step replay with FLIP rank animations, verification labs, Arena disclosures, interactive 5-axis cost composition, and clickable per-family architecture diagrams directly at **[zaychikliu.github.io/lm-hub](https://zaychikliu.github.io/lm-hub/)** and **[zaychikliu.github.io/lm-hub/docs](https://zaychikliu.github.io/lm-hub/docs/)**.

## Results (T0 Micro-CPU Reference)

<!-- generated:leaderboard -->
<a href="https://zaychikliu.github.io/lm-hub/#leaderboard"><img src="https://zaychikliu.github.io/lm-hub/docs/charts/isoflop-results-en.svg" alt="T0 IsoFLOP Micro-CPU Benchmark Results" width="100%"></a>

> **Tier disclosure**: All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks; not full-scale 50B GPU pretraining)**, matched within 1% preflight / 2% cumulative FLOPs.

| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | [`canon_depth_lab`](https://zaychikliu.github.io/lm-hub/#results?run=canon_depth_lab) | `residual` | 2.041 | -0.242 | 15.1% | 14.6% | 44,528 |
| 2 | [`attnres_full_canon_abcd`](https://zaychikliu.github.io/lm-hub/#results?run=attnres_full_canon_abcd) | `residual` | 2.042 | -0.241 | 13.5% | 16.7% | 44,536 |
| 3 | [`attnres_canon_abcd`](https://zaychikliu.github.io/lm-hub/#results?run=attnres_canon_abcd) | `residual` | 2.053 | -0.230 | 15.1% | 14.6% | 45,896 |
| 4 | [`ngram_canon_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=ngram_canon_attnres) | `residual` | 2.078 | -0.206 | 16.7% | 14.6% | 52,376 |
| 5 | [`hydra`](https://zaychikliu.github.io/lm-hub/#results?run=hydra) | `residual` | 2.110 | -0.174 | 12.5% | 15.1% | 59,400 |
| 6 | [`stickbreaking_attn`](https://zaychikliu.github.io/lm-hub/#results?run=stickbreaking_attn) | `others` | 2.117 | -0.166 | 13.5% | 11.5% | 42,848 |
| 7 | [`engram_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=engram_gqa) | `memory` | 2.172 | -0.111 | 15.1% | 12.0% | 55,808 |
| 8 | [`hnet_chunk_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=hnet_chunk_gqa) | `memory` | 2.192 | -0.091 | 16.1% | 11.5% | 72,065 |
| 9 | [`sconv_dynamic_out`](https://zaychikliu.github.io/lm-hub/#results?run=sconv_dynamic_out) | `others` | 2.197 | -0.086 | 15.1% | 14.1% | 47,200 |
| 10 | [`gated_attention_headwise`](https://zaychikliu.github.io/lm-hub/#results?run=gated_attention_headwise) | `others` | 2.222 | -0.061 | 16.7% | 14.6% | 47,968 |
| 11 | [`attnres`](https://zaychikliu.github.io/lm-hub/#results?run=attnres) | `residual` | 2.236 | -0.047 | 15.6% | 14.1% | 43,880 |
| 12 | [`sconv_out`](https://zaychikliu.github.io/lm-hub/#results?run=sconv_out) | `others` | 2.242 | -0.041 | 15.1% | 13.5% | 47,456 |
| 13 | [`block_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=block_attnres) | `residual` | 2.258 | -0.025 | 15.1% | 13.0% | 45,032 |
| 14 | [`yoco`](https://zaychikliu.github.io/lm-hub/#results?run=yoco) | `kv_friendly` | 2.262 | -0.022 | 10.4% | 12.5% | 49,376 |
| 15 | [`mamba2`](https://zaychikliu.github.io/lm-hub/#results?run=mamba2) | `linear` | 2.263 | -0.020 | 14.6% | 17.2% | 59,760 |
| 16 | [`denseformer_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=denseformer_gqa) | `residual` | 2.266 | -0.017 | 18.2% | 16.7% | 46,376 |
| 17 | [`laurel_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=laurel_gqa) | `residual` | 2.267 | -0.017 | 14.1% | 14.1% | 45,792 |
| 18 | [`gemma4_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=gemma4_hybrid) | `hybrid` | 2.267 | -0.016 | 12.5% | 15.6% | 44,644 |
| 19 | [`yoco_pp`](https://zaychikliu.github.io/lm-hub/#results?run=yoco_pp) | `kv_friendly` | 2.272 | -0.011 | 12.5% | 13.5% | 47,464 |
| 20 | [`nanogpt_speedrun`](https://zaychikliu.github.io/lm-hub/#results?run=nanogpt_speedrun) | `residual` | 2.272 | -0.011 | 9.9% | 9.9% | 44,552 |
| 21 | [`gated_attention`](https://zaychikliu.github.io/lm-hub/#results?run=gated_attention) | `others` | 2.274 | -0.009 | 12.5% | 13.0% | 47,712 |
| 22 | [`situ_glu_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=situ_glu_gqa) | `others` | 2.278 | -0.006 | 14.1% | 14.1% | 46,304 |
| 23 | [`ihc`](https://zaychikliu.github.io/lm-hub/#results?run=ihc) | `residual` | 2.283 | -0.000 | 14.1% | 15.1% | 44,341 |
| 24 | [`dense_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=dense_gqa) | `baseline` | 2.283 | +0.000 | 17.7% | 12.5% | 47,456 |
| 25 | [`residual_standard`](https://zaychikliu.github.io/lm-hub/#results?run=residual_standard) | `residual` | 2.283 | +0.000 | 17.7% | 12.5% | 47,456 |
| 26 | [`powlu_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=powlu_gqa) | `others` | 2.284 | +0.001 | 12.5% | 15.1% | 47,084 |
| 27 | [`qsa`](https://zaychikliu.github.io/lm-hub/#results?run=qsa) | `sparse` | 2.285 | +0.002 | 10.4% | 15.1% | 44,384 |
| 28 | [`dense_mha`](https://zaychikliu.github.io/lm-hub/#results?run=dense_mha) | `baseline` | 2.285 | +0.002 | 15.1% | 14.1% | 46,560 |
| 29 | [`gated_mla`](https://zaychikliu.github.io/lm-hub/#results?run=gated_mla) | `kv_friendly` | 2.292 | +0.009 | 10.4% | 10.9% | 39,168 |
| 30 | [`cla_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=cla_gqa) | `kv_friendly` | 2.294 | +0.010 | 14.6% | 14.1% | 47,312 |
| 31 | [`llama4_irope`](https://zaychikliu.github.io/lm-hub/#results?run=llama4_irope) | `hybrid` | 2.299 | +0.016 | 18.8% | 14.1% | 47,456 |
| 32 | [`pko_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=pko_gqa) | `others` | 2.311 | +0.028 | 12.5% | 13.0% | 47,392 |
| 33 | [`mla_nope_qknorm`](https://zaychikliu.github.io/lm-hub/#results?run=mla_nope_qknorm) | `kv_friendly` | 2.319 | +0.035 | 15.6% | 14.6% | 48,832 |
| 34 | [`moba_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=moba_hybrid) | `hybrid` | 2.320 | +0.037 | 13.5% | 12.5% | 45,392 |
| 35 | [`tpa`](https://zaychikliu.github.io/lm-hub/#results?run=tpa) | `kv_friendly` | 2.321 | +0.038 | 12.0% | 13.5% | 46,880 |
| 36 | [`dense_mqa`](https://zaychikliu.github.io/lm-hub/#results?run=dense_mqa) | `kv_friendly` | 2.326 | +0.043 | 14.1% | 14.6% | 47,712 |
| 37 | [`mhc`](https://zaychikliu.github.io/lm-hub/#results?run=mhc) | `residual` | 2.326 | +0.043 | 14.6% | 12.0% | 38,048 |
| 38 | [`dense_full`](https://zaychikliu.github.io/lm-hub/#results?run=dense_full) | `baseline` | 2.327 | +0.044 | 14.1% | 14.1% | 50,656 |
| 39 | [`moe_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=moe_attnres) | `moe` | 2.332 | +0.049 | 13.0% | 10.4% | 39,144 |
| 40 | [`moba`](https://zaychikliu.github.io/lm-hub/#results?run=moba) | `sparse` | 2.335 | +0.051 | 12.0% | 14.1% | 44,704 |
| 41 | [`gsa_qknorm`](https://zaychikliu.github.io/lm-hub/#results?run=gsa_qknorm) | `linear` | 2.338 | +0.055 | 12.5% | 15.1% | 43,120 |
| 42 | [`mudd_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=mudd_gqa) | `residual` | 2.339 | +0.055 | 15.1% | 14.1% | 47,144 |
| 43 | [`dense_sssl`](https://zaychikliu.github.io/lm-hub/#results?run=dense_sssl) | `others` | 2.340 | +0.057 | 13.5% | 13.0% | 49,504 |
| 44 | [`hymba`](https://zaychikliu.github.io/lm-hub/#results?run=hymba) | `hybrid` | 2.350 | +0.067 | 10.4% | 13.0% | 44,128 |
| 45 | [`xsa`](https://zaychikliu.github.io/lm-hub/#results?run=xsa) | `others` | 2.351 | +0.067 | 10.9% | 17.2% | 47,456 |
| 46 | [`simplehc`](https://zaychikliu.github.io/lm-hub/#results?run=simplehc) | `residual` | 2.351 | +0.068 | 16.7% | 13.5% | 43,112 |
| 47 | [`gdn_hybrid_swa512`](https://zaychikliu.github.io/lm-hub/#results?run=gdn_hybrid_swa512) | `hybrid` | 2.354 | +0.070 | 15.1% | 9.4% | 52,584 |
| 48 | [`hc`](https://zaychikliu.github.io/lm-hub/#results?run=hc) | `residual` | 2.359 | +0.076 | 13.0% | 10.9% | 41,504 |
| 49 | [`mla`](https://zaychikliu.github.io/lm-hub/#results?run=mla) | `kv_friendly` | 2.369 | +0.086 | 8.9% | 10.4% | 38,400 |
| 50 | [`seer`](https://zaychikliu.github.io/lm-hub/#results?run=seer) | `sparse` | 2.369 | +0.086 | 15.6% | 10.9% | 42,208 |
| 51 | [`mhc_lite`](https://zaychikliu.github.io/lm-hub/#results?run=mhc_lite) | `residual` | 2.374 | +0.090 | 10.9% | 13.5% | 41,504 |
| 52 | [`moe_aux_free`](https://zaychikliu.github.io/lm-hub/#results?run=moe_aux_free) | `moe` | 2.386 | +0.103 | 9.4% | 13.5% | 40,032 |
| 53 | [`nsa`](https://zaychikliu.github.io/lm-hub/#results?run=nsa) | `sparse` | 2.393 | +0.110 | 10.4% | 14.1% | 26,384 |
| 54 | [`parallax`](https://zaychikliu.github.io/lm-hub/#results?run=parallax) | `others` | 2.397 | +0.114 | 13.5% | 15.6% | 25,440 |
| 55 | [`grug_moe_hc`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe_hc) | `moe` | 2.401 | +0.118 | 12.5% | 14.1% | 39,632 |
| 56 | [`deepseek_v3_group_moe`](https://zaychikliu.github.io/lm-hub/#results?run=deepseek_v3_group_moe) | `moe` | 2.402 | +0.119 | 17.7% | 11.5% | 40,032 |
| 57 | [`deltanet_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=deltanet_hybrid) | `hybrid` | 2.405 | +0.122 | 15.1% | 15.1% | 56,852 |
| 58 | [`remoe`](https://zaychikliu.github.io/lm-hub/#results?run=remoe) | `moe` | 2.407 | +0.123 | 14.1% | 14.1% | 49,248 |
| 59 | [`gdn_hybrid_swa`](https://zaychikliu.github.io/lm-hub/#results?run=gdn_hybrid_swa) | `hybrid` | 2.411 | +0.127 | 12.5% | 12.5% | 52,584 |
| 60 | [`mla_qknorm`](https://zaychikliu.github.io/lm-hub/#results?run=mla_qknorm) | `kv_friendly` | 2.414 | +0.130 | 6.2% | 14.1% | 28,096 |
| 61 | [`loop_prc`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc) | `looped` | 2.414 | +0.130 | 14.1% | 13.0% | 24,096 |
| 62 | [`gdn_hybrid_1_1`](https://zaychikliu.github.io/lm-hub/#results?run=gdn_hybrid_1_1) | `hybrid` | 2.414 | +0.131 | 11.5% | 8.3% | 52,712 |
| 63 | [`loop_fixed_recursive`](https://zaychikliu.github.io/lm-hub/#results?run=loop_fixed_recursive) | `looped` | 2.420 | +0.137 | 14.6% | 14.6% | 24,032 |
| 64 | [`retnet`](https://zaychikliu.github.io/lm-hub/#results?run=retnet) | `linear` | 2.461 | +0.178 | 11.5% | 10.9% | 65,232 |
| 65 | [`inkling_rel`](https://zaychikliu.github.io/lm-hub/#results?run=inkling_rel) | `others` | 2.462 | +0.178 | 16.1% | 12.5% | 164,168 |
| 66 | [`paired_head_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=paired_head_gqa) | `others` | 2.477 | +0.193 | 13.0% | 14.1% | 24,032 |
| 67 | [`loop_attnres_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_attnres_moe) | `looped` | 2.512 | +0.229 | 13.5% | 14.1% | 24,612 |
| 68 | [`deltanet`](https://zaychikliu.github.io/lm-hub/#results?run=deltanet) | `linear` | 2.515 | +0.231 | 11.5% | 14.1% | 59,856 |
| 69 | [`latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=latent_moe) | `moe` | 2.516 | +0.233 | 7.3% | 15.1% | 42,976 |
| 70 | [`hybrid_kda_mla_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_kda_mla_3_1) | `hybrid` | 2.520 | +0.236 | 9.4% | 13.0% | 54,876 |
| 71 | [`kda_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=kda_hybrid) | `hybrid` | 2.520 | +0.236 | 9.4% | 13.0% | 54,876 |
| 72 | [`loop_engram_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_engram_moe) | `looped` | 2.521 | +0.237 | 12.5% | 15.1% | 33,168 |
| 73 | [`t3_hybrid_kda_dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_hybrid_kda_dsa_moe) | `hybrid` | 2.528 | +0.245 | 12.0% | 7.3% | 46,360 |
| 74 | [`qwen3_next_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=qwen3_next_hybrid) | `hybrid` | 2.538 | +0.255 | 7.8% | 5.7% | 49,196 |
| 75 | [`loop_deeploop`](https://zaychikliu.github.io/lm-hub/#results?run=loop_deeploop) | `looped` | 2.592 | +0.308 | 13.5% | 10.4% | 18,072 |
| 76 | [`loop_latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_latent_moe) | `looped` | 2.600 | +0.316 | 9.4% | 14.6% | 24,032 |
| 77 | [`loop_hybrid_kda_mla_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_hybrid_kda_mla_moe) | `looped` | 2.629 | +0.346 | 13.5% | 14.1% | 26,244 |
| 78 | [`loop_loom_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_loom_moe) | `looped` | 2.630 | +0.347 | 3.6% | 12.0% | 26,904 |
| 79 | [`k3`](https://zaychikliu.github.io/lm-hub/#results?run=k3) | `hybrid` | 2.637 | +0.354 | 8.9% | 7.3% | 44,388 |
| 80 | [`qsa_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=qsa_hybrid) | `hybrid` | 2.637 | +0.354 | 11.5% | 6.8% | 54,572 |
| 81 | [`gdn_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=gdn_hybrid) | `hybrid` | 2.645 | +0.362 | 9.9% | 7.3% | 55,340 |
| 82 | [`hybrid_gdn_full_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_gdn_full_3_1) | `hybrid` | 2.645 | +0.362 | 9.9% | 7.3% | 55,340 |
| 83 | [`gla`](https://zaychikliu.github.io/lm-hub/#results?run=gla) | `linear` | 2.649 | +0.365 | 11.5% | 13.0% | 62,672 |
| 84 | [`loop_loopformer`](https://zaychikliu.github.io/lm-hub/#results?run=loop_loopformer) | `looped` | 2.684 | +0.401 | 10.9% | 15.1% | 18,648 |
| 85 | [`t3_looped_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_looped_moe) | `looped` | 2.693 | +0.409 | 4.7% | 10.4% | 27,288 |
| 86 | [`loop_ut_act`](https://zaychikliu.github.io/lm-hub/#results?run=loop_ut_act) | `looped` | 2.757 | +0.474 | 4.2% | 12.0% | 18,097 |
| 87 | [`momentum_deltanet`](https://zaychikliu.github.io/lm-hub/#results?run=momentum_deltanet) | `linear` | 2.765 | +0.482 | 5.2% | 6.2% | 59,008 |
| 88 | [`precond_gdn`](https://zaychikliu.github.io/lm-hub/#results?run=precond_gdn) | `linear` | 2.774 | +0.491 | 11.5% | 4.2% | 61,840 |
| 89 | [`kda`](https://zaychikliu.github.io/lm-hub/#results?run=kda) | `linear` | 2.776 | +0.493 | 6.2% | 0.0% | 56,144 |
| 90 | [`gdn`](https://zaychikliu.github.io/lm-hub/#results?run=gdn) | `linear` | 2.818 | +0.534 | 7.8% | 0.5% | 58,096 |
| 91 | [`loop_circle`](https://zaychikliu.github.io/lm-hub/#results?run=loop_circle) | `looped` | 2.819 | +0.536 | 5.7% | 14.1% | 17,809 |
| 92 | [`rwkv7`](https://zaychikliu.github.io/lm-hub/#results?run=rwkv7) | `linear` | 2.833 | +0.549 | 4.7% | 0.0% | 47,568 |
| 93 | [`loop_ouro`](https://zaychikliu.github.io/lm-hub/#results?run=loop_ouro) | `looped` | 2.835 | +0.552 | 2.6% | 10.4% | 17,521 |
| 94 | [`loop_foil`](https://zaychikliu.github.io/lm-hub/#results?run=loop_foil) | `looped` | 2.846 | +0.562 | 7.8% | 7.3% | 10,128 |
| 95 | [`loop_mor`](https://zaychikliu.github.io/lm-hub/#results?run=loop_mor) | `looped` | 2.886 | +0.603 | 4.7% | 13.0% | 17,521 |
| 96 | [`mamba3`](https://zaychikliu.github.io/lm-hub/#results?run=mamba3) | `linear` | 2.898 | +0.614 | 5.7% | 0.0% | 31,792 |
| 97 | [`stable_gdn2`](https://zaychikliu.github.io/lm-hub/#results?run=stable_gdn2) | `linear` | 2.901 | +0.618 | 5.7% | 0.0% | 46,064 |
| 98 | [`gka`](https://zaychikliu.github.io/lm-hub/#results?run=gka) | `linear` | 2.913 | +0.629 | 7.3% | 6.8% | 49,264 |
| 99 | [`stable_gdn2_jproj`](https://zaychikliu.github.io/lm-hub/#results?run=stable_gdn2_jproj) | `linear` | 2.921 | +0.638 | 3.6% | 1.6% | 56,432 |
| 100 | [`msar`](https://zaychikliu.github.io/lm-hub/#results?run=msar) | `residual` | 2.922 | +0.639 | 7.8% | 13.5% | 38,136 |
| 101 | [`loop_prc_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc_moe) | `looped` | 2.944 | +0.661 | 7.8% | 9.9% | 26,040 |
| 102 | [`elu_qknorm`](https://zaychikliu.github.io/lm-hub/#results?run=elu_qknorm) | `linear` | 2.946 | +0.662 | 0.0% | 10.9% | 70,400 |
| 103 | [`loop_huginn`](https://zaychikliu.github.io/lm-hub/#results?run=loop_huginn) | `looped` | 2.954 | +0.671 | 3.6% | 12.5% | 17,784 |
| 104 | [`dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=dsa_moe) | `sparse` | 3.153 | +0.870 | 3.1% | 8.3% | 30,704 |
| 105 | [`dsa`](https://zaychikliu.github.io/lm-hub/#results?run=dsa) | `sparse` | 3.337 | +1.054 | 0.0% | 6.2% | 31,600 |
| 106 | [`grug_moe_ihc`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe_ihc) | `moe` | 3.458 | +1.174 | 15.6% | 3.1% | 42,085 |
| 107 | [`derf_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=derf_gqa) | `others` | 3.821 | +1.537 | 0.0% | 0.0% | 48,177 |
| 108 | [`grug_moe_simplehc`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe_simplehc) | `moe` | 3.970 | +1.687 | 3.6% | 12.5% | 39,320 |
| 109 | [`grug_moe`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe) | `moe` | 4.116 | +1.833 | 5.7% | 9.4% | 42,512 |
| 110 | [`grug_moe_mhc`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe_mhc) | `moe` | 4.208 | +1.925 | 5.7% | 13.5% | 36,112 |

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
| Family | Count | Representative Presets (all 258 in Docs) |
|---|---:|---|
| <img src="https://img.shields.io/badge/Baseline-5E6268?style=flat-square" alt="Baseline"> | 4 | `dense_gqa` · `dense_mha` · `dense_full` · `mha_no_ve` |
| <img src="https://img.shields.io/badge/Linear%20/%20SSM-416590?style=flat-square" alt="Linear / SSM"> | 52 | `gdn` · `kda` · `deltanet` · `gla` · `mamba2` · `retnet` · (+46) |
| <img src="https://img.shields.io/badge/Sparse-935661?style=flat-square" alt="Sparse"> | 17 | `dsa` · `nsa` · `moba` · `qsa` · `seer` · `cobs_sparse` · (+11) |
| <img src="https://img.shields.io/badge/Hybrid-A85C49?style=flat-square" alt="Hybrid"> | 25 | `hybrid_kda_mla_3_1` · `hybrid_gdn_full_3_1` · `deltanet_hybrid` · `gdn_hybrid_swa` · `qsa_hybrid` · `moba_hybrid` · (+19) |
| <img src="https://img.shields.io/badge/KV-Friendly-3F6F65?style=flat-square" alt="KV-Friendly"> | 19 | `mla` · `yoco` · `yoco_pp` · `dense_mqa` · `mla_nope` · `mla_qknorm` · (+13) |
| <img src="https://img.shields.io/badge/Looped-6F5D88?style=flat-square" alt="Looped"> | 28 | `loop_prc` · `loop_ouro` · `loop_mor` · `loop_deeploop` · `t3_looped_moe` · `loop_fixed_recursive` · (+22) |
| <img src="https://img.shields.io/badge/Residual-2F3C62?style=flat-square" alt="Residual"> | 33 | `hc` · `mhc` · `attnres` · `block_attnres` · `residual_standard` · `simplehc` · (+27) |
| <img src="https://img.shields.io/badge/MoE-52598C?style=flat-square" alt="MoE"> | 24 | `moe_aux_free` · `latent_moe` · `moe_hash` · `moe_quantile` · `moe_mqb` · `moe_zero_top_p` · (+18) |
| <img src="https://img.shields.io/badge/Memory-8F5E38?style=flat-square" alt="Memory"> | 13 | `engram_gqa` · `memory_attn_gqa` · `xgram_gqa` · `pkm_gqa` · `ple_stem_gqa` · `cartridge_gqa` · (+7) |
| <img src="https://img.shields.io/badge/Modifiers%20&%20PE-84621C?style=flat-square" alt="Modifiers & PE"> | 43 | `dense_sssl` · `swa` · `fox` · `fix` · `wall_attn` · `multimax` · (+37) |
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
| **Tiers** | Current empirical runs = **T0 Micro-CPU Reference (60 steps)**; `T2-50B` (`configs/scaling/t2_50b.json`), `T3` (`10²⁰` FLOPs, `configs/scaling/t3.json`) &amp; `Fixed-TPP` (`configs/scaling/fixed_tpp_ladder.json`) = open for claims |

## Arena, Signed Gym & Contributing

1. **Add a method or claim a T3 / Fixed-TPP cell**: Open an [Issue Form](https://github.com/ZaychikLiu/lm-hub/issues/new/choose) to preregister your plugin, `T3` cell (`configs/scaling/t3.json`), or `Fixed-TPP` cell (`configs/scaling/fixed_tpp_ladder.json`).
2. **Test under the Signed Gym (`lmhub/gym/`)**: Use `python3 -m lmhub gym-demo` or the 8 MCP-compatible tools (`list_methods`, `audit_candidate`, `calibrate_candidate`, `submit_candidate_run`, `get_budget`, `list_runs`, `compare_against_noise_floor`, `verify_evidence`).
3. **Export & Submit a PR**: Audit with `lmhub audit-run`, export with `lmhub export-run`, run `lmhub check-public`, and open a Pull Request following [CONTRIBUTING.md](CONTRIBUTING.md).

See [Arena Overview](https://zaychikliu.github.io/lm-hub/docs/arena/overview/) and [`docs/public/arena/card.template.json`](docs/public/arena/card.template.json).

## Roadmap & Community

- **Open `T2-50B`, `T3` (`10²⁰` FLOPs) &amp; `Fixed-TPP` Scaling Matrices**: claim cells across Dense, MoE, Linear/SSM, Hybrid, Residual, and Looped families (`configs/scaling/t2_50b.json`, `configs/scaling/t3.json`, `configs/scaling/fixed_tpp_ladder.json`) with Universal Scaling Law trajectory collapse (`lmhub/scaling/universal.py`), Theorem-1 horizon scaling (`lmhub/scaling/batch_lr.py`), and completeP/muP width-depth transfer (`apply_completep_scaling`) before advancing to `T4` / `T5` / `C200`.
- **Kernel &amp; TPU Backends**: `lmhub/backends/kernels.py` &amp; `tpu_kernels.py` dispatchers with rectangular causal parity, `FlexAttention` hooks, XLA bucketing, and `FakeTensorMode` reference fallbacks.
- **Discussions &amp; Contributions**: [GitHub Issues](https://github.com/ZaychikLiu/lm-hub/issues) · [GitHub Pull Requests](https://github.com/ZaychikLiu/lm-hub/pulls) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security Policy](SECURITY.md).

## Citation

```bibtex
@software{lmhub2026,
  title   = {LM Hub: The Zero-Committee Architecture Observatory},
  author  = {{LM Hub contributors}},
  year    = {2026},
  version = {0.8.0},
  url     = {https://github.com/ZaychikLiu/lm-hub}
}
```

## Acknowledgments

LM Hub is a clean-room modular research framework and benchmark observatory inspired by open research across efficient sequence modeling, sparse attention, looped computation, residual highways, matrix optimizers, and fair compute-matched evaluation protocols. Released under the [MIT License](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
