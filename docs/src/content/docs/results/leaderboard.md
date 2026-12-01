---
title: T0 IsoFLOP Leaderboard (110 Runs)
description: Compute-matched T0 Micro-CPU benchmark rankings combining Val BPB, MQAR recall, induction, and triple alignment.
---

:::note
**Tier disclosure:** All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks)** and demonstrate protocol fairness and architectural mechanism behavior—not large-scale GPU pretraining.
:::

Every run is calibrated against `dense_gqa` (`525,345` FLOPs/token, &lt; 1% preflight, &lt; 2% cumulative FLOPs error). See the [SVG chart](/lm-hub/docs/charts/isoflop-results-en.svg) and [interactive leaderboard & replay](https://zaychikliu.github.io/lm-hub/#leaderboard).

| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params | State/KV/tok | FLOPs Err | Fairness |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | [`canon_depth_lab`](https://zaychikliu.github.io/lm-hub/#results?run=canon_depth_lab) | `residual` | 2.041 | -0.242 | 15.1% | 14.6% | 44,528 | 512 B/tok · 0 B | 0.03% | `ADMITTED` |
| 2 | [`attnres_full_canon_abcd`](https://zaychikliu.github.io/lm-hub/#results?run=attnres_full_canon_abcd) | `residual` | 2.042 | -0.241 | 13.5% | 16.7% | 44,536 | 512 B/tok · 0 B | 0.10% | `ADMITTED` |
| 3 | [`attnres_canon_abcd`](https://zaychikliu.github.io/lm-hub/#results?run=attnres_canon_abcd) | `residual` | 2.053 | -0.230 | 15.1% | 14.6% | 45,896 | 512 B/tok · 0 B | 0.15% | `ADMITTED` |
| 4 | [`ngram_canon_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=ngram_canon_attnres) | `residual` | 2.078 | -0.206 | 16.7% | 14.6% | 52,376 | 512 B/tok · 0 B | 0.81% | `ADMITTED` |
| 5 | [`hydra`](https://zaychikliu.github.io/lm-hub/#results?run=hydra) | `residual` | 2.110 | -0.174 | 12.5% | 15.1% | 59,400 | 512 B/tok · 0 B | 0.13% | `ADMITTED` |
| 6 | [`stickbreaking_attn`](https://zaychikliu.github.io/lm-hub/#results?run=stickbreaking_attn) | `others` | 2.117 | -0.166 | 13.5% | 11.5% | 42,848 | 512 B/tok · 0 B | 0.22% | `ADMITTED` |
| 7 | [`engram_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=engram_gqa) | `memory` | 2.172 | -0.111 | 15.1% | 12.0% | 55,808 | 512 B/tok · 0 B | 0.18% | `ADMITTED` |
| 8 | [`hnet_chunk_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=hnet_chunk_gqa) | `memory` | 2.192 | -0.091 | 16.1% | 11.5% | 72,065 | 512 B/tok · 0 B | 0.14% | `ADMITTED` |
| 9 | [`sconv_dynamic_out`](https://zaychikliu.github.io/lm-hub/#results?run=sconv_dynamic_out) | `others` | 2.197 | -0.086 | 15.1% | 14.1% | 47,200 | 560 B/tok · 4608 B | 0.18% | `ADMITTED` |
| 10 | [`gated_attention_headwise`](https://zaychikliu.github.io/lm-hub/#results?run=gated_attention_headwise) | `others` | 2.222 | -0.061 | 16.7% | 14.6% | 47,968 | 512 B/tok · 0 B | 0.73% | `ADMITTED` |
| 11 | [`attnres`](https://zaychikliu.github.io/lm-hub/#results?run=attnres) | `residual` | 2.236 | -0.047 | 15.6% | 14.1% | 43,880 | 512 B/tok · 0 B | 0.06% | `ADMITTED` |
| 12 | [`sconv_out`](https://zaychikliu.github.io/lm-hub/#results?run=sconv_out) | `others` | 2.242 | -0.041 | 15.1% | 13.5% | 47,456 | 560 B/tok · 4608 B | 0.15% | `ADMITTED` |
| 13 | [`block_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=block_attnres) | `residual` | 2.258 | -0.025 | 15.1% | 13.0% | 45,032 | 512 B/tok · 0 B | 0.06% | `ADMITTED` |
| 14 | [`yoco`](https://zaychikliu.github.io/lm-hub/#results?run=yoco) | `kv_friendly` | 2.262 | -0.022 | 10.4% | 12.5% | 49,376 | 256 B/tok · 0 B | 0.06% | `WITHIN_NOISE` |
| 15 | [`mamba2`](https://zaychikliu.github.io/lm-hub/#results?run=mamba2) | `linear` | 2.263 | -0.020 | 14.6% | 17.2% | 59,760 | 74 B/tok · 7168 B | 0.13% | `WITHIN_NOISE` |
| 16 | [`denseformer_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=denseformer_gqa) | `residual` | 2.266 | -0.017 | 18.2% | 16.7% | 46,376 | 512 B/tok · 0 B | 0.10% | `WITHIN_NOISE` |
| 17 | [`laurel_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=laurel_gqa) | `residual` | 2.267 | -0.017 | 14.1% | 14.1% | 45,792 | 512 B/tok · 0 B | 0.05% | `WITHIN_NOISE` |
| 18 | [`gemma4_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=gemma4_hybrid) | `hybrid` | 2.267 | -0.016 | 12.5% | 15.6% | 44,644 | 448 B/tok · 0 B | 0.18% | `WITHIN_NOISE` |
| 19 | [`yoco_pp`](https://zaychikliu.github.io/lm-hub/#results?run=yoco_pp) | `kv_friendly` | 2.272 | -0.011 | 12.5% | 13.5% | 47,464 | 512 B/tok · 0 B | 0.97% | `WITHIN_NOISE` |
| 20 | [`nanogpt_speedrun`](https://zaychikliu.github.io/lm-hub/#results?run=nanogpt_speedrun) | `residual` | 2.272 | -0.011 | 9.9% | 9.9% | 44,552 | 512 B/tok · 0 B | 0.10% | `WITHIN_NOISE` |
| 21 | [`gated_attention`](https://zaychikliu.github.io/lm-hub/#results?run=gated_attention) | `others` | 2.274 | -0.009 | 12.5% | 13.0% | 47,712 | 512 B/tok · 0 B | 0.20% | `WITHIN_NOISE` |
| 22 | [`situ_glu_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=situ_glu_gqa) | `others` | 2.278 | -0.006 | 14.1% | 14.1% | 46,304 | 512 B/tok · 0 B | 0.01% | `WITHIN_NOISE` |
| 23 | [`ihc`](https://zaychikliu.github.io/lm-hub/#results?run=ihc) | `residual` | 2.283 | -0.000 | 14.1% | 15.1% | 44,341 | 512 B/tok · 0 B | 0.19% | `WITHIN_NOISE` |
| 24 | [`dense_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=dense_gqa) | `baseline` | 2.283 | +0.000 | 17.7% | 12.5% | 47,456 | 512 B/tok · 0 B | 0.00% | `ANCHOR` |
| 25 | [`residual_standard`](https://zaychikliu.github.io/lm-hub/#results?run=residual_standard) | `residual` | 2.283 | +0.000 | 17.7% | 12.5% | 47,456 | 512 B/tok · 0 B | 0.00% | `WITHIN_NOISE` |
| 26 | [`powlu_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=powlu_gqa) | `others` | 2.284 | +0.001 | 12.5% | 15.1% | 47,084 | 512 B/tok · 0 B | 0.48% | `WITHIN_NOISE` |
| 27 | [`qsa`](https://zaychikliu.github.io/lm-hub/#results?run=qsa) | `sparse` | 2.285 | +0.002 | 10.4% | 15.1% | 44,384 | 512 B/tok · 0 B | 0.05% | `WITHIN_NOISE` |
| 28 | [`dense_mha`](https://zaychikliu.github.io/lm-hub/#results?run=dense_mha) | `baseline` | 2.285 | +0.002 | 15.1% | 14.1% | 46,560 | 1024 B/tok · 0 B | 0.14% | `WITHIN_NOISE` |
| 29 | [`gated_mla`](https://zaychikliu.github.io/lm-hub/#results?run=gated_mla) | `kv_friendly` | 2.292 | +0.009 | 10.4% | 10.9% | 39,168 | 256 B/tok · 0 B | 0.18% | `WITHIN_NOISE` |
| 30 | [`cla_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=cla_gqa) | `kv_friendly` | 2.294 | +0.010 | 14.6% | 14.1% | 47,312 | 256 B/tok · 0 B | 0.16% | `WITHIN_NOISE` |
| 31 | [`llama4_irope`](https://zaychikliu.github.io/lm-hub/#results?run=llama4_irope) | `hybrid` | 2.299 | +0.016 | 18.8% | 14.1% | 47,456 | 512 B/tok · 0 B | 0.07% | `WITHIN_NOISE` |
| 32 | [`pko_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=pko_gqa) | `others` | 2.311 | +0.028 | 12.5% | 13.0% | 47,392 | 512 B/tok · 0 B | 0.29% | `INFERIOR` |
| 33 | [`mla_nope_qknorm`](https://zaychikliu.github.io/lm-hub/#results?run=mla_nope_qknorm) | `kv_friendly` | 2.319 | +0.035 | 15.6% | 14.6% | 48,832 | 128 B/tok · 0 B | 0.20% | `WITHIN_NOISE` |
| 34 | [`moba_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=moba_hybrid) | `hybrid` | 2.320 | +0.037 | 13.5% | 12.5% | 45,392 | 512 B/tok · 0 B | 0.10% | `WITHIN_NOISE` |
| 35 | [`tpa`](https://zaychikliu.github.io/lm-hub/#results?run=tpa) | `kv_friendly` | 2.321 | +0.038 | 12.0% | 13.5% | 46,880 | 1536 B/tok · 0 B | 0.03% | `INFERIOR` |
| 36 | [`dense_mqa`](https://zaychikliu.github.io/lm-hub/#results?run=dense_mqa) | `kv_friendly` | 2.326 | +0.043 | 14.1% | 14.6% | 47,712 | 256 B/tok · 0 B | 0.25% | `INFERIOR` |
| 37 | [`mhc`](https://zaychikliu.github.io/lm-hub/#results?run=mhc) | `residual` | 2.326 | +0.043 | 14.6% | 12.0% | 38,048 | 512 B/tok · 0 B | 0.11% | `INFERIOR` |
| 38 | [`dense_full`](https://zaychikliu.github.io/lm-hub/#results?run=dense_full) | `baseline` | 2.327 | +0.044 | 14.1% | 14.1% | 50,656 | 1024 B/tok · 0 B | 0.10% | `INFERIOR` |
| 39 | [`moe_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=moe_attnres) | `moe` | 2.332 | +0.049 | 13.0% | 10.4% | 39,144 | 512 B/tok · 0 B | 0.70% | `INFERIOR` |
| 40 | [`moba`](https://zaychikliu.github.io/lm-hub/#results?run=moba) | `sparse` | 2.335 | +0.051 | 12.0% | 14.1% | 44,704 | 512 B/tok · 0 B | 0.14% | `INFERIOR` |
| 41 | [`gsa_qknorm`](https://zaychikliu.github.io/lm-hub/#results?run=gsa_qknorm) | `linear` | 2.338 | +0.055 | 12.5% | 15.1% | 43,120 | 373 B/tok · 35840 B | 0.07% | `INFERIOR` |
| 42 | [`mudd_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=mudd_gqa) | `residual` | 2.339 | +0.055 | 15.1% | 14.1% | 47,144 | 512 B/tok · 0 B | 0.00% | `WITHIN_NOISE` |
| 43 | [`dense_sssl`](https://zaychikliu.github.io/lm-hub/#results?run=dense_sssl) | `others` | 2.340 | +0.057 | 13.5% | 13.0% | 49,504 | 512 B/tok · 0 B | 0.02% | `WITHIN_NOISE` |
| 44 | [`hymba`](https://zaychikliu.github.io/lm-hub/#results?run=hymba) | `hybrid` | 2.350 | +0.067 | 10.4% | 13.0% | 44,128 | 440 B/tok · 5376 B | 0.02% | `INFERIOR` |
| 45 | [`xsa`](https://zaychikliu.github.io/lm-hub/#results?run=xsa) | `others` | 2.351 | +0.067 | 10.9% | 17.2% | 47,456 | 512 B/tok · 0 B | 0.64% | `INFERIOR` |
| 46 | [`simplehc`](https://zaychikliu.github.io/lm-hub/#results?run=simplehc) | `residual` | 2.351 | +0.068 | 16.7% | 13.5% | 43,112 | 512 B/tok · 0 B | 0.16% | `INFERIOR` |
| 47 | [`gdn_hybrid_swa512`](https://zaychikliu.github.io/lm-hub/#results?run=gdn_hybrid_swa512) | `hybrid` | 2.354 | +0.070 | 15.1% | 9.4% | 52,584 | 293 B/tok · 3584 B | 0.14% | `WITHIN_NOISE` |
| 48 | [`hc`](https://zaychikliu.github.io/lm-hub/#results?run=hc) | `residual` | 2.359 | +0.076 | 13.0% | 10.9% | 41,504 | 512 B/tok · 0 B | 0.13% | `INFERIOR` |
| 49 | [`mla`](https://zaychikliu.github.io/lm-hub/#results?run=mla) | `kv_friendly` | 2.369 | +0.086 | 8.9% | 10.4% | 38,400 | 256 B/tok · 0 B | 0.18% | `INFERIOR` |
| 50 | [`seer`](https://zaychikliu.github.io/lm-hub/#results?run=seer) | `sparse` | 2.369 | +0.086 | 15.6% | 10.9% | 42,208 | 512 B/tok · 0 B | 0.25% | `INFERIOR` |
| 51 | [`mhc_lite`](https://zaychikliu.github.io/lm-hub/#results?run=mhc_lite) | `residual` | 2.374 | +0.090 | 10.9% | 13.5% | 41,504 | 512 B/tok · 0 B | 0.10% | `INFERIOR` |
| 52 | [`moe_aux_free`](https://zaychikliu.github.io/lm-hub/#results?run=moe_aux_free) | `moe` | 2.386 | +0.103 | 9.4% | 13.5% | 40,032 | 512 B/tok · 0 B | 0.39% | `INFERIOR` |
| 53 | [`nsa`](https://zaychikliu.github.io/lm-hub/#results?run=nsa) | `sparse` | 2.393 | +0.110 | 10.4% | 14.1% | 26,384 | 512 B/tok · 0 B | 0.33% | `INFERIOR` |
| 54 | [`parallax`](https://zaychikliu.github.io/lm-hub/#results?run=parallax) | `others` | 2.397 | +0.114 | 13.5% | 15.6% | 25,440 | 512 B/tok · 0 B | 0.16% | `INFERIOR` |
| 55 | [`grug_moe_hc`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe_hc) | `moe` | 2.401 | +0.118 | 12.5% | 14.1% | 39,632 | 512 B/tok · 0 B | 0.53% | `INFERIOR` |
| 56 | [`deepseek_v3_group_moe`](https://zaychikliu.github.io/lm-hub/#results?run=deepseek_v3_group_moe) | `moe` | 2.402 | +0.119 | 17.7% | 11.5% | 40,032 | 512 B/tok · 0 B | 0.37% | `INFERIOR` |
| 57 | [`deltanet_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=deltanet_hybrid) | `hybrid` | 2.405 | +0.122 | 15.1% | 15.1% | 56,852 | 184 B/tok · 5376 B | 0.13% | `INFERIOR` |
| 58 | [`remoe`](https://zaychikliu.github.io/lm-hub/#results?run=remoe) | `moe` | 2.407 | +0.123 | 14.1% | 14.1% | 49,248 | 512 B/tok · 0 B | 0.67% | `INFERIOR` |
| 59 | [`gdn_hybrid_swa`](https://zaychikliu.github.io/lm-hub/#results?run=gdn_hybrid_swa) | `hybrid` | 2.411 | +0.127 | 12.5% | 12.5% | 52,584 | 293 B/tok · 3584 B | 0.14% | `INFERIOR` |
| 60 | [`mla_qknorm`](https://zaychikliu.github.io/lm-hub/#results?run=mla_qknorm) | `kv_friendly` | 2.414 | +0.130 | 6.2% | 14.1% | 28,096 | 384 B/tok · 0 B | 0.09% | `INFERIOR` |
| 61 | [`loop_prc`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc) | `looped` | 2.414 | +0.130 | 14.1% | 13.0% | 24,096 | 768 B/tok · 0 B | 0.82% | `INFERIOR` |
| 62 | [`gdn_hybrid_1_1`](https://zaychikliu.github.io/lm-hub/#results?run=gdn_hybrid_1_1) | `hybrid` | 2.414 | +0.131 | 11.5% | 8.3% | 52,712 | 549 B/tok · 3584 B | 0.56% | `INFERIOR` |
| 63 | [`loop_fixed_recursive`](https://zaychikliu.github.io/lm-hub/#results?run=loop_fixed_recursive) | `looped` | 2.420 | +0.137 | 14.6% | 14.6% | 24,032 | 768 B/tok · 0 B | 0.86% | `INFERIOR` |
| 64 | [`retnet`](https://zaychikliu.github.io/lm-hub/#results?run=retnet) | `linear` | 2.461 | +0.178 | 11.5% | 10.9% | 65,232 | 74 B/tok · 7168 B | 0.12% | `INFERIOR` |
| 65 | [`inkling_rel`](https://zaychikliu.github.io/lm-hub/#results?run=inkling_rel) | `others` | 2.462 | +0.178 | 16.1% | 12.5% | 164,168 | 384 B/tok · 0 B | 0.32% | `INFERIOR` |
| 66 | [`paired_head_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=paired_head_gqa) | `others` | 2.477 | +0.193 | 13.0% | 14.1% | 24,032 | 512 B/tok · 0 B | 0.20% | `INFERIOR` |
| 67 | [`loop_attnres_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_attnres_moe) | `looped` | 2.512 | +0.229 | 13.5% | 14.1% | 24,612 | 576 B/tok · 0 B | 0.06% | `INFERIOR` |
| 68 | [`deltanet`](https://zaychikliu.github.io/lm-hub/#results?run=deltanet) | `linear` | 2.515 | +0.231 | 11.5% | 14.1% | 59,856 | 74 B/tok · 7168 B | 0.11% | `INFERIOR` |
| 69 | [`latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=latent_moe) | `moe` | 2.516 | +0.233 | 7.3% | 15.1% | 42,976 | 512 B/tok · 0 B | 0.44% | `INFERIOR` |
| 70 | [`hybrid_kda_mla_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_kda_mla_3_1) | `hybrid` | 2.520 | +0.236 | 9.4% | 13.0% | 54,876 | 88 B/tok · 5376 B | 0.50% | `INFERIOR` |
| 71 | [`kda_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=kda_hybrid) | `hybrid` | 2.520 | +0.236 | 9.4% | 13.0% | 54,876 | 88 B/tok · 5376 B | 0.50% | `INFERIOR` |
| 72 | [`loop_engram_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_engram_moe) | `looped` | 2.521 | +0.237 | 12.5% | 15.1% | 33,168 | 576 B/tok · 0 B | 0.26% | `INFERIOR` |
| 73 | [`t3_hybrid_kda_dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_hybrid_kda_dsa_moe) | `hybrid` | 2.528 | +0.245 | 12.0% | 7.3% | 46,360 | 184 B/tok · 5376 B | 0.81% | `INFERIOR` |
| 74 | [`qwen3_next_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=qwen3_next_hybrid) | `hybrid` | 2.538 | +0.255 | 7.8% | 5.7% | 49,196 | 184 B/tok · 5376 B | 0.82% | `INFERIOR` |
| 75 | [`loop_deeploop`](https://zaychikliu.github.io/lm-hub/#results?run=loop_deeploop) | `looped` | 2.592 | +0.308 | 13.5% | 10.4% | 18,072 | 768 B/tok · 0 B | 0.19% | `INFERIOR` |
| 76 | [`loop_latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_latent_moe) | `looped` | 2.600 | +0.316 | 9.4% | 14.6% | 24,032 | 768 B/tok · 0 B | 0.82% | `INFERIOR` |
| 77 | [`loop_hybrid_kda_mla_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_hybrid_kda_mla_moe) | `looped` | 2.629 | +0.346 | 13.5% | 14.1% | 26,244 | 325 B/tok · 3584 B | 0.25% | `INFERIOR` |
| 78 | [`loop_loom_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_loom_moe) | `looped` | 2.630 | +0.347 | 3.6% | 12.0% | 26,904 | 576 B/tok · 0 B | 0.77% | `INFERIOR` |
| 79 | [`k3`](https://zaychikliu.github.io/lm-hub/#results?run=k3) | `hybrid` | 2.637 | +0.354 | 8.9% | 7.3% | 44,388 | 88 B/tok · 5376 B | 0.20% | `INFERIOR` |
| 80 | [`qsa_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=qsa_hybrid) | `hybrid` | 2.637 | +0.354 | 11.5% | 6.8% | 54,572 | 184 B/tok · 5376 B | 0.02% | `INFERIOR` |
| 81 | [`gdn_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=gdn_hybrid) | `hybrid` | 2.645 | +0.362 | 9.9% | 7.3% | 55,340 | 184 B/tok · 5376 B | 0.04% | `INFERIOR` |
| 82 | [`hybrid_gdn_full_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_gdn_full_3_1) | `hybrid` | 2.645 | +0.362 | 9.9% | 7.3% | 55,340 | 184 B/tok · 5376 B | 0.04% | `INFERIOR` |
| 83 | [`gla`](https://zaychikliu.github.io/lm-hub/#results?run=gla) | `linear` | 2.649 | +0.365 | 11.5% | 13.0% | 62,672 | 74 B/tok · 7168 B | 0.25% | `INFERIOR` |
| 84 | [`loop_loopformer`](https://zaychikliu.github.io/lm-hub/#results?run=loop_loopformer) | `looped` | 2.684 | +0.401 | 10.9% | 15.1% | 18,648 | 768 B/tok · 0 B | 0.34% | `INFERIOR` |
| 85 | [`t3_looped_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_looped_moe) | `looped` | 2.693 | +0.409 | 4.7% | 10.4% | 27,288 | 1152 B/tok · 0 B | 0.30% | `INFERIOR` |
| 86 | [`loop_ut_act`](https://zaychikliu.github.io/lm-hub/#results?run=loop_ut_act) | `looped` | 2.757 | +0.474 | 4.2% | 12.0% | 18,097 | 768 B/tok · 0 B | 0.36% | `INFERIOR` |
| 87 | [`momentum_deltanet`](https://zaychikliu.github.io/lm-hub/#results?run=momentum_deltanet) | `linear` | 2.765 | +0.482 | 5.2% | 6.2% | 59,008 | 117 B/tok · 11264 B | 0.50% | `INFERIOR` |
| 88 | [`precond_gdn`](https://zaychikliu.github.io/lm-hub/#results?run=precond_gdn) | `linear` | 2.774 | +0.491 | 11.5% | 4.2% | 61,840 | 80 B/tok · 7680 B | 0.18% | `INFERIOR` |
| 89 | [`kda`](https://zaychikliu.github.io/lm-hub/#results?run=kda) | `linear` | 2.776 | +0.493 | 6.2% | 0.0% | 56,144 | 74 B/tok · 7168 B | 0.16% | `INFERIOR` |
| 90 | [`gdn`](https://zaychikliu.github.io/lm-hub/#results?run=gdn) | `linear` | 2.818 | +0.534 | 7.8% | 0.5% | 58,096 | 74 B/tok · 7168 B | 0.24% | `INFERIOR` |
| 91 | [`loop_circle`](https://zaychikliu.github.io/lm-hub/#results?run=loop_circle) | `looped` | 2.819 | +0.536 | 5.7% | 14.1% | 17,809 | 768 B/tok · 0 B | 0.31% | `INFERIOR` |
| 92 | [`rwkv7`](https://zaychikliu.github.io/lm-hub/#results?run=rwkv7) | `linear` | 2.833 | +0.549 | 4.7% | 0.0% | 47,568 | 74 B/tok · 7168 B | 0.08% | `INFERIOR` |
| 93 | [`loop_ouro`](https://zaychikliu.github.io/lm-hub/#results?run=loop_ouro) | `looped` | 2.835 | +0.552 | 2.6% | 10.4% | 17,521 | 768 B/tok · 0 B | 0.12% | `INFERIOR` |
| 94 | [`loop_foil`](https://zaychikliu.github.io/lm-hub/#results?run=loop_foil) | `looped` | 2.846 | +0.562 | 7.8% | 7.3% | 10,128 | 768 B/tok · 0 B | 0.91% | `INFERIOR` |
| 95 | [`loop_mor`](https://zaychikliu.github.io/lm-hub/#results?run=loop_mor) | `looped` | 2.886 | +0.603 | 4.7% | 13.0% | 17,521 | 768 B/tok · 0 B | 0.27% | `INFERIOR` |
| 96 | [`mamba3`](https://zaychikliu.github.io/lm-hub/#results?run=mamba3) | `linear` | 2.898 | +0.614 | 5.7% | 0.0% | 31,792 | 74 B/tok · 7168 B | 0.82% | `INFERIOR` |
| 97 | [`stable_gdn2`](https://zaychikliu.github.io/lm-hub/#results?run=stable_gdn2) | `linear` | 2.901 | +0.618 | 5.7% | 0.0% | 46,064 | 74 B/tok · 7168 B | 0.09% | `INFERIOR` |
| 98 | [`gka`](https://zaychikliu.github.io/lm-hub/#results?run=gka) | `linear` | 2.913 | +0.629 | 7.3% | 6.8% | 49,264 | 117 B/tok · 11264 B | 0.24% | `INFERIOR` |
| 99 | [`stable_gdn2_jproj`](https://zaychikliu.github.io/lm-hub/#results?run=stable_gdn2_jproj) | `linear` | 2.921 | +0.638 | 3.6% | 1.6% | 56,432 | 74 B/tok · 7168 B | 0.10% | `INFERIOR` |
| 100 | [`msar`](https://zaychikliu.github.io/lm-hub/#results?run=msar) | `residual` | 2.922 | +0.639 | 7.8% | 13.5% | 38,136 | 512 B/tok · 0 B | 0.15% | `INFERIOR` |
| 101 | [`loop_prc_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc_moe) | `looped` | 2.944 | +0.661 | 7.8% | 9.9% | 26,040 | 576 B/tok · 0 B | 0.32% | `INFERIOR` |
| 102 | [`elu_qknorm`](https://zaychikliu.github.io/lm-hub/#results?run=elu_qknorm) | `linear` | 2.946 | +0.662 | 0.0% | 10.9% | 70,400 | 74 B/tok · 7168 B | 0.15% | `INFERIOR` |
| 103 | [`loop_huginn`](https://zaychikliu.github.io/lm-hub/#results?run=loop_huginn) | `looped` | 2.954 | +0.671 | 3.6% | 12.5% | 17,784 | 768 B/tok · 0 B | 0.14% | `INFERIOR` |
| 104 | [`dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=dsa_moe) | `sparse` | 3.153 | +0.870 | 3.1% | 8.3% | 30,704 | 512 B/tok · 0 B | 0.29% | `INFERIOR` |
| 105 | [`dsa`](https://zaychikliu.github.io/lm-hub/#results?run=dsa) | `sparse` | 3.337 | +1.054 | 0.0% | 6.2% | 31,600 | 512 B/tok · 0 B | 0.20% | `INFERIOR` |
| 106 | [`grug_moe_ihc`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe_ihc) | `moe` | 3.458 | +1.174 | 15.6% | 3.1% | 42,085 | 512 B/tok · 0 B | 0.72% | `INFERIOR` |
| 107 | [`derf_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=derf_gqa) | `others` | 3.821 | +1.537 | 0.0% | 0.0% | 48,177 | 512 B/tok · 0 B | 0.42% | `INFERIOR` |
| 108 | [`grug_moe_simplehc`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe_simplehc) | `moe` | 3.970 | +1.687 | 3.6% | 12.5% | 39,320 | 512 B/tok · 0 B | 0.09% | `INFERIOR` |
| 109 | [`grug_moe`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe) | `moe` | 4.116 | +1.833 | 5.7% | 9.4% | 42,512 | 512 B/tok · 0 B | 0.86% | `INFERIOR` |
| 110 | [`grug_moe_mhc`](https://zaychikliu.github.io/lm-hub/#results?run=grug_moe_mhc) | `moe` | 4.208 | +1.925 | 5.7% | 13.5% | 36,112 | 384 B/tok · 0 B | 0.45% | `INFERIOR` |
