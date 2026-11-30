---
title: T0 IsoFLOP Leaderboard (65 Runs)
description: Compute-matched T0 Micro-CPU benchmark rankings combining Val BPB, MQAR recall, induction, and triple alignment.
---

:::note
**Tier disclosure:** All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks)** and demonstrate protocol fairness and architectural mechanism behavior—not large-scale GPU pretraining.
:::

Every run is calibrated against `dense_gqa` (`525,345` FLOPs/token, &lt; 1% preflight, &lt; 2% cumulative FLOPs error). See the [SVG chart](/lm-hub/docs/charts/isoflop-results-en.svg) and [interactive leaderboard & replay](https://zaychikliu.github.io/lm-hub/#leaderboard).

| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params | State/KV/tok | FLOPs Err |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | [`stickbreaking_attn`](https://zaychikliu.github.io/lm-hub/#results?run=stickbreaking_attn) | `others` | 2.801 | -0.320 | 20.3% | 17.2% | 42,848 | 512 B/tok · 0 B | 0.22% |
| 2 | [`attnres_canon_abcd`](https://zaychikliu.github.io/lm-hub/#results?run=attnres_canon_abcd) | `residual` | 2.801 | -0.320 | 20.3% | 21.9% | 45,896 | 512 B/tok · 0 B | 0.15% |
| 3 | [`gated_attention`](https://zaychikliu.github.io/lm-hub/#results?run=gated_attention) | `others` | 2.886 | -0.235 | 18.8% | 12.5% | 47,712 | 512 B/tok · 0 B | 0.20% |
| 4 | [`nanogpt_speedrun`](https://zaychikliu.github.io/lm-hub/#results?run=nanogpt_speedrun) | `residual` | 2.921 | -0.200 | 7.8% | 12.5% | 44,552 | 512 B/tok · 0 B | 0.10% |
| 5 | [`engram_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=engram_gqa) | `memory` | 2.944 | -0.177 | 3.1% | 4.7% | 55,808 | 512 B/tok · 0 B | 0.18% |
| 6 | [`gated_mla`](https://zaychikliu.github.io/lm-hub/#results?run=gated_mla) | `kv_friendly` | 2.970 | -0.151 | 20.3% | 18.8% | 39,168 | 256 B/tok · 0 B | 0.18% |
| 7 | [`denseformer_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=denseformer_gqa) | `residual` | 2.973 | -0.148 | 9.4% | 6.2% | 46,376 | 512 B/tok · 0 B | 0.10% |
| 8 | [`situ_glu_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=situ_glu_gqa) | `others` | 2.993 | -0.128 | 17.2% | 6.2% | 46,304 | 512 B/tok · 0 B | 0.01% |
| 9 | [`tpa`](https://zaychikliu.github.io/lm-hub/#results?run=tpa) | `kv_friendly` | 3.000 | -0.121 | 15.6% | 28.1% | 46,880 | 1536 B/tok · 0 B | 0.03% |
| 10 | [`yoco`](https://zaychikliu.github.io/lm-hub/#results?run=yoco) | `kv_friendly` | 3.009 | -0.112 | 20.3% | 12.5% | 49,376 | 256 B/tok · 0 B | 0.06% |
| 11 | [`attnres`](https://zaychikliu.github.io/lm-hub/#results?run=attnres) | `residual` | 3.037 | -0.084 | 7.8% | 6.2% | 43,880 | 512 B/tok · 0 B | 0.06% |
| 12 | [`yoco_pp`](https://zaychikliu.github.io/lm-hub/#results?run=yoco_pp) | `kv_friendly` | 3.041 | -0.081 | 25.0% | 7.8% | 46,696 | 512 B/tok · 0 B | 0.06% |
| 13 | [`parallax`](https://zaychikliu.github.io/lm-hub/#results?run=parallax) | `others` | 3.041 | -0.080 | 9.4% | 7.8% | 25,440 | 512 B/tok · 0 B | 0.16% |
| 14 | [`laurel_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=laurel_gqa) | `residual` | 3.058 | -0.063 | 12.5% | 20.3% | 45,792 | 512 B/tok · 0 B | 0.05% |
| 15 | [`cla_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=cla_gqa) | `kv_friendly` | 3.080 | -0.041 | 6.2% | 20.3% | 47,312 | 256 B/tok · 0 B | 0.16% |
| 16 | [`deepseek_v3_group_moe`](https://zaychikliu.github.io/lm-hub/#results?run=deepseek_v3_group_moe) | `moe` | 3.082 | -0.039 | 20.3% | 18.8% | 40,032 | 512 B/tok · 0 B | 0.37% |
| 17 | [`llama4_irope`](https://zaychikliu.github.io/lm-hub/#results?run=llama4_irope) | `hybrid` | 3.091 | -0.030 | 18.8% | 6.2% | 47,456 | 512 B/tok · 0 B | 0.07% |
| 18 | [`moe_aux_free`](https://zaychikliu.github.io/lm-hub/#results?run=moe_aux_free) | `moe` | 3.096 | -0.025 | 18.8% | 15.6% | 40,032 | 512 B/tok · 0 B | 0.39% |
| 19 | [`powlu_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=powlu_gqa) | `others` | 3.108 | -0.013 | 14.1% | 17.2% | 46,700 | 512 B/tok · 0 B | 0.04% |
| 20 | [`dense_mha`](https://zaychikliu.github.io/lm-hub/#results?run=dense_mha) | `baseline` | 3.113 | -0.008 | 15.6% | 9.4% | 46,560 | 1024 B/tok · 0 B | 0.14% |
| 21 | [`mhc`](https://zaychikliu.github.io/lm-hub/#results?run=mhc) | `residual` | 3.120 | -0.001 | 4.7% | 12.5% | 38,048 | 512 B/tok · 0 B | 0.11% |
| 22 | [`mamba2`](https://zaychikliu.github.io/lm-hub/#results?run=mamba2) | `linear` | 3.121 | -0.000 | 6.2% | 26.6% | 59,760 | 74 B/tok · 7168 B | 0.13% |
| 23 | [`dense_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=dense_gqa) | `baseline` | 3.121 | +0.000 | 10.9% | 6.2% | 47,456 | 512 B/tok · 0 B | 0.00% |
| 24 | [`moe_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=moe_attnres) | `moe` | 3.134 | +0.013 | 6.2% | 9.4% | 39,144 | 512 B/tok · 0 B | 0.70% |
| 25 | [`block_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=block_attnres) | `residual` | 3.135 | +0.013 | 17.2% | 20.3% | 45,032 | 512 B/tok · 0 B | 0.06% |
| 26 | [`hnet_chunk_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=hnet_chunk_gqa) | `memory` | 3.202 | +0.081 | 10.9% | 6.2% | 72,065 | 512 B/tok · 0 B | 0.14% |
| 27 | [`seer`](https://zaychikliu.github.io/lm-hub/#results?run=seer) | `sparse` | 3.211 | +0.090 | 12.5% | 6.2% | 43,360 | 512 B/tok · 0 B | 0.15% |
| 28 | [`mhc_lite`](https://zaychikliu.github.io/lm-hub/#results?run=mhc_lite) | `residual` | 3.211 | +0.090 | 12.5% | 20.3% | 41,504 | 512 B/tok · 0 B | 0.10% |
| 29 | [`remoe`](https://zaychikliu.github.io/lm-hub/#results?run=remoe) | `moe` | 3.215 | +0.094 | 7.8% | 9.4% | 49,248 | 512 B/tok · 0 B | 0.67% |
| 30 | [`loop_attnres_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_attnres_moe) | `looped` | 3.262 | +0.141 | 17.2% | 26.6% | 20,908 | 768 B/tok · 0 B | 0.52% |
| 31 | [`dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=dsa_moe) | `sparse` | 3.287 | +0.166 | 20.3% | 9.4% | 30,704 | 512 B/tok · 0 B | 0.29% |
| 32 | [`gemma4_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=gemma4_hybrid) | `hybrid` | 3.298 | +0.177 | 17.2% | 17.2% | 44,644 | 448 B/tok · 0 B | 0.18% |
| 33 | [`loop_engram_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_engram_moe) | `looped` | 3.308 | +0.187 | 3.1% | 1.6% | 33,168 | 576 B/tok · 0 B | 0.26% |
| 34 | [`hymba`](https://zaychikliu.github.io/lm-hub/#results?run=hymba) | `hybrid` | 3.331 | +0.210 | 3.1% | 26.6% | 44,128 | 440 B/tok · 5376 B | 0.02% |
| 35 | [`loop_prc`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc) | `looped` | 3.368 | +0.247 | 7.8% | 12.5% | 24,480 | 768 B/tok · 0 B | 0.03% |
| 36 | [`loop_prc_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc_moe) | `looped` | 3.396 | +0.275 | 18.8% | 7.8% | 22,816 | 768 B/tok · 0 B | 0.83% |
| 37 | [`loop_latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_latent_moe) | `looped` | 3.406 | +0.285 | 0.0% | 20.3% | 23,456 | 768 B/tok · 0 B | 0.55% |
| 38 | [`moba`](https://zaychikliu.github.io/lm-hub/#results?run=moba) | `sparse` | 3.476 | +0.355 | 15.6% | 17.2% | 45,088 | 512 B/tok · 0 B | 0.04% |
| 39 | [`loop_loom_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_loom_moe) | `looped` | 3.477 | +0.356 | 0.0% | 4.7% | 23,968 | 768 B/tok · 0 B | 0.23% |
| 40 | [`mla`](https://zaychikliu.github.io/lm-hub/#results?run=mla) | `kv_friendly` | 3.489 | +0.368 | 0.0% | 14.1% | 38,400 | 256 B/tok · 0 B | 0.18% |
| 41 | [`mudd_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=mudd_gqa) | `residual` | 3.511 | +0.390 | 20.3% | 10.9% | 47,144 | 512 B/tok · 0 B | 0.00% |
| 42 | [`nsa`](https://zaychikliu.github.io/lm-hub/#results?run=nsa) | `sparse` | 3.514 | +0.393 | 9.4% | 9.4% | 28,304 | 512 B/tok · 0 B | 0.17% |
| 43 | [`dsa`](https://zaychikliu.github.io/lm-hub/#results?run=dsa) | `sparse` | 3.521 | +0.400 | 18.8% | 6.2% | 31,600 | 512 B/tok · 0 B | 0.21% |
| 44 | [`loop_hybrid_kda_mla_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_hybrid_kda_mla_moe) | `looped` | 3.534 | +0.413 | 17.2% | 9.4% | 26,244 | 325 B/tok · 3584 B | 0.25% |
| 45 | [`latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=latent_moe) | `moe` | 3.542 | +0.421 | 0.0% | 12.5% | 42,976 | 512 B/tok · 0 B | 0.44% |
| 46 | [`paired_head_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=paired_head_gqa) | `others` | 3.550 | +0.429 | 0.0% | 6.2% | 24,032 | 512 B/tok · 0 B | 0.20% |
| 47 | [`t3_hybrid_kda_dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_hybrid_kda_dsa_moe) | `hybrid` | 3.555 | +0.434 | 9.4% | 1.6% | 45,784 | 184 B/tok · 5376 B | 0.56% |
| 48 | [`t3_looped_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_looped_moe) | `looped` | 3.561 | +0.440 | 0.0% | 20.3% | 27,288 | 1152 B/tok · 0 B | 0.30% |
| 49 | [`hybrid_gdn_full_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_gdn_full_3_1) | `hybrid` | 3.600 | +0.479 | 6.2% | 0.0% | 55,340 | 184 B/tok · 5376 B | 0.04% |
| 50 | [`qwen3_next_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=qwen3_next_hybrid) | `hybrid` | 3.607 | +0.486 | 1.6% | 6.2% | 49,196 | 184 B/tok · 5376 B | 0.82% |
| 51 | [`loop_foil`](https://zaychikliu.github.io/lm-hub/#results?run=loop_foil) | `looped` | 3.626 | +0.505 | 0.0% | 21.9% | 10,128 | 768 B/tok · 0 B | 0.91% |
| 52 | [`deltanet`](https://zaychikliu.github.io/lm-hub/#results?run=deltanet) | `linear` | 3.673 | +0.552 | 6.2% | 4.7% | 59,856 | 74 B/tok · 7168 B | 0.11% |
| 53 | [`hybrid_kda_mla_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_kda_mla_3_1) | `hybrid` | 3.680 | +0.559 | 4.7% | 0.0% | 54,492 | 88 B/tok · 5376 B | 0.02% |
| 54 | [`gla`](https://zaychikliu.github.io/lm-hub/#results?run=gla) | `linear` | 3.891 | +0.770 | 6.2% | 0.0% | 62,672 | 74 B/tok · 7168 B | 0.25% |
| 55 | [`derf_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=derf_gqa) | `others` | 3.947 | +0.826 | 0.0% | 0.0% | 47,657 | 512 B/tok · 0 B | 0.25% |
| 56 | [`momentum_deltanet`](https://zaychikliu.github.io/lm-hub/#results?run=momentum_deltanet) | `linear` | 3.960 | +0.839 | 9.4% | 4.7% | 58,624 | 117 B/tok · 11264 B | 0.05% |
| 57 | [`gdn`](https://zaychikliu.github.io/lm-hub/#results?run=gdn) | `linear` | 3.962 | +0.841 | 4.7% | 0.0% | 58,096 | 74 B/tok · 7168 B | 0.24% |
| 58 | [`k3`](https://zaychikliu.github.io/lm-hub/#results?run=k3) | `hybrid` | 4.010 | +0.889 | 0.0% | 0.0% | 44,388 | 88 B/tok · 5376 B | 0.20% |
| 59 | [`kda`](https://zaychikliu.github.io/lm-hub/#results?run=kda) | `linear` | 4.017 | +0.896 | 4.7% | 0.0% | 56,144 | 74 B/tok · 7168 B | 0.16% |
| 60 | [`mamba3`](https://zaychikliu.github.io/lm-hub/#results?run=mamba3) | `linear` | 4.041 | +0.920 | 1.6% | 0.0% | 32,176 | 74 B/tok · 7168 B | 0.21% |
| 61 | [`precond_gdn`](https://zaychikliu.github.io/lm-hub/#results?run=precond_gdn) | `linear` | 4.110 | +0.989 | 4.7% | 0.0% | 61,840 | 80 B/tok · 7680 B | 0.18% |
| 62 | [`rwkv7`](https://zaychikliu.github.io/lm-hub/#results?run=rwkv7) | `linear` | 4.143 | +1.022 | 4.7% | 0.0% | 47,568 | 74 B/tok · 7168 B | 0.08% |
| 63 | [`gka`](https://zaychikliu.github.io/lm-hub/#results?run=gka) | `linear` | 4.184 | +1.063 | 3.1% | 4.7% | 49,264 | 117 B/tok · 11264 B | 0.24% |
| 64 | [`stable_gdn2`](https://zaychikliu.github.io/lm-hub/#results?run=stable_gdn2) | `linear` | 4.303 | +1.182 | 4.7% | 3.1% | 46,064 | 74 B/tok · 7168 B | 0.09% |
| 65 | [`stable_gdn2_jproj`](https://zaychikliu.github.io/lm-hub/#results?run=stable_gdn2_jproj) | `linear` | 4.452 | +1.331 | 1.6% | 1.6% | 56,432 | 74 B/tok · 7168 B | 0.10% |
