---
title: T0 IsoFLOP Leaderboard (49 Runs)
description: Compute-matched T0 Micro-CPU benchmark rankings combining Val BPB, MQAR recall, induction, and triple alignment.
---

:::note
**Tier disclosure:** All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks)** and demonstrate protocol fairness and architectural mechanism behavior—not large-scale GPU pretraining.
:::

Every run is calibrated against `dense_gqa` (`525,345` FLOPs/token, &lt; 1% preflight, &lt; 2% cumulative FLOPs error). See the [SVG chart](/lm-hub/docs/charts/isoflop-results-en.svg) and [interactive leaderboard & replay](https://zaychikliu.github.io/lm-hub/#leaderboard).

| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params | State/KV/tok | FLOPs Err |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | [`attnres_canon_abcd`](https://zaychikliu.github.io/lm-hub/#results?run=attnres_canon_abcd) | `residual` | 2.801 | -0.320 | 20.3% | 21.9% | 45,896 | 512 B/tok · 0 B | 0.15% |
| 2 | [`gated_attention`](https://zaychikliu.github.io/lm-hub/#results?run=gated_attention) | `others` | 2.886 | -0.235 | 18.8% | 12.5% | 47,712 | 512 B/tok · 0 B | 0.20% |
| 3 | [`engram_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=engram_gqa) | `memory` | 2.944 | -0.177 | 3.1% | 4.7% | 55,808 | 512 B/tok · 0 B | 0.18% |
| 4 | [`denseformer_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=denseformer_gqa) | `residual` | 2.973 | -0.148 | 9.4% | 6.2% | 46,376 | 512 B/tok · 0 B | 0.10% |
| 5 | [`tpa`](https://zaychikliu.github.io/lm-hub/#results?run=tpa) | `kv_friendly` | 3.000 | -0.121 | 15.6% | 28.1% | 46,880 | 1536 B/tok · 0 B | 0.03% |
| 6 | [`yoco`](https://zaychikliu.github.io/lm-hub/#results?run=yoco) | `kv_friendly` | 3.009 | -0.112 | 20.3% | 12.5% | 49,376 | 256 B/tok · 0 B | 0.06% |
| 7 | [`attnres`](https://zaychikliu.github.io/lm-hub/#results?run=attnres) | `residual` | 3.037 | -0.084 | 7.8% | 6.2% | 43,880 | 512 B/tok · 0 B | 0.06% |
| 8 | [`yoco_pp`](https://zaychikliu.github.io/lm-hub/#results?run=yoco_pp) | `kv_friendly` | 3.041 | -0.081 | 25.0% | 7.8% | 46,696 | 512 B/tok · 0 B | 0.06% |
| 9 | [`laurel_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=laurel_gqa) | `residual` | 3.058 | -0.063 | 12.5% | 20.3% | 45,792 | 512 B/tok · 0 B | 0.05% |
| 10 | [`deepseek_v3_group_moe`](https://zaychikliu.github.io/lm-hub/#results?run=deepseek_v3_group_moe) | `moe` | 3.082 | -0.039 | 20.3% | 18.8% | 40,032 | 512 B/tok · 0 B | 0.37% |
| 11 | [`moe_aux_free`](https://zaychikliu.github.io/lm-hub/#results?run=moe_aux_free) | `moe` | 3.096 | -0.025 | 18.8% | 15.6% | 40,032 | 512 B/tok · 0 B | 0.39% |
| 12 | [`dense_mha`](https://zaychikliu.github.io/lm-hub/#results?run=dense_mha) | `baseline` | 3.113 | -0.008 | 15.6% | 9.4% | 46,560 | 1024 B/tok · 0 B | 0.14% |
| 13 | [`mhc`](https://zaychikliu.github.io/lm-hub/#results?run=mhc) | `residual` | 3.120 | -0.001 | 4.7% | 12.5% | 38,048 | 512 B/tok · 0 B | 0.11% |
| 14 | [`mamba2`](https://zaychikliu.github.io/lm-hub/#results?run=mamba2) | `linear` | 3.121 | -0.000 | 4.7% | 26.6% | 59,760 | 74 B/tok · 7168 B | 0.13% |
| 15 | [`dense_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=dense_gqa) | `baseline` | 3.121 | +0.000 | 10.9% | 6.2% | 47,456 | 512 B/tok · 0 B | 0.00% |
| 16 | [`moe_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=moe_attnres) | `moe` | 3.134 | +0.013 | 6.2% | 9.4% | 39,144 | 512 B/tok · 0 B | 0.70% |
| 17 | [`block_attnres`](https://zaychikliu.github.io/lm-hub/#results?run=block_attnres) | `residual` | 3.135 | +0.013 | 17.2% | 20.3% | 45,032 | 512 B/tok · 0 B | 0.06% |
| 18 | [`hnet_chunk_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=hnet_chunk_gqa) | `memory` | 3.202 | +0.081 | 10.9% | 6.2% | 72,065 | 512 B/tok · 0 B | 0.14% |
| 19 | [`seer`](https://zaychikliu.github.io/lm-hub/#results?run=seer) | `sparse` | 3.211 | +0.090 | 12.5% | 6.2% | 43,360 | 512 B/tok · 0 B | 0.15% |
| 20 | [`mhc_lite`](https://zaychikliu.github.io/lm-hub/#results?run=mhc_lite) | `residual` | 3.211 | +0.090 | 12.5% | 20.3% | 41,504 | 512 B/tok · 0 B | 0.10% |
| 21 | [`remoe`](https://zaychikliu.github.io/lm-hub/#results?run=remoe) | `moe` | 3.215 | +0.094 | 7.8% | 9.4% | 49,248 | 512 B/tok · 0 B | 0.67% |
| 22 | [`loop_attnres_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_attnres_moe) | `looped` | 3.262 | +0.141 | 17.2% | 26.6% | 20,908 | 768 B/tok · 0 B | 0.52% |
| 23 | [`dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=dsa_moe) | `sparse` | 3.287 | +0.166 | 20.3% | 9.4% | 30,704 | 512 B/tok · 0 B | 0.29% |
| 24 | [`loop_engram_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_engram_moe) | `looped` | 3.308 | +0.187 | 3.1% | 1.6% | 33,168 | 576 B/tok · 0 B | 0.26% |
| 25 | [`hymba`](https://zaychikliu.github.io/lm-hub/#results?run=hymba) | `hybrid` | 3.327 | +0.206 | 3.1% | 26.6% | 44,128 | 440 B/tok · 5376 B | 0.02% |
| 26 | [`loop_prc`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc) | `looped` | 3.368 | +0.247 | 7.8% | 12.5% | 24,480 | 768 B/tok · 0 B | 0.03% |
| 27 | [`loop_prc_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_prc_moe) | `looped` | 3.396 | +0.275 | 18.8% | 7.8% | 22,816 | 768 B/tok · 0 B | 0.83% |
| 28 | [`loop_latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_latent_moe) | `looped` | 3.406 | +0.285 | 0.0% | 20.3% | 23,456 | 768 B/tok · 0 B | 0.55% |
| 29 | [`moba`](https://zaychikliu.github.io/lm-hub/#results?run=moba) | `sparse` | 3.476 | +0.355 | 15.6% | 17.2% | 45,088 | 512 B/tok · 0 B | 0.04% |
| 30 | [`loop_loom_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_loom_moe) | `looped` | 3.477 | +0.356 | 0.0% | 4.7% | 23,968 | 768 B/tok · 0 B | 0.23% |
| 31 | [`t3_hybrid_kda_dsa_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_hybrid_kda_dsa_moe) | `hybrid` | 3.478 | +0.357 | 10.9% | 0.0% | 45,784 | 184 B/tok · 5376 B | 0.56% |
| 32 | [`mla`](https://zaychikliu.github.io/lm-hub/#results?run=mla) | `kv_friendly` | 3.489 | +0.368 | 0.0% | 14.1% | 38,400 | 256 B/tok · 0 B | 0.18% |
| 33 | [`loop_hybrid_kda_mla_moe`](https://zaychikliu.github.io/lm-hub/#results?run=loop_hybrid_kda_mla_moe) | `looped` | 3.513 | +0.392 | 18.8% | 10.9% | 26,244 | 325 B/tok · 3584 B | 0.25% |
| 34 | [`nsa`](https://zaychikliu.github.io/lm-hub/#results?run=nsa) | `sparse` | 3.514 | +0.393 | 9.4% | 9.4% | 28,304 | 512 B/tok · 0 B | 0.17% |
| 35 | [`dsa`](https://zaychikliu.github.io/lm-hub/#results?run=dsa) | `sparse` | 3.521 | +0.400 | 18.8% | 6.2% | 31,600 | 512 B/tok · 0 B | 0.21% |
| 36 | [`latent_moe`](https://zaychikliu.github.io/lm-hub/#results?run=latent_moe) | `moe` | 3.542 | +0.421 | 0.0% | 12.5% | 42,976 | 512 B/tok · 0 B | 0.44% |
| 37 | [`t3_looped_moe`](https://zaychikliu.github.io/lm-hub/#results?run=t3_looped_moe) | `looped` | 3.561 | +0.440 | 0.0% | 20.3% | 27,288 | 1152 B/tok · 0 B | 0.30% |
| 38 | [`qwen3_next_hybrid`](https://zaychikliu.github.io/lm-hub/#results?run=qwen3_next_hybrid) | `hybrid` | 3.604 | +0.483 | 1.6% | 10.9% | 49,196 | 184 B/tok · 5376 B | 0.82% |
| 39 | [`hybrid_gdn_full_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_gdn_full_3_1) | `hybrid` | 3.622 | +0.501 | 4.7% | 0.0% | 55,340 | 184 B/tok · 5376 B | 0.04% |
| 40 | [`loop_foil`](https://zaychikliu.github.io/lm-hub/#results?run=loop_foil) | `looped` | 3.626 | +0.505 | 0.0% | 21.9% | 10,128 | 768 B/tok · 0 B | 0.91% |
| 41 | [`hybrid_kda_mla_3_1`](https://zaychikliu.github.io/lm-hub/#results?run=hybrid_kda_mla_3_1) | `hybrid` | 3.669 | +0.548 | 4.7% | 3.1% | 54,492 | 88 B/tok · 5376 B | 0.01% |
| 42 | [`deltanet`](https://zaychikliu.github.io/lm-hub/#results?run=deltanet) | `linear` | 3.751 | +0.630 | 9.4% | 3.1% | 60,400 | 74 B/tok · 7168 B | 0.12% |
| 43 | [`gla`](https://zaychikliu.github.io/lm-hub/#results?run=gla) | `linear` | 3.838 | +0.717 | 9.4% | 0.0% | 62,672 | 74 B/tok · 7168 B | 0.25% |
| 44 | [`derf_gqa`](https://zaychikliu.github.io/lm-hub/#results?run=derf_gqa) | `others` | 3.947 | +0.826 | 0.0% | 0.0% | 47,657 | 512 B/tok · 0 B | 0.25% |
| 45 | [`mamba3`](https://zaychikliu.github.io/lm-hub/#results?run=mamba3) | `linear` | 4.052 | +0.931 | 6.2% | 1.6% | 32,176 | 74 B/tok · 7168 B | 0.21% |
| 46 | [`kda`](https://zaychikliu.github.io/lm-hub/#results?run=kda) | `linear` | 4.063 | +0.942 | 9.4% | 0.0% | 56,144 | 74 B/tok · 7168 B | 0.16% |
| 47 | [`rwkv7`](https://zaychikliu.github.io/lm-hub/#results?run=rwkv7) | `linear` | 4.082 | +0.961 | 3.1% | 0.0% | 47,568 | 74 B/tok · 7168 B | 0.09% |
| 48 | [`gdn`](https://zaychikliu.github.io/lm-hub/#results?run=gdn) | `linear` | 4.138 | +1.017 | 3.1% | 0.0% | 58,096 | 74 B/tok · 7168 B | 0.24% |
| 49 | [`stable_gdn2`](https://zaychikliu.github.io/lm-hub/#results?run=stable_gdn2) | `linear` | 4.163 | +1.042 | 3.1% | 0.0% | 46,064 | 74 B/tok · 7168 B | 0.09% |
