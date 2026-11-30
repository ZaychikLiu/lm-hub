---
title: T0 IsoFLOP Leaderboard (22 Runs)
description: Compute-matched T0 Micro-CPU benchmark rankings combining Val BPB, MQAR recall, induction, and triple alignment.
---

> [!NOTE]
> **Tier disclosure:** All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks)** and demonstrate protocol fairness and architectural mechanism behavior—not large-scale GPU pretraining.

Every run is calibrated against `dense_gqa` (`525,344` FLOPs/token, &lt; 1% preflight, &lt; 2% cumulative FLOPs error). See the [interactive leaderboard & replay](https://zaychikliu.github.io/lm-hub/#leaderboard).

| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params | State/KV/tok | FLOPs Err |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `engram_gqa` | `memory` | 2.944 | -0.177 | 3.1% | 4.7% | 55,808 | 512 B/tok · 0 B | 0.18% |
| 2 | `yoco` | `kv_friendly` | 3.009 | -0.112 | 20.3% | 12.5% | 49,376 | 256 B/tok · 0 B | 0.06% |
| 3 | `moe_aux_free` | `moe` | 3.096 | -0.025 | 18.8% | 15.6% | 40,032 | 512 B/tok · 0 B | 0.39% |
| 4 | `dense_mha` | `baseline` | 3.113 | -0.008 | 15.6% | 9.4% | 46,560 | 1024 B/tok · 0 B | 0.14% |
| 5 | `mhc` | `residual` | 3.120 | -0.001 | 4.7% | 12.5% | 38,048 | 512 B/tok · 0 B | 0.11% |
| 6 | `dense_gqa` | `baseline` | 3.121 | +0.000 | 10.9% | 6.2% | 47,456 | 512 B/tok · 0 B | 0.00% |
| 7 | `block_attnres` | `residual` | 3.135 | +0.013 | 17.2% | 20.3% | 45,032 | 512 B/tok · 0 B | 0.06% |
| 8 | `loop_attnres_moe` | `looped` | 3.262 | +0.141 | 17.2% | 26.6% | 20,908 | 768 B/tok · 0 B | 0.52% |
| 9 | `loop_engram_moe` | `looped` | 3.308 | +0.187 | 3.1% | 1.6% | 33,168 | 576 B/tok · 0 B | 0.26% |
| 10 | `loop_prc` | `looped` | 3.368 | +0.247 | 7.8% | 12.5% | 24,480 | 768 B/tok · 0 B | 0.03% |
| 11 | `loop_prc_moe` | `looped` | 3.396 | +0.275 | 18.8% | 7.8% | 22,816 | 768 B/tok · 0 B | 0.83% |
| 12 | `loop_latent_moe` | `looped` | 3.406 | +0.285 | 0.0% | 20.3% | 23,456 | 768 B/tok · 0 B | 0.55% |
| 13 | `loop_loom_moe` | `looped` | 3.477 | +0.356 | 0.0% | 4.7% | 23,968 | 768 B/tok · 0 B | 0.24% |
| 14 | `mla` | `kv_friendly` | 3.489 | +0.368 | 0.0% | 14.1% | 38,400 | 256 B/tok · 0 B | 0.18% |
| 15 | `loop_hybrid_kda_mla_moe` | `looped` | 3.513 | +0.392 | 18.8% | 10.9% | 26,244 | 325 B/tok · 3584 B | 0.25% |
| 16 | `dsa` | `sparse` | 3.521 | +0.400 | 18.8% | 6.2% | 31,600 | 512 B/tok · 0 B | 0.21% |
| 17 | `t3_looped_moe` | `looped` | 3.561 | +0.440 | 0.0% | 20.3% | 27,288 | 1152 B/tok · 0 B | 0.30% |
| 18 | `loop_foil` | `looped` | 3.626 | +0.505 | 0.0% | 21.9% | 10,128 | 768 B/tok · 0 B | 0.91% |
| 19 | `hybrid_kda_mla_3_1` | `hybrid` | 3.669 | +0.548 | 4.7% | 3.1% | 54,492 | 88 B/tok · 5376 B | 0.01% |
| 20 | `deltanet` | `linear` | 3.751 | +0.630 | 9.4% | 3.1% | 60,400 | 74 B/tok · 7168 B | 0.12% |
| 21 | `kda` | `linear` | 4.063 | +0.942 | 9.4% | 0.0% | 56,144 | 74 B/tok · 7168 B | 0.16% |
| 22 | `gdn` | `linear` | 4.138 | +1.017 | 3.1% | 0.0% | 58,096 | 74 B/tok · 7168 B | 0.24% |
