---
title: T0 IsoFLOP Leaderboard (14 Runs)
description: Compute-matched T0 Micro-CPU benchmark rankings combining Val BPB, MQAR recall, induction, and triple alignment.
---

> [!NOTE]
> **Tier disclosure:** All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks)** and demonstrate protocol fairness and architectural mechanism behavior—not large-scale GPU pretraining.

Every run is calibrated against `dense_gqa` (`525,344` FLOPs/token, &lt; 1% preflight, &lt; 2% cumulative FLOPs error). See the [interactive leaderboard & replay](https://zaychikliu.github.io/lm-hub/#leaderboard).

| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params | State/KV/tok | FLOPs Err |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `engram_gqa` | `memory` | 2.944 | -0.177 | 3.1% | 4.7% | 55,812 | 512 B/tok · 0 B | 0.18% |
| 2 | `yoco` | `kv_friendly` | 3.009 | -0.112 | 20.3% | 12.5% | 49,380 | 256 B/tok · 0 B | 0.05% |
| 3 | `dense_mha` | `baseline` | 3.113 | -0.008 | 15.6% | 9.4% | 46,564 | 512 B/tok · 0 B | 0.14% |
| 4 | `mhc` | `residual` | 3.120 | -0.001 | 4.7% | 12.5% | 38,052 | 512 B/tok · 0 B | 0.06% |
| 5 | `dense_gqa` | `baseline` | 3.121 | +0.000 | 10.9% | 6.2% | 47,460 | 512 B/tok · 0 B | 0.00% |
| 6 | `block_attnres` | `residual` | 3.135 | +0.013 | 17.2% | 20.3% | 45,036 | 512 B/tok · 0 B | 0.03% |
| 7 | `moe_aux_free` | `moe` | 3.209 | +0.088 | 3.1% | 6.2% | 26,212 | 512 B/tok · 0 B | 0.68% |
| 8 | `dsa` | `sparse` | 3.352 | +0.231 | 10.9% | 15.6% | 31,860 | 512 B/tok · 0 B | 0.10% |
| 9 | `mla` | `kv_friendly` | 3.489 | +0.368 | 0.0% | 14.1% | 38,400 | 256 B/tok · 0 B | 0.18% |
| 10 | `loop_prc` | `looped` | 3.526 | +0.405 | 1.6% | 17.2% | 24,484 | 512 B/tok · 0 B | 0.03% |
| 11 | `hybrid_kda_mla_3_1` | `hybrid` | 3.577 | +0.456 | 1.6% | 6.2% | 51,804 | 120 B/tok · 5376 B | 0.11% |
| 12 | `deltanet` | `linear` | 3.751 | +0.630 | 9.4% | 3.1% | 60,400 | 74 B/tok · 7168 B | 0.12% |
| 13 | `kda` | `linear` | 4.063 | +0.942 | 9.4% | 0.0% | 56,144 | 74 B/tok · 7168 B | 0.16% |
| 14 | `gdn` | `linear` | 4.138 | +1.017 | 3.1% | 0.0% | 58,096 | 74 B/tok · 7168 B | 0.24% |
