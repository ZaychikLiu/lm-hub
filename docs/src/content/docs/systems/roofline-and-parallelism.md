---
title: Roofline, KV Wall & Parallelism
description: Analytical memory walls, serving rooflines, MoE speculative decoding inflation, P/D disaggregation, and 3D+ sharding.
---

LM Hub's systems suite (`lmhub/systems/`) computes **analytical** memory and communication estimates alongside its compute-matched model benchmarks.

:::note
All `roofline`, `kv_wall`, `prefill_crossover`, `pd_disaggregation`, `speculative_decoding`, and `parallelism` outputs are **analytical formulas, not measured GPU kernel benchmarks**.
:::

## Hardware Catalog (`lmhub/systems/hardware.py`)

The hardware catalog supplies accelerator specification profiles:

`a100_80gb` · `h100_sxm` · `h200_sxm` · `b200_sxm` · `gb200_nvl72` · `gb300_nvl144` · `h20_96gb` · `rtx_5090` · `apple_m4_max` · `apple_m3_ultra`

## KV Cache Wall & Crossovers (`lmhub/systems/kv_cache.py`)

Compares KV and recurrent-state layout families (`mha`, `gqa`, `mqa`, `mla`, `gva_kv`, `swa`, `gdn`, `kda`, `hybrid_3_1_gdn_full`, `hybrid_3_1_kda_mla`, `hybrid_5_1_swa_full`, `yoco`) across `1K → 1024K` sequence lengths:

- `70B` default sweep runs on `b200_sxm` (`192 GB` HBM, `140 GB` weights -> positive concurrent sequences).
- `7B` companion sweep runs on `h100_sxm` (`80 GB` HBM, `14 GB` weights).
- Exact equality crossover lengths (`equal_seq_len`) compute the exact context where FP32 recurrent matrix state becomes smaller than BF16 KV cache.

## Speculative Decoding, P/D & 3D+ Parallelism

```bash
python3 -m lmhub roofline --hw b200_sxm --arch mla --seq-len 32768 --params-total 70 --params-active 70
python3 -m lmhub parallelism --n-gpus 64 --params-total 671 --params-active 37 --ep 8 --cp 2 --cp-mode ring
```
