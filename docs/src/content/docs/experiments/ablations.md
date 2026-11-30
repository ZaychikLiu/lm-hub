---
title: Ablation Suites (14 Suites)
description: Ablation Suites (14 Suites)
---

Generated directly from the benchmark export. Synthetic tasks probe mechanisms; width calibration is a recorded nuisance adjustment and does not establish rankings at scale.


## [short_conv_placement](https://zaychikliu.github.io/lm-hub/#ablations?suite=short_conv_placement)

Vary convolution placement or operator on the same GDN shell.

`axis=short_convolution` · `anchor=None` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `None` | 4.6320 | 3.12% | 0.00% | 0.00% | True |
| `Q-only` | 4.7222 | 3.12% | 0.28% | 0.28% | True |
| `K-only` | 4.8067 | 0.00% | 0.28% | 0.28% | True |
| `K+V` | 4.8831 | 6.25% | 0.01% | 0.01% | True |
| `Tied-KV` | 4.8429 | 3.12% | 0.00% | 0.00% | True |
| `Q+K+V` | 4.6612 | 0.00% | 0.27% | 0.27% | True |
| `Dynamic-Conv` | 5.0113 | 6.25% | 0.17% | 0.17% | True |

## [hybrid_ratio](https://zaychikliu.github.io/lm-hub/#ablations?suite=hybrid_ratio)

Eight fixed layers make 7:1 exact; all layers use NoPE.

`axis=layer_mixers` · `anchor=Pure GDN` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Pure GDN` | 4.9421 | 6.25% | 0.00% | 0.00% | True |
| `7:1` | 4.9615 | 0.00% | 0.13% | 0.13% | True |
| `3:1` | 4.8547 | 3.12% | 0.26% | 0.26% | True |
| `1:1` | 4.7918 | 0.00% | 0.03% | 0.03% | True |
| `Pure GQA` | 4.1092 | 0.00% | 0.06% | 0.06% | True |

## [attention_modifiers](https://zaychikliu.github.io/lm-hub/#ablations?suite=attention_modifiers)

One modifier package at a time; Smear+Backout is a joint package.

`axis=attention_modifier` · `anchor=Dense GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense GQA` | 4.2041 | 0.00% | 0.00% | 0.00% | True |
| `+QK-Norm` | 4.2869 | 0.00% | 0.03% | 0.03% | True |
| `+LearnableSink` | 4.1421 | 6.25% | 0.20% | 0.20% | True |
| `+HeadwiseGate` | 4.0110 | 6.25% | 0.09% | 0.09% | True |
| `+XSA` | 4.1912 | 0.00% | 0.15% | 0.15% | True |
| `+DiffAttnV2` | 4.1323 | 0.00% | 0.12% | 0.12% | True |
| `+CanonABCD` | 4.2799 | 0.00% | 0.30% | 0.30% | True |
| `+Smear+Backout` | 4.2136 | 0.00% | 0.08% | 0.08% | True |
| `+PairedHead+KeyOffset` | 4.3319 | 0.00% | 0.29% | 0.29% | True |
| `+ISRU-Softcap` | 4.2539 | 0.00% | 0.02% | 0.02% | True |

## [residual_highways](https://zaychikliu.github.io/lm-hub/#ablations?suite=residual_highways)

Fixed dense shell and normalization; vary the depth-routing mechanism.

`axis=residual` · `anchor=PreNorm` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PreNorm` | 4.1627 | 0.00% | 0.00% | 0.00% | True |
| `PeriNorm` | 4.2640 | 0.00% | 0.14% | 0.14% | True |
| `HC` | 4.1246 | 0.00% | 0.27% | 0.27% | True |
| `mHC` | 4.2053 | 0.00% | 0.08% | 0.08% | True |
| `mHC-lite` | 4.1412 | 0.00% | 0.06% | 0.06% | True |
| `SimpleHC` | 4.2270 | 0.00% | 0.18% | 0.18% | True |
| `AttnRes` | 4.2050 | 0.00% | 0.08% | 0.08% | True |
| `Block-AttnRes` | 4.1125 | 18.75% | 0.18% | 0.18% | True |
| `MHAR` | 4.2316 | 0.00% | 0.24% | 0.24% | True |
| `nGPT` | 3.9847 | 34.38% | 0.29% | 0.29% | True |
| `MUDD` | 4.0759 | 0.00% | 0.21% | 0.21% | True |
| `Model Carving` | 4.1599 | 0.00% | 0.18% | 0.18% | True |

## [attnres_2x2x2_factorial](https://zaychikliu.github.io/lm-hub/#ablations?suite=attnres_2x2x2_factorial)

Eight cells and twelve single-factor edges; anchor deltas alone are not causal main effects.

`axis=attnres_factorial` · `anchor=embed=True,init=zero,separate=True` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `embed=True,init=zero,separate=True` | 4.1403 | 0.00% | 0.00% | 0.00% | True |
| `embed=True,init=zero,separate=False` | 4.1966 | 9.38% | 0.24% | 0.24% | True |
| `embed=True,init=prev_focus,separate=True` | 4.4640 | 0.00% | 0.00% | 0.00% | True |
| `embed=True,init=prev_focus,separate=False` | 4.3722 | 0.00% | 0.24% | 0.24% | True |
| `embed=False,init=zero,separate=True` | 4.2518 | 0.00% | 0.21% | 0.21% | True |
| `embed=False,init=zero,separate=False` | 4.1923 | 0.00% | 0.03% | 0.03% | True |
| `embed=False,init=prev_focus,separate=True` | 4.4975 | 0.00% | 0.21% | 0.21% | True |
| `embed=False,init=prev_focus,separate=False` | 4.3569 | 0.00% | 0.03% | 0.03% | True |

## [moe_balancing](https://zaychikliu.github.io/lm-hub/#ablations?suite=moe_balancing)

Fixed expert inventory; Shared-Pool toggles sharing against Aux-Loss.

`axis=moe_routing_policy` · `anchor=Aux-Loss` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Aux-Loss` | 4.1522 | 6.25% | 0.00% | 0.00% | True |
| `Loss-Free Bias` | 4.1506 | 6.25% | 0.11% | 0.11% | True |
| `Quantile Balance` | 4.1325 | 3.12% | 0.10% | 0.10% | True |
| `Causal MQB` | 4.1886 | 0.00% | 0.14% | 0.14% | True |
| `Hash` | 4.1213 | 0.00% | 0.11% | 0.11% | True |
| `Zero-Expert Top-P` | 4.0972 | 0.00% | 0.39% | 0.39% | True |
| `Shared-Pool` | 4.3017 | 9.38% | 0.13% | 0.13% | True |
| `No-ReNorm Softmax` | 4.1675 | 0.00% | 0.02% | 0.02% | True |

## [loop_depth_triple_aligned](https://zaychikliu.github.io/lm-hub/#ablations?suite=loop_depth_triple_aligned)

Two repeats per arm except URM (four, final two differentiated); loop_mode=none executes once. URM is a bundled intervention. Report parameter/cache gaps.

`axis=loop_mode` · `anchor=Dense (1x)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense (1x)` | 4.1627 | 0.00% | 0.00% | 0.00% | True |
| `ABCABC (2x)` | 4.2641 | 0.00% | 0.50% | 0.50% | True |
| `Huginn P-R-C (2x)` | 4.2553 | 0.00% | 0.35% | 0.35% | True |
| `Ouro Multi-Exit` | 4.1495 | 3.12% | 0.29% | 0.29% | True |
| `DeepLoop` | 4.1590 | 0.00% | 0.50% | 0.50% | True |
| `UT-ACT` | 4.2489 | 0.00% | 0.30% | 0.30% | True |
| `PLT` | 4.1292 | 3.12% | 0.45% | 0.45% | True |
| `DiscoLoop` | 4.3826 | 0.00% | 0.40% | 0.40% | True |
| `Untied Depth-Matched Dense (6 layers)` | 4.2749 | 0.00% | 0.02% | 0.02% | True |
| `URM (ConvSwiGLU+TBPTL)` | 4.0656 | 9.38% | 0.03% | 0.03% | True |

## [optimizer_comparison](https://zaychikliu.github.io/lm-hub/#ablations?suite=optimizer_comparison)

Optimizer-inclusive IsoFLOP comparison with matched seed, batches and token budget; FFN capacity and bounded model-width changes are recorded nuisance adjustments.

`axis=optimizer` · `anchor=AdamW` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `AdamW` | 3.9341 | 28.12% | 0.00% | 0.00% | True |
| `Muon` | 4.1256 | 3.12% | 0.26% | 0.26% | True |
| `NorMuon` | 4.1279 | 3.12% | 0.26% | 0.26% | True |
| `Contra→Soft-Muon` | 4.2928 | 0.00% | 0.11% | 0.11% | True |
| `Hyperball` | 4.2735 | 0.00% | 0.02% | 0.02% | True |
| `SSO` | 4.3429 | 0.00% | 0.51% | 0.51% | True |
| `SOAP` | 4.1281 | 18.75% | 0.56% | 0.56% | True |
| `Dion` | 4.3012 | 0.00% | 0.11% | 0.11% | True |
| `MARS` | 4.1593 | 18.75% | 0.23% | 0.23% | True |
| `PolarAdamW` | 4.2986 | 0.00% | 0.11% | 0.11% | True |
| `Scion` | 4.2984 | 0.00% | 0.11% | 0.11% | True |
| `Adam-atan2` | 3.9532 | 28.12% | 0.13% | 0.13% | True |
| `ANVIL` | 4.1577 | 0.00% | 0.24% | 0.24% | True |
| `Streaming-Muon` | 4.1263 | 3.12% | 0.06% | 0.06% | True |
| `Cautious AdamW` | 4.0544 | 18.75% | 0.27% | 0.27% | True |
| `GaLore` | 4.1239 | 0.00% | 0.14% | 0.14% | True |
| `Lion` | 3.8006 | 28.12% | 0.21% | 0.21% | True |
| `Schedule-Free` | 4.1200 | 18.75% | 0.14% | 0.14% | True |
| `Transport-Muon` | 4.3284 | 0.00% | 0.11% | 0.11% | True |
| `MuonR` | 4.3117 | 0.00% | 0.29% | 0.29% | True |
| `Echelon` | 4.3051 | 0.00% | 0.11% | 0.11% | True |
| `MuonClip` | 4.1256 | 3.12% | 0.12% | 0.12% | True |
| `Cautious Muon` | 4.0335 | 3.12% | 0.15% | 0.15% | True |
| `AdEMAMix` | 3.9336 | 28.12% | 0.21% | 0.21% | True |
| `PSGD-Kron` | 4.0699 | 9.38% | 0.29% | 0.29% | True |
| `Shampoo` | 3.9753 | 6.25% | 0.20% | 0.20% | True |
| `Polar-Express` | 4.1256 | 3.12% | 0.26% | 0.26% | True |
| `Newton-Muon` | 4.1508 | 3.12% | 0.04% | 0.04% | True |

## [linear_families_isoflop](https://zaychikliu.github.io/lm-hub/#ablations?suite=linear_families_isoflop)

Common NoPE shell; QKVO-RoPE is an explicit DeltaNet variant.

`axis=mixer_mechanism` · `anchor=GDN` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `GDN` | 4.8385 | 0.00% | 0.00% | 0.00% | True |
| `Stable GDN-2` | 4.8804 | 6.25% | 0.28% | 0.28% | True |
| `KDA` | 4.8471 | 3.12% | 0.19% | 0.19% | True |
| `DeltaNet` | 4.8223 | 9.38% | 0.08% | 0.08% | True |
| `Stable GDN-2 (D-Clamp)` | 4.8715 | 3.12% | 0.10% | 0.10% | True |
| `Stable GDN-2 (j-Proj)` | 4.8523 | 0.00% | 0.00% | 0.00% | True |
| `DeltaNet+QKVO-RoPE` | 4.8876 | 9.38% | 0.15% | 0.15% | True |
| `GLA` | 4.7092 | 0.00% | 0.24% | 0.24% | True |
| `Mamba-2` | 4.1954 | 21.88% | 0.06% | 0.06% | True |
| `Mamba-3` | 4.8685 | 3.12% | 0.02% | 0.02% | True |
| `RWKV-7` | 4.8456 | 6.25% | 0.14% | 0.14% | True |
| `HGRN2` | 4.5562 | 3.12% | 0.06% | 0.06% | True |
| `DeltaProduct` | 4.9261 | 0.00% | 0.02% | 0.02% | True |
| `MoM/SSE` | 4.9140 | 6.25% | 0.06% | 0.06% | True |
| `Comba` | 4.7989 | 0.00% | 0.08% | 0.08% | True |
| `GSA2` | 4.2211 | 0.00% | 0.21% | 0.21% | True |
| `ELU-QKNorm` | 4.1157 | 0.00% | 0.16% | 0.16% | True |
| `TTT-MLP` | 3.8955 | 3.12% | 0.21% | 0.21% | True |
| `LaCT` | 3.9292 | 21.88% | 0.08% | 0.08% | True |

## [sparse_and_kv_families](https://zaychikliu.github.io/lm-hub/#ablations?suite=sparse_and_kv_families)

Common NoPE shell and disabled QK norm permit valid MLA comparison; IndexCache toggles DSA sharing.

`axis=mixer_mechanism` · `anchor=GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `GQA` | 4.2205 | 0.00% | 0.00% | 0.00% | True |
| `MLA` | 4.1744 | 0.00% | 0.30% | 0.30% | True |
| `YOCO` | 4.1230 | 0.00% | 0.20% | 0.20% | True |
| `HySparse2` | 4.1052 | 0.00% | 0.17% | 0.17% | True |
| `DSA` | 4.2187 | 0.00% | 0.01% | 0.01% | True |
| `IndexCache` | 4.0979 | 0.00% | 0.02% | 0.02% | True |
| `NSA` | 4.2783 | 0.00% | 0.14% | 0.14% | True |
| `MoBA` | 4.2750 | 0.00% | 0.00% | 0.00% | True |
| `QSA` | 4.2853 | 0.00% | 0.17% | 0.17% | True |
| `Seer` | 4.2654 | 0.00% | 0.15% | 0.15% | True |
| `COBS` | 4.3060 | 0.00% | 0.21% | 0.21% | True |
| `WallAttn` | 4.3183 | 0.00% | 0.14% | 0.14% | True |
| `FoX` | 3.9714 | 6.25% | 0.27% | 0.27% | True |
| `Entmax` | 4.1488 | 9.38% | 0.24% | 0.24% | True |

## [loop_moe_2x2_factorial](https://zaychikliu.github.io/lm-hub/#ablations?suite=loop_moe_2x2_factorial)

Dense/MoE × one pass/PRC two repeats, with untied six-layer controls. Width calibration is a recorded nuisance adjustment.

`axis=loop_moe_factorial` · `anchor=Dense (1x)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense (1x)` | 3.9185 | 28.12% | 0.00% | 0.00% | True |
| `MoE (1x)` | 4.0042 | 0.00% | 0.03% | 0.03% | True |
| `Dense PRC (2x)` | 3.9528 | 3.12% | 0.01% | 0.01% | True |
| `MoE PRC (2x)` | 4.1663 | 0.00% | 0.28% | 0.28% | True |
| `Untied Depth-Matched Dense` | 3.9842 | 6.25% | 0.08% | 0.08% | True |
| `Untied Depth-Matched MoE` | 4.1123 | 3.12% | 0.17% | 0.17% | True |

## [looped_moe_design_space](https://zaychikliu.github.io/lm-hub/#ablations?suite=looped_moe_design_space)

Paired recurrent expert packages; bundled router, normalization and depth changes are explicitly descriptive.

`axis=loop_moe_design` · `anchor=PRC-MoE (Shared Router)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PRC-MoE (Shared Router)` | 4.0641 | 12.50% | 0.00% | 0.00% | True |
| `LOOM (Per-Step Router + PostNorm)` | 4.0176 | 9.38% | 0.17% | 0.17% | True |
| `Step-Conditioned Router` | 4.0612 | 9.38% | 0.01% | 0.01% | True |
| `LoopMoE (IterAdaLN)` | 3.9271 | 3.12% | 0.11% | 0.11% | True |
| `FOIL` | 4.1706 | 0.00% | 0.13% | 0.13% | True |
| `Shared-Pool PRC-MoE` | 4.0646 | 3.12% | 0.37% | 0.37% | True |
| `LatentMoE-PRC` | 4.0886 | 9.38% | 0.22% | 0.22% | True |
| `Ouro-MoE` | 4.0416 | 0.00% | 0.11% | 0.11% | True |
| `MoR-MoE` | 4.0467 | 0.00% | 0.34% | 0.34% | True |
| `YOCO-U-MoE` | 4.0993 | 0.00% | 0.00% | 0.00% | True |

## [residual_highways_x_looped_moe](https://zaychikliu.github.io/lm-hub/#ablations?suite=residual_highways_x_looped_moe)

Fixed PRC sparse-expert core; residual routing or the declared Canon convolution package varies.

`axis=loop_moe_residual` · `anchor=PreNorm` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PreNorm` | 4.0641 | 12.50% | 0.00% | 0.00% | True |
| `DeepLoop` | 4.0835 | 0.00% | 0.52% | 0.52% | True |
| `mHC` | 4.1575 | 0.00% | 0.34% | 0.34% | True |
| `mHC-lite` | 4.0735 | 0.00% | 0.55% | 0.55% | True |
| `SimpleHC` | 4.0554 | 0.00% | 0.23% | 0.23% | True |
| `Block-AttnRes (Tied Q)` | 4.0030 | 9.38% | 0.45% | 0.45% | True |
| `Block-AttnRes (Untied Q)` | 3.9915 | 9.38% | 0.45% | 0.45% | True |
| `MSAR` | 4.1490 | 0.00% | 0.52% | 0.52% | True |
| `Canon ABCD` | 4.2229 | 0.00% | 0.13% | 0.13% | True |

## [cross_axis_hybrid_and_memory_loop_moe](https://zaychikliu.github.io/lm-hub/#ablations?suite=cross_axis_hybrid_and_memory_loop_moe)

Declared mixer/memory packages over a PRC expert core; Engram one-pass control isolates recurrence.

`axis=loop_moe_cross_axis` · `anchor=GQA PRC-MoE` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `GQA PRC-MoE` | 4.0680 | 6.25% | 0.00% | 0.00% | True |
| `+SharedKV` | 4.0965 | 9.38% | 0.43% | 0.43% | True |
| `KDA+MLA PRC-MoE (+SharedKV)` | 4.4714 | 3.12% | 0.45% | 0.45% | True |
| `GDN+DSA PRC-MoE` | 4.6113 | 0.00% | 0.17% | 0.17% | True |
| `Engram + MoE (1x)` | 3.9714 | 0.00% | 0.45% | 0.45% | True |
| `Engram + PRC-MoE` | 3.9897 | 0.00% | 0.39% | 0.39% | True |
| `Over-Embedding + PRC-MoE` | 3.8652 | 12.50% | 0.54% | 0.54% | True |
| `PRC-MoE + HeadwiseGate + XSA` | 3.8041 | 18.75% | 0.53% | 0.53% | True |
