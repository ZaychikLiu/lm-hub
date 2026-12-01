---
title: Ablation Suites (20 Suites)
description: Ablation Suites (20 Suites)
---

Generated directly from the benchmark export. Synthetic tasks probe mechanisms; width calibration is a recorded nuisance adjustment and does not establish rankings at scale.


## [short_conv_placement](https://zaychikliu.github.io/lm-hub/#ablations?suite=short_conv_placement)

Vary convolution placement or operator on the same GDN shell.

`axis=short_convolution` · `anchor=None` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `None` | 3.8572 | 8.33% | 0.00% | 0.00% | True |
| `Q-only` | 4.1445 | 0.00% | 0.85% | 0.85% | True |
| `K-only` | 4.3583 | 3.47% | 0.85% | 0.85% | True |
| `K+V` | 4.4276 | 0.69% | 0.56% | 0.56% | True |
| `Tied-KV` | 4.2616 | 0.00% | 0.56% | 0.56% | True |
| `Q+K+V` | 4.2206 | 0.00% | 0.29% | 0.29% | True |
| `Dynamic-Conv` | 4.9534 | 1.39% | 0.81% | 0.81% | True |

## [hybrid_ratio](https://zaychikliu.github.io/lm-hub/#ablations?suite=hybrid_ratio)

Eight fixed layers make 7:1 exact; all layers use NoPE.

`axis=layer_mixers` · `anchor=Pure GDN` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Pure GDN` | 4.8097 | 0.69% | 0.00% | 0.00% | True |
| `7:1` | 4.7947 | 2.08% | 0.98% | 0.98% | False |
| `3:1` | 4.5922 | 0.00% | 0.26% | 0.26% | True |
| `1:1` | 4.2388 | 0.00% | 0.53% | 0.53% | True |
| `Pure GQA` | 3.1734 | 14.58% | 1.06% | 1.06% | True |

## [attention_modifiers](https://zaychikliu.github.io/lm-hub/#ablations?suite=attention_modifiers)

One modifier package at a time; Smear+Backout is a joint package.

`axis=attention_modifier` · `anchor=Dense GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense GQA` | 3.4255 | 4.86% | 0.00% | 0.00% | True |
| `+QK-Norm` | 3.2712 | 7.64% | 0.58% | 0.58% | True |
| `+LearnableSink` | 3.4264 | 4.17% | 1.40% | 1.40% | True |
| `+HeadwiseGate` | 3.1202 | 7.64% | 0.69% | 0.69% | True |
| `+XSA` | 3.1671 | 4.86% | 0.46% | 0.46% | True |
| `+DiffAttnV2` | 3.1929 | 7.64% | 0.12% | 0.12% | True |
| `+CanonABCD` | 3.8571 | 0.00% | 0.30% | 0.30% | True |
| `+Smear+Backout` | 3.5833 | 2.08% | 0.08% | 0.08% | True |
| `+PairedHead+KeyOffset` | 3.6299 | 0.00% | 0.92% | 0.92% | True |
| `+ISRU-Softcap` | 3.5725 | 0.00% | 0.62% | 0.62% | True |

## [residual_highways](https://zaychikliu.github.io/lm-hub/#ablations?suite=residual_highways)

Fixed dense shell and normalization; vary the depth-routing mechanism.

`axis=residual` · `anchor=PreNorm` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PreNorm` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `PeriNorm` | 3.1739 | 6.94% | 0.74% | 0.74% | True |
| `HC` | 3.4376 | 3.47% | 0.92% | 0.92% | True |
| `mHC` | 3.4377 | 3.47% | 0.68% | 0.68% | True |
| `mHC-lite` | 3.3492 | 2.08% | 1.14% | 1.14% | True |
| `SimpleHC` | 3.3406 | 4.86% | 1.13% | 1.13% | True |
| `AttnRes` | 3.2507 | 6.94% | 0.08% | 0.08% | True |
| `Block-AttnRes` | 3.2841 | 7.64% | 1.02% | 1.02% | True |
| `MHAR` | 3.2965 | 9.03% | 0.24% | 0.24% | True |
| `nGPT` | 3.3901 | 9.72% | 0.29% | 0.29% | True |
| `MUDD` | 3.3688 | 12.50% | 0.99% | 0.99% | True |
| `Model Carving` | 3.2628 | 6.25% | 0.18% | 0.18% | True |

## [attnres_2x2x2_factorial](https://zaychikliu.github.io/lm-hub/#ablations?suite=attnres_2x2x2_factorial)

Eight cells and twelve single-factor edges; anchor deltas alone are not causal main effects.

`axis=attnres_factorial` · `anchor=embed=True,init=zero,separate=True` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `embed=True,init=zero,separate=True` | 3.2704 | 9.03% | 0.00% | 0.00% | True |
| `embed=True,init=zero,separate=False` | 3.2830 | 6.94% | 1.38% | 1.38% | True |
| `embed=True,init=prev_focus,separate=True` | 4.1575 | 0.00% | 0.00% | 0.00% | True |
| `embed=True,init=prev_focus,separate=False` | 3.9303 | 3.47% | 1.38% | 1.38% | True |
| `embed=False,init=zero,separate=True` | 3.2993 | 4.86% | 0.93% | 0.93% | True |
| `embed=False,init=zero,separate=False` | 3.2750 | 9.03% | 0.03% | 0.03% | True |
| `embed=False,init=prev_focus,separate=True` | 4.1566 | 0.69% | 0.93% | 0.93% | True |
| `embed=False,init=prev_focus,separate=False` | 3.8636 | 0.00% | 0.03% | 0.03% | True |

## [moe_balancing](https://zaychikliu.github.io/lm-hub/#ablations?suite=moe_balancing)

Fixed expert inventory; Shared-Pool toggles sharing against Aux-Loss.

`axis=moe_routing_policy` · `anchor=Aux-Loss` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Aux-Loss` | 3.3712 | 8.33% | 0.00% | 0.00% | True |
| `Loss-Free Bias` | 3.4183 | 9.03% | 0.11% | 0.11% | True |
| `Quantile Balance` | 3.3556 | 11.81% | 0.10% | 0.10% | True |
| `Causal MQB` | 3.3087 | 7.64% | 0.14% | 0.14% | True |
| `Hash` | 3.2340 | 5.56% | 0.11% | 0.11% | True |
| `Zero-Expert Top-P` | 3.3940 | 7.64% | 1.04% | 1.04% | True |
| `Shared-Pool` | 3.4005 | 1.39% | 0.13% | 0.13% | True |
| `No-ReNorm Softmax` | 3.4092 | 5.56% | 0.02% | 0.02% | True |

## [loop_depth_triple_aligned](https://zaychikliu.github.io/lm-hub/#ablations?suite=loop_depth_triple_aligned)

Two repeats per arm except URM (four, final two differentiated); loop_mode=none executes once. URM is a bundled intervention. Report parameter/cache gaps.

`axis=loop_mode` · `anchor=Dense (1x)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense (1x)` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `ABCABC (2x)` | 3.4720 | 4.86% | 0.66% | 0.66% | False |
| `Huginn (2x)` | 3.4466 | 4.86% | 1.09% | 1.09% | False |
| `Ouro Multi-Exit` | 3.6932 | 4.86% | 1.14% | 1.14% | False |
| `DeepLoop` | 3.4256 | 4.86% | 0.66% | 0.66% | False |
| `UT-ACT` | 3.6116 | 4.17% | 0.86% | 0.86% | False |
| `PLT` | 3.7051 | 0.00% | 0.80% | 0.80% | False |
| `DiscoLoop` | 4.3165 | 0.00% | 1.26% | 1.26% | False |
| `Untied Depth-Matched Dense (6 layers)` | 3.3717 | 4.17% | 0.91% | 0.91% | False |
| `URM (ConvSwiGLU+TBPTL)` | 3.4866 | 7.64% | 0.03% | 0.03% | False |

## [optimizer_comparison](https://zaychikliu.github.io/lm-hub/#ablations?suite=optimizer_comparison)

Optimizer-inclusive IsoFLOP comparison with matched seed, batches, token budget, and WSD-SH LR tuning; FFN capacity and bounded model-width changes are recorded nuisance adjustments.

`axis=optimizer` · `anchor=AdamW` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `AdamW` | 2.6144 | 16.67% | 0.00% | 0.00% | True |
| `Muon` | 2.3012 | 9.03% | 0.93% | 0.93% | True |
| `NorMuon` | 2.2733 | 14.58% | 0.93% | 0.93% | True |
| `Contra→Soft-Muon` | 2.3680 | 7.64% | 0.67% | 0.67% | True |
| `Hyperball` | 2.3684 | 8.33% | 0.96% | 0.96% | True |
| `MuonH` | 2.2875 | 15.97% | 0.96% | 0.96% | True |
| `SSO` | 2.3842 | 9.72% | 0.12% | 0.12% | True |
| `SOAP` | 2.9093 | 10.42% | 0.02% | 0.02% | True |
| `Dion` | 2.2696 | 11.11% | 0.67% | 0.67% | True |
| `MARS` | 2.5805 | 18.06% | 0.02% | 0.02% | True |
| `PolarAdamW` | 2.3100 | 15.28% | 0.67% | 0.67% | True |
| `Scion` | 2.2956 | 15.28% | 0.67% | 0.67% | True |
| `Adam-atan2` | 2.6154 | 13.89% | 0.01% | 0.01% | True |
| `ANVIL` | 2.2899 | 11.81% | 1.38% | 1.38% | True |
| `Streaming-Muon` | 2.3098 | 7.64% | 1.01% | 1.01% | True |
| `Cautious AdamW` | 2.5670 | 9.03% | 0.02% | 0.02% | True |
| `GaLore` | 2.7454 | 3.47% | 0.40% | 0.40% | True |
| `Lion` | 3.0585 | 11.11% | 0.01% | 0.01% | True |
| `Schedule-Free` | 2.5650 | 20.83% | 0.03% | 0.03% | True |
| `Transport-Muon` | 2.4619 | 11.81% | 0.67% | 0.67% | True |
| `MuonR` | 2.8911 | 6.25% | 0.05% | 0.05% | True |
| `Echelon` | 2.3612 | 18.75% | 0.67% | 0.67% | True |
| `MuonClip` | 2.3151 | 10.42% | 1.07% | 1.07% | True |
| `Cautious Muon` | 2.2811 | 14.58% | 0.94% | 0.94% | True |
| `AdEMAMix` | 2.6038 | 15.28% | 0.01% | 0.01% | True |
| `PSGD-Kron` | 2.8428 | 9.72% | 0.31% | 0.31% | True |
| `Shampoo` | 2.5212 | 15.28% | 0.29% | 0.29% | True |
| `Polar-Express` | 2.3033 | 9.03% | 0.93% | 0.93% | True |
| `Newton-Muon` | 2.3616 | 6.94% | 0.95% | 0.95% | True |
| `Pion` | 2.3782 | 10.42% | 0.99% | 0.99% | True |

## [linear_families_isoflop](https://zaychikliu.github.io/lm-hub/#ablations?suite=linear_families_isoflop)

Common NoPE shell; QKVO-RoPE is an explicit DeltaNet variant.

`axis=mixer_mechanism` · `anchor=GDN` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `GDN` | 4.4778 | 0.69% | 0.00% | 0.00% | True |
| `Stable GDN-2` | 4.4290 | 0.00% | 0.28% | 0.28% | True |
| `KDA` | 4.3151 | 3.47% | 0.36% | 0.36% | True |
| `DeltaNet` | 4.1411 | 2.78% | 0.63% | 0.63% | True |
| `Stable GDN-2 (D-Clamp)` | 4.4960 | 0.69% | 1.01% | 1.01% | True |
| `Stable GDN-2 (j-Proj)` | 4.3553 | 1.39% | 0.55% | 0.55% | True |
| `DeltaNet+QKVO-RoPE` | 4.1816 | 0.69% | 0.15% | 0.15% | True |
| `GLA` | 4.1326 | 0.69% | 0.87% | 0.87% | True |
| `Mamba-2` | 3.2711 | 10.42% | 0.49% | 0.49% | True |
| `Mamba-3` | 4.4292 | 1.39% | 0.58% | 0.58% | True |
| `RWKV-7` | 4.2277 | 2.78% | 0.14% | 0.14% | True |
| `HGRN2` | 3.9844 | 1.39% | 0.49% | 0.49% | True |
| `DeltaProduct` | 4.7358 | 1.39% | 1.09% | 1.09% | True |
| `MoM/SSE` | 4.3280 | 1.39% | 0.49% | 0.49% | True |
| `Comba` | 4.3034 | 0.00% | 0.08% | 0.08% | True |
| `GSA2` | 3.7437 | 0.69% | 0.31% | 0.31% | True |
| `ELU-QKNorm` | 3.7029 | 2.08% | 0.71% | 0.71% | True |
| `TTT-MLP` | 3.0477 | 7.64% | 0.35% | 0.35% | True |
| `LaCT` | 3.1410 | 9.03% | 0.63% | 0.63% | True |

## [sparse_and_kv_families](https://zaychikliu.github.io/lm-hub/#ablations?suite=sparse_and_kv_families)

Common NoPE shell and disabled QK norm permit valid MLA comparison; IndexCache toggles DSA sharing.

`axis=mixer_mechanism` · `anchor=GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `GQA` | 3.3611 | 6.94% | 0.00% | 0.00% | True |
| `MLA` | 3.3874 | 6.25% | 0.90% | 0.90% | True |
| `YOCO` | 3.3331 | 4.86% | 0.20% | 0.20% | True |
| `HySparse2` | 3.3478 | 10.42% | 0.18% | 0.18% | True |
| `DSA` | 3.8711 | 6.25% | 0.01% | 0.01% | True |
| `IndexCache` | 3.7053 | 0.00% | 1.14% | 1.14% | True |
| `NSA` | 3.6538 | 4.86% | 0.51% | 0.51% | True |
| `MoBA` | 3.6937 | 0.69% | 0.21% | 0.21% | True |
| `QSA` | 3.4933 | 0.00% | 0.18% | 0.18% | True |
| `Seer` | 3.6824 | 1.39% | 0.44% | 0.44% | True |
| `COBS` | 3.7464 | 1.39% | 0.25% | 0.25% | True |
| `WallAttn` | 3.8045 | 0.00% | 0.75% | 0.75% | True |
| `FoX` | 3.0254 | 11.81% | 0.88% | 0.88% | True |
| `Entmax` | 3.4053 | 11.11% | 0.24% | 0.24% | True |

## [loop_moe_2x2_factorial](https://zaychikliu.github.io/lm-hub/#ablations?suite=loop_moe_2x2_factorial)

Dense/MoE × one pass/PRC two repeats, with untied six-layer controls. Width calibration is a recorded nuisance adjustment.

`axis=loop_moe_factorial` · `anchor=Dense (1x)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense (1x)` | 2.9860 | 13.19% | 0.00% | 0.00% | True |
| `MoE (1x)` | 3.1899 | 6.25% | 0.03% | 0.03% | True |
| `Dense PRC (2x)` | 3.1803 | 6.94% | 0.01% | 0.01% | True |
| `MoE PRC (2x)` | 3.3021 | 6.25% | 0.28% | 0.28% | True |
| `Untied Depth-Matched Dense` | 3.0767 | 7.64% | 0.08% | 0.08% | True |
| `Untied Depth-Matched MoE` | 3.1970 | 7.64% | 0.17% | 0.17% | True |

## [looped_moe_design_space](https://zaychikliu.github.io/lm-hub/#ablations?suite=looped_moe_design_space)

Paired recurrent expert packages; bundled router, normalization and depth changes are explicitly descriptive.

`axis=loop_moe_design` · `anchor=PRC-MoE (Shared Router)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PRC-MoE (Shared Router)` | 3.3978 | 2.78% | 0.00% | 0.00% | True |
| `LOOM (Per-Step Router + PostNorm)` | 3.2726 | 15.28% | 0.17% | 0.17% | True |
| `Step-Conditioned Router` | 3.3776 | 4.17% | 0.01% | 0.01% | True |
| `LoopMoE (IterAdaLN)` | 3.1783 | 9.72% | 0.11% | 0.11% | True |
| `FOIL` | 3.5319 | 0.00% | 0.13% | 0.13% | True |
| `Shared-Pool PRC-MoE` | 3.2677 | 7.64% | 0.37% | 0.37% | True |
| `LatentMoE-PRC` | 3.4693 | 0.00% | 0.22% | 0.22% | True |
| `Ouro-MoE` | 3.3545 | 7.64% | 0.10% | 0.10% | True |
| `MoR-MoE` | 3.4104 | 9.72% | 0.38% | 0.38% | True |
| `YOCO-U-MoE` | 3.4503 | 6.94% | 0.00% | 0.00% | True |

## [residual_highways_x_looped_moe](https://zaychikliu.github.io/lm-hub/#ablations?suite=residual_highways_x_looped_moe)

Fixed PRC sparse-expert core; residual routing or the declared Canon convolution package varies.

`axis=loop_moe_residual` · `anchor=PreNorm` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PreNorm` | 3.3978 | 2.78% | 0.00% | 0.00% | True |
| `DeepLoop` | 3.2885 | 5.56% | 0.52% | 0.52% | True |
| `mHC` | 3.3534 | 11.11% | 0.34% | 0.34% | True |
| `mHC-lite` | 3.3372 | 1.39% | 0.55% | 0.55% | True |
| `SimpleHC` | 3.3067 | 4.86% | 0.57% | 0.57% | True |
| `Block-AttnRes (Tied Q)` | 3.1077 | 9.72% | 0.67% | 0.67% | True |
| `Block-AttnRes (Untied Q)` | 3.1275 | 11.11% | 0.67% | 0.67% | True |
| `MSAR` | 3.6528 | 4.86% | 0.52% | 0.52% | True |
| `Canon ABCD` | 3.8070 | 0.00% | 0.68% | 0.68% | True |

## [cross_axis_hybrid_and_memory_loop_moe](https://zaychikliu.github.io/lm-hub/#ablations?suite=cross_axis_hybrid_and_memory_loop_moe)

Declared mixer/memory packages over a PRC expert core; Engram one-pass control isolates recurrence.

`axis=loop_moe_cross_axis` · `anchor=GQA PRC-MoE` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `GQA PRC-MoE` | 3.5557 | 4.17% | 0.00% | 0.00% | True |
| `+SharedKV` | 3.6427 | 4.86% | 0.69% | 0.69% | True |
| `KDA+MLA PRC-MoE (+SharedKV)` | 3.8402 | 4.17% | 0.45% | 0.45% | True |
| `GDN+DSA PRC-MoE` | 3.8794 | 1.39% | 0.95% | 0.95% | True |
| `Engram + MoE (1x)` | 3.2422 | 5.56% | 0.45% | 0.45% | True |
| `Engram + PRC-MoE` | 3.3410 | 6.94% | 0.39% | 0.39% | True |
| `Over-Embedding + PRC-MoE` | 3.4980 | 4.17% | 0.58% | 0.58% | True |
| `PRC-MoE + HeadwiseGate + XSA` | 2.9778 | 13.19% | 0.53% | 0.53% | True |

## [moe_residual_240tpp](https://zaychikliu.github.io/lm-hub/#ablations?suite=moe_residual_240tpp)

Compares PreNorm, HC, mHC, SimpleHC, and iHC residual streams over the Grug MoE architecture under matched algorithmic MoE compute at T0-v2 micro scale (240-TPP targets live on T2/T3 cluster).

`axis=moe_residual` · `anchor=grug_moe` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `grug_moe` | 4.7486 | 4.17% | 0.00% | 0.00% | True |
| `grug_moe_hc` | 3.1329 | 0.00% | 0.25% | 0.25% | True |
| `grug_moe_mhc` | 4.7423 | 6.25% | 0.24% | 0.24% | True |
| `grug_moe_simplehc` | 4.7422 | 4.86% | 1.12% | 1.12% | True |
| `grug_moe_ihc` | 4.4464 | 4.17% | 0.19% | 0.19% | True |

## [canon_shortconv_ablation](https://zaychikliu.github.io/lm-hub/#ablations?suite=canon_shortconv_ablation)

Compares Full attention, AttnRes, Canon-ABCD depth variants, N-gram Canon AttnRes, Hydra, and output-side ShortConv placements.

`axis=canon_shortconv` · `anchor=dense_full` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `dense_full` | 3.2968 | 3.47% | 0.00% | 0.00% | True |
| `attnres` | 3.2153 | 12.50% | 0.46% | 0.46% | True |
| `attnres_full_canon_abcd` | 3.0389 | 14.58% | 0.72% | 0.72% | True |
| `canon_depth_lab` | 3.0069 | 12.50% | 0.01% | 0.01% | True |
| `ngram_canon_attnres` | 2.9532 | 18.06% | 0.46% | 0.46% | True |
| `hydra` | 3.1671 | 3.47% | 0.64% | 0.64% | True |
| `sconv_out` | 3.2454 | 0.69% | 0.16% | 0.16% | True |
| `sconv_dynamic_out` | 3.2037 | 9.72% | 0.26% | 0.26% | True |

## [pe_longctx_ablation](https://zaychikliu.github.io/lm-hub/#ablations?suite=pe_longctx_ablation)

Controlled positional encoding ablation over a shared GQA + QK-Norm shell with 2x context-length extrapolation evaluation.

`axis=pe` · `anchor=RoPE` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `RoPE` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `NoPE` | 3.1810 | 8.33% | 0.32% | 0.32% | True |
| `Partial-RoPE` | 3.2546 | 11.11% | 0.14% | 0.14% | True |
| `YaRN` | 3.2699 | 9.03% | 0.00% | 0.00% | True |
| `FoPE` | 3.2726 | 6.94% | 0.21% | 0.21% | True |
| `ALiBi` | 3.1262 | 11.11% | 0.14% | 0.14% | True |
| `DRoPE` | 3.3185 | 9.03% | 0.00% | 0.00% | True |
| `Half-Trunc-RoPE` | 3.2472 | 9.03% | 0.00% | 0.00% | True |
| `PoPE` | 3.6004 | 0.00% | 0.11% | 0.11% | True |

## [norm_ffn_ablation](https://zaychikliu.github.io/lm-hub/#ablations?suite=norm_ffn_ablation)

Controlled comparison of normalization layers (including weight-decayed Zero-Centered RMSNorm) and gated/polynomial FFN activations.

`axis=norm_ffn` · `anchor=RMSNorm+SwiGLU` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `RMSNorm+SwiGLU` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `LayerNorm+SwiGLU` | 3.2537 | 8.33% | 0.65% | 0.65% | True |
| `Zero-Centered RMSNorm` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `DyT` | 4.2116 | 0.00% | 0.22% | 0.22% | True |
| `Derf` | 4.2653 | 0.00% | 0.40% | 0.40% | True |
| `Param-Free RMSNorm` | 3.3527 | 5.56% | 0.35% | 0.35% | True |
| `ReLU2 FFN` | 3.0793 | 11.11% | 0.23% | 0.23% | True |
| `SiTU-GLU` | 3.3797 | 4.86% | 0.96% | 0.96% | True |
| `PowLU FFN` | 3.2002 | 9.72% | 0.94% | 0.94% | True |
| `ConvSwiGLU` | 3.4786 | 7.64% | 0.94% | 0.94% | True |

## [precision_kv_quant_ablation](https://zaychikliu.github.io/lm-hub/#ablations?suite=precision_kv_quant_ablation)

Simulated low-precision Linear STE, stochastic rounding, BitNet-1.58, causal KV-cache quantization (FP8/KIVI-4/KIVI-2), and CLA KV sharing over GQA.

`axis=precision_kv` · `anchor=FP32` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `FP32` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `BF16` | 3.2709 | 6.94% | 0.00% | 0.00% | True |
| `FP8-Block` | 3.2824 | 6.94% | 0.00% | 0.00% | True |
| `MXFP8` | 3.2838 | 7.64% | 0.00% | 0.00% | True |
| `MXFP4+RHT` | 3.3838 | 6.94% | 0.00% | 0.00% | True |
| `NVFP4` | 3.3812 | 4.86% | 0.00% | 0.00% | True |
| `NVFP4+SR` | 3.5127 | 4.17% | 0.00% | 0.00% | True |
| `FourOverSix` | 3.3739 | 11.11% | 0.00% | 0.00% | True |
| `BitNet-1.58` | 3.5123 | 11.81% | 0.00% | 0.00% | True |
| `CLA KV-Share` | 3.2846 | 6.25% | 0.57% | 0.57% | True |
| `KV-FP8` | 3.2737 | 6.25% | 0.00% | 0.00% | True |
| `KV-KIVI-4bit` | 3.2707 | 8.33% | 0.00% | 0.00% | True |
| `KV-KIVI-2bit` | 3.3245 | 9.03% | 0.00% | 0.00% | True |

## [optimizer_pion_horizon_ablation](https://zaychikliu.github.io/lm-hub/#ablations?suite=optimizer_pion_horizon_ablation)

Optimizer comparison crossing AdamW, Muon, MuonH, Pion, Hyperball, Polar-Express, and MuonR with cosine, WSD-linear, constant, and live 2x-horizon wd_only vs sqrt_t scaling.

`axis=optimizer` · `anchor=AdamW (cosine)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `AdamW (cosine)` | 3.0059 | 11.81% | 0.00% | 0.00% | True |
| `Muon (cosine)` | 2.3902 | 10.42% | 0.93% | 0.93% | True |
| `Muon (WSD-linear)` | 2.2942 | 8.33% | 0.93% | 0.93% | True |
| `Muon (constant)` | 2.3024 | 11.11% | 0.93% | 0.93% | True |
| `MuonH (cosine)` | 2.4180 | 6.94% | 0.96% | 0.96% | True |
| `Pion (msign, cosine)` | 2.4517 | 4.86% | 0.99% | 0.99% | True |
| `Pion (msign, WSD-linear)` | 2.4379 | 6.25% | 0.99% | 0.99% | True |
| `Hyperball (cosine)` | 2.4892 | 6.94% | 0.96% | 0.96% | True |
| `Polar-Express (cosine)` | 2.3867 | 9.72% | 0.93% | 0.93% | True |
| `MuonR (cosine)` | 3.0173 | 7.64% | 0.05% | 0.05% | True |
| `AdamW (WSD-linear, 2x, wd_only)` | 2.3755 | 8.33% | 0.00% | 0.00% | True |
| `AdamW (WSD-linear, 2x, sqrt_t)` | 2.4680 | 9.72% | 0.00% | 0.00% | True |
| `Muon (WSD-linear, 2x, sqrt_t)` | 2.2546 | 9.03% | 0.93% | 0.93% | True |
