---
title: Controlled Ablation Suites
description: Ten single-axis controlled ablation matrices with triple-alignment reporting and verified contrasts.
---

Every suite in `lmhub/experiments/ablations.py` isolates **one architectural or optimization variable** while locking data order, seed, initialization, and compute budget against a named `anchor_arm` (`1.5%` preflight, `2.0%` cumulative tolerance).

## Registered Ablation Matrices

1. **`short_conv_placement`** — `None` (anchor) vs `Q-only`, `K-only`, `K+V`, `Tied-KV`, `Q+K+V`, `Dynamic-Conv`.
2. **`hybrid_ratio`** — `Pure GDN` vs `7:1`, `3:1`, `1:1`, `Pure GQA`.
3. **`attention_modifiers`** — `Baseline (GQA)` vs `+QK-Norm`, `+LearnableSink`, `+HeadwiseGate`, `+XSA`, `+DiffAttnV2`, `+CanonABCD`, `+Smear+Backout`.
4. **`residual_highways`** — `PreNorm` (anchor) vs `PeriNorm`, `AttnRes`, `Block AttnRes`, `Model Carving`, `HC`, `mHC`, `mHC-lite`, `MHAR`, `SimpleHC`, `nGPT`.
5. **`attnres_2x2x2_factorial`** — Complete 8-cell factorial over embedding inclusion, depth-key initialization, and sublayer separation, reporting direct single-factor contrasts.
6. **`moe_balancing`** — `Aux-Loss` (anchor) vs `Loss-Free Bias`, `Quantile Balance`, `Causal MQB`, `Hash`, `Zero-Expert Top-P`, `Shared-Pool`.
7. **`loop_depth_triple_aligned`** — `Dense (1x)` vs `ABCABC (2x)`, `Huginn P-R-C (2x)`, `Ouro Multi-Exit`, `URM (ConvSwiGLU+TBPTL)`, `DeepLoop`, `UT-ACT`, `PLT`, `DiscoLoop`, reporting active/effective param and cache gaps explicitly.
8. **`optimizer_comparison`** — `AdamW`, `Muon`, `NorMuon`, `Contra->Soft-Muon`, `Hyperball`, `SSO`, `SOAP`, `Dion`, `MARS`, `PolarAdamW`, `Scion`, `Adam-atan2` on matched `Dense GQA`.
9. **`linear_families_isoflop`** — Fair IsoFLOP sweep across NoPE linear mixers (`RetNet`, `GLA`, `DeltaNet`, `GDN`, `KDA`, `GDN-2`, `Stable GDN-2`, `Mamba-2`, `Mamba-3`, `RWKV-7`, `TTT-Linear`, `Titans`, `LaCT`, `Comba`) plus explicit QKVO-RoPE DeltaNet.
10. **`sparse_and_kv_families`** — `Dense GQA` vs `MLA`, `YOCO`, `DSA`, `NSA`, `MoBA`, `SeerAttn`, `HySparse2`, `IndexCache`, `QSA`, `COBS`, `WallAttn`, `FoX`, `Entmax`.

```bash
python3 -m lmhub ablate --suite residual_highways --fast
python3 -m lmhub ablate --all
```
