# Controlled Ablations (10 Matrices)

Every ablation suite (`lmhub/experiments/ablations.py`) varies **one isolated architectural or optimization axis** while keeping data order, token budget, initialization, and compute calibrated against a named `anchor_arm` (`1.5%` preflight, `2.0%` cumulative tolerance), and explicitly logs total/active/effective parameters alongside KV/state footprint diagnostics.

## Suite Inventory

1. **Short-Convolution Placement (`short_conv_placement`)** — Compares `None`, `Q-only`, `K-only`, `K+V`, `Q+K+V`, and `Tied-KV` / `Dynamic-Conv` short-convolution placements.
2. **Inter-Layer Hybrid Ratio (`hybrid_ratio`)** — Sweeps `Pure GDN`, `7:1`, `3:1`, `1:1`, and `Pure GQA` interleaved recurrent/attention ratios.
3. **Composable Attention Modifiers (`attention_modifiers`)** — Tests `Baseline (GQA)`, `+QK-Norm`, `+LearnableSink`, `+HeadwiseGate`, `+XSA`, `+DiffAttnV2`, `+CanonABCD`, and `+Smear+Backout`.
4. **Residual Highway Mechanisms (`residual_highways`)** — Compares `PreNorm`, `PeriNorm`, `AttnRes`, `Block AttnRes`, `Model Carving`, `HC`, `mHC`, `mHC-lite`, `MHAR`, `SimpleHC`, and `nGPT`.
5. **AttnRes 2×2×2 Factorial (`attnres_2x2x2_factorial`)** — Full 8-cell factorial varying embedding inclusion, depth-key init mode, and sublayer separation, reporting single-factor contrasts.
6. **MoE Routing & Load Balancing (`moe_balancing`)** — Evaluates `Aux-Loss`, `Loss-Free Bias`, `Quantile Balance`, `Causal MQB`, `Hash`, `Zero-Expert Top-P`, and `Shared-Pool`.
7. **Looped Depth & Compute/Cache Alignment (`loop_depth_triple_aligned`)** — Compares `Dense (1x)` against `ABCABC (2x)`, `Huginn P-R-C (2x)`, `Ouro Multi-Exit`, `URM (ConvSwiGLU+TBPTL)`, `DeepLoop`, `UT-ACT`, `PLT`, and `DiscoLoop`, reporting parameter and KV/state footprint gaps explicitly alongside FLOPs match.
8. **Optimizer Comparison (`optimizer_comparison`)** — Evaluates 12 optimizers (`AdamW`, `Muon`, `NorMuon`, `Contra->Soft-Muon`, `Hyperball`, `SSO`, `SOAP`, `Dion`, `MARS`, `PolarAdamW`, `Scion`, `Adam-atan2`) on matched `Dense GQA`.
9. **Linear Mixer Families (`linear_families_isoflop`)** — Fair IsoFLOP sweep across NoPE linear/fast-weight mixers (including `Stable GDN-2`) plus explicit QKVO-RoPE DeltaNet.
10. **Sparse & KV-Friendly Families (`sparse_and_kv_families`)** — Compares `Dense GQA`, `MLA`, `YOCO`, `DSA`, `NSA`, `MoBA`, `SeerAttn`, `HySparse2`, `IndexCache`, `QSA`, `COBS`, `WallAttn`, `FoX`, and `Entmax`.

```bash
python3 -m lmhub ablate --all --fast
```

![Residual highways and optimizers diagram](../../assets/residual_and_optim.svg)
