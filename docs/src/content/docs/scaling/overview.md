---
title: Scaling Overview
description: Separating T0 synthetic width-scaling checks, μP coordinate diagnostics, and the open T3 10²⁰-FLOPs 16-cell scaling ladder.
---

LM Hub separates two distinct scaling workflows so synthetic CPU width checks are never confused with empirical compute-law extrapolations:

1. **T0 Synthetic Width-Scaling & μP Check (`lmhub/scaling/{isoflop,mup}.py`)**:
   - Runs matched FLOPs across compact widths (`48, 64, 96, 128`) with cosine warmup+decay LR (`scaling-ladder-v1`).
   - Fits Chinchilla power-law coefficients (`E, A, B, α, β`) and verifies monotonic convergence (`verify_scaling_ladder()`).
   - Evaluates SP vs μP coordinate stability across `d_model = (128, 256, 512, 1024)` (`python3 -m lmhub mup-check`).
2. **T3 `10²⁰`-FLOPs Fixed-Compute Scaling Study (`configs/scaling/t3.json`)**:
   - Pre-registered **16-cell** matrix (`4 families × 4 depths`) at `2,048` context (`nextt-scale-2k-v1`).
   - All 16 T3 cells start cleanly as **`open`** for reproducible cluster contributions rather than synthetic estimates.
