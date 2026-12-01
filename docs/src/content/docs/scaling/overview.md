---
title: Scaling Overview
description: Separating T0 synthetic width-scaling checks, completeP/μP diagnostics, data-constrained fits, and open T2-50B & T3 scaling cells.
---

LM Hub separates synthetic CPU scaling checks from empirical cluster scaling plans so synthetic runs are never confused with large-scale pretraining results:

1. **T0 Synthetic Width-Scaling, Data-Constrained Fits & CompleteP/μP (`lmhub/scaling/{isoflop,mup,batch_lr}.py`)**:
   - Runs matched FLOPs across compact widths (`48, 64, 96, 128`) (`scaling-ladder-v1`).
   - Fits Chinchilla power-law coefficients (`E, A, B, α, β`), data-constrained repeated-token laws (`fit_data_constrained_law`, `effective_repeated_tokens`), gradient-noise batch/LR scaling (`batch_lr.py`), and verifies monotonic convergence (`verify_scaling_ladder()`).
   - Evaluates SP vs μP vs CompleteP (`apply_completep_scaling`, `verify_hp_transfer_grid`) across width and depth (`python3 -m lmhub mup-check`).
2. **Open `T2-50B` & `T3` (`10²⁰`-FLOPs) Scaling Matrices (`configs/scaling/{t2_50b,t3}.json`)**:
   - `T2-50B` (`configs/scaling/t2_50b.json`, 10 cells, `nextt-reference-50b-v1`) and `T3` (`configs/scaling/t3.json`, 16 cells, `nextt-scale-2k-v1`).
   - All T2-50B and T3 cells remain strictly **`open`** for reproducible cluster contributions rather than synthetic estimates.
3. **Universal Scaling Law & Open `Fixed-TPP` Ladder (`lmhub/scaling/universal.py`, `configs/scaling/fixed_tpp_ladder.json`)**:
   - Fits closed-form trajectory collapse $\Phi(x)$ (`fit_universal_collapse`, `fit_universal_scaling_law`) and 20% prefix early-stop forecasts (`predict_early_stop_trajectory`) alongside Theorem-1 `sqrt_t` / `completep` horizon scaling (`scale_lr_wd_for_batch_and_horizon` preserving $\eta \cdot \lambda \cdot T$).
   - Enforces `scale_regime_guard` (`>= 10M` params, `>= 10` TPP, explicit decay phase — constant LR is flagged non-collapsible and T0 micro-CPU runs are NEVER extrapolated to cluster predictions).
   - `configs/scaling/fixed_tpp_ladder.json` defines 80 open cells across `TPP=20 (cosine)` and `TPP=100 (wsd_linear)` (`125M / 350M / 1B / 2.5B`), all strictly badged **`open`** (`val_loss = null`, `core_score = null`).
