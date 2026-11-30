---
title: μP Coordinate Checks
description: Width-invariance verification for Standard Parameterization (SP) vs Maximal Update Parameterization (μP).
---

Hyperparameters tuned at `d=128` transfer cleanly to `d=1024` only when layerwise activation RMS, per-step `Δh` RMS, and output logit RMS stay width-invariant (`slope ≈ 0`).

```bash
python3 -m lmhub mup-check --preset dense_gqa
```

`run_coordinate_check()` (`lmhub/scaling/mup.py`) sweeps `d_model = 128 → 1024` on deterministic inputs, logs `act_rms`, `delta_h_rms`, and `logit_rms` slopes on log-width axes for both `SP` and `muP`, and verifies variance boundedness. `apply_completep_scaling()` and `verify_hp_transfer_grid()` extend transfer diagnostics jointly across width and depth (`alpha_depth`) while preserving `_lmhub_role == "gate_1d"` identity matrices such as `talking_heads`.
