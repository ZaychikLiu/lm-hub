---
title: Telemetry & Optimizers
description: Supported optimizers, role-based parameter partitioning, and internal health signals.
---

## Supported Optimizers (`lmhub/optim/optimizers.py`)

`build_optimizer` supports the registered optimizers all covered in `OPTIMIZER_COST_KEYS`:

- **First-order & adaptive**: `adamw`, `ademamix`, `adam_atan2`, `cautious_adamw`, `lion`, `schedule_free`, `galore_hybrid`
- **Orthogonalized / matrix geometry**: `muon_hybrid`, `muon_clip`, `cautious_muon`, `normuon_hybrid`, `contra_soft_muon`, `hyperball_hybrid`, `sso_hybrid`, `soap_hybrid`, `dion_hybrid`, `mars_hybrid`, `polar_adamw`, `scion_hybrid`, `transport_muon`, `muonr_hybrid`, `echelon_hybrid`

Role assignment (`model.parameter_groups_by_role()`) guarantees orthogonal updates target only 2D hidden `matrix_muon` tensors while embeddings, routers, and 1D norms/gates remain on role-matched schedules (`norm_1d`, `gate_1d`, and `memory_no_wd` enforce `weight_decay = 0.0`).

## Health Telemetry Signals (`lmhub/optim/telemetry.py`)

Every measured step logs: `grad_norm`, `lm_head_grad_norm`, `update_to_weight_rms`, `max_attn_logit`, `attn_entropy`, `hidden_rms_max`, `absmax_to_rms`, `moe_max_vio`, `moe_load_cv`, `moe_dead_frac`, `moe_tie_ratio`, `effective_rank`, `nll_p99`, and automated `alerts` (e.g. `rank_collapse`, `moe_load_imbalance`, `logit_spike`).
