---
title: Telemetry & Optimizers
description: Supported optimizers, role-based parameter partitioning, and internal health signals.
---

## Supported Optimizers (`lmhub/optim/optimizers.py`)

`build_optimizer` supports **30 registered optimizers** all covered in `OPTIMIZER_COST_KEYS`:

- **First-order & adaptive**: `adamw`, `ademamix`, `adam_atan2`, `cautious_adamw`, `lion`, `schedule_free`, `galore_hybrid`
- **Orthogonalized, Kronecker & matrix geometry**: `muon_hybrid`, `muon_clip`, `cautious_muon`, `normuon_hybrid`, `contra_soft_muon`, `hyperball_hybrid`, `sso_hybrid`, `soap_hybrid`, `dion_hybrid`, `mars_hybrid`, `polar_adamw`, `polar_express_hybrid`, `newton_muon`, `scion_hybrid`, `transport_muon`, `muonr_hybrid`, `echelon_hybrid`, `anvil_hybrid`, `streaming_muon`, `psgd_kron`, `shampoo_hybrid`, `muonh`, `pion`

`pion` performs spectrum-preserving orthogonal-equivalence updates on 2D `matrix_muon` tensors using skew-symmetric generators (`m_out`, `m_in`) with `exp` or `cayley` retractions (`weight_decay = 0.0`). `muonh` applies Frobenius-norm-preserving `MuonH` / `AdamH` updates on matrix and vector parameter groups while keeping protected embeddings/norms/gates disjoint. Role assignment (`model.parameter_groups_by_role()`) guarantees orthogonal updates target only 2D hidden `matrix_muon` tensors while embeddings, routers, and 1D norms/gates remain on role-matched schedules (`norm_1d`, `gate_1d`, and `memory_no_wd` enforce `weight_decay = 0.0`). `apply_qk_clip` handles both standard linear projections and parametrized BitNet ternary layers.

`anvil_hybrid` mixes fast/slow momentum rails, applies six minimax quintic maps after Frobenius-margin normalization, and uses slow-rail sign agreement for cautious decay. `streaming_muon` caches a right subspace and uses shifted Cholesky QR (SCQR), with standard QR fallback. Both retain AdamW for protected parameter roles.

The analytic Stiefel helper reduces tall-matrix skew-sign calculations through QR to at most `2m × 2m`; its rectangular result is not guaranteed to solve the spectral steepest-descent dual. For `(m,n)=(out,in)` weights, Moonlight scaling is `0.2 sqrt(max(m,n))`, while the local `spectral_mup` option includes the official floor, `sqrt(max(1,m/n))`. Equal Adam betas are an experimental choice: constant positive gradient rescaling cancels when epsilon is negligible even for unequal betas, and arbitrary time-varying scaling is a different claim. See [optimizer mechanisms and limitations](../../methods/optimizers-and-precision/) for equations and public sources.

## Health Telemetry Signals & Forensics (`lmhub/optim/telemetry.py`)

Every measured step logs 14 health signals: `grad_norm`, `lm_head_grad_norm`, `update_to_weight_rms`, `max_attn_logit`, `attn_entropy`, `hidden_rms_max`, `absmax_to_rms`, `moe_max_vio`, `moe_load_cv`, `moe_dead_frac`, `moe_tie_ratio`, `effective_rank`, `nll_p99`, and automated `alerts` (e.g. `rank_collapse`, `moe_load_imbalance`, `logit_spike`). `InternalHealthMonitor` also records per-role Frobenius norms (`weight_frobenius_total`, `weight_frobenius_by_role`, `weight_frobenius_init_by_role`, `weight_frobenius_delta_by_role`) across `matrix_muon`, `lm_head`, `norm_1d`, `q_norm_k_norm`, and `moe_router`, with `normalized_weight_norm_trajectories` and `detect_role_norm_anomalies` flagging divergent role trajectories. `SpikeForensicsTracker` tracks robust MAD z-scores across loss/grad/logits/weights to attribute sudden training spikes cleanly (`bad_batch_data_outlier`, attention logit explosion, or LR transitions).
