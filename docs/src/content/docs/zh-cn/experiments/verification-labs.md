---
title: 假设验证实验室（36 项）
description: 可由 CLI 单独触发并复现的 36 项控制变量验证实验。
---

所有实验均可在本地 CPU 秒级确定性复现（详见[交互实验室视图](https://zaychikliu.github.io/lm-hub/#ablations)）：

```bash
python3 -m lmhub conjectures --all
```

| 编号 | 分类 | 标题 | CLI 运行命令 | 结论 |
|---|---|---|---|---|
| [`gdn2_spectral_clamp_vs_jproj`](https://zaychikliu.github.io/lm-hub/#ablations?lab=gdn2_spectral_clamp_vs_jproj) | `numerics` | GDN-2 contraction controls | `python3 -m lmhub conjectures --lab gdn2_spectral_clamp_vs_jproj` | verified |
| [`stiefel_analytic_msign_vs_lbfgs`](https://zaychikliu.github.io/lm-hub/#ablations?lab=stiefel_analytic_msign_vs_lbfgs) | `optimizer` | Stiefel analytic tangent map | `python3 -m lmhub conjectures --lab stiefel_analytic_msign_vs_lbfgs` | verified |
| [`situ_glu_vs_swiglu_alignment`](https://zaychikliu.github.io/lm-hub/#ablations?lab=situ_glu_vs_swiglu_alignment) | `numerics` | Aligned gated activation bounds | `python3 -m lmhub conjectures --lab situ_glu_vs_swiglu_alignment` | verified |
| [`moegate_renorm_and_scoring_rules`](https://zaychikliu.github.io/lm-hub/#ablations?lab=moegate_renorm_and_scoring_rules) | `routing` | Gate normalization and proper scores | `python3 -m lmhub conjectures --lab moegate_renorm_and_scoring_rules` | verified |
| [`beta_householder_bf16_ceiling`](https://zaychikliu.github.io/lm-hub/#ablations?lab=beta_householder_bf16_ceiling) | `numerics` | Householder beta ceiling | `python3 -m lmhub conjectures --lab beta_householder_bf16_ceiling` | mechanism_demonstrated |
| [`v_quant_mxfp8_causality_leak`](https://zaychikliu.github.io/lm-hub/#ablations?lab=v_quant_mxfp8_causality_leak) | `causality` | Causal V quantization | `python3 -m lmhub conjectures --lab v_quant_mxfp8_causality_leak` | verified |
| [`expert_choice_future_leakage_vs_dlm`](https://zaychikliu.github.io/lm-hub/#ablations?lab=expert_choice_future_leakage_vs_dlm) | `causality` | Expert Choice causal boundary | `python3 -m lmhub conjectures --lab expert_choice_future_leakage_vs_dlm` | mechanism_demonstrated |
| [`attention_key_shift_invariance`](https://zaychikliu.github.io/lm-hub/#ablations?lab=attention_key_shift_invariance) | `numerics` | Attention key-shift conservation | `python3 -m lmhub conjectures --lab attention_key_shift_invariance` | mechanism_demonstrated |
| [`rope_slash_pattern_and_drope`](https://zaychikliu.github.io/lm-hub/#ablations?lab=rope_slash_pattern_and_drope) | `position` | RoPE slash patterns and dynamic drop | `python3 -m lmhub conjectures --lab rope_slash_pattern_and_drope` | mixed |
| [`shortconv_kv_alignment_and_dynamic`](https://zaychikliu.github.io/lm-hub/#ablations?lab=shortconv_kv_alignment_and_dynamic) | `memory` | Short convolution alignment | `python3 -m lmhub conjectures --lab shortconv_kv_alignment_and_dynamic` | mixed |
| [`ttt_mlp_layer1_fight`](https://zaychikliu.github.io/lm-hub/#ablations?lab=ttt_mlp_layer1_fight) | `memory` | TTT first-layer adaptation | `python3 -m lmhub conjectures --lab ttt_mlp_layer1_fight` | mixed |
| [`lact_dot_vs_squared_loss`](https://zaychikliu.github.io/lm-hub/#ablations?lab=lact_dot_vs_squared_loss) | `memory` | LaCT inner objectives | `python3 -m lmhub conjectures --lab lact_dot_vs_squared_loss` | mixed |
| [`dlm_multiepoch_and_order_mixture`](https://zaychikliu.github.io/lm-hub/#ablations?lab=dlm_multiepoch_and_order_mixture) | `diffusion` | DLM epochs and order mixtures | `python3 -m lmhub conjectures --lab dlm_multiepoch_and_order_mixture` | mechanism_demonstrated |
| [`rlvr_mismatch_tis_gspo_rzero`](https://zaychikliu.github.io/lm-hub/#ablations?lab=rlvr_mismatch_tis_gspo_rzero) | `rl` | RLVR mismatch correction | `python3 -m lmhub conjectures --lab rlvr_mismatch_tis_gspo_rzero` | mixed |
| [`sparse_rl_lora_bf16_vanishing_sr`](https://zaychikliu.github.io/lm-hub/#ablations?lab=sparse_rl_lora_bf16_vanishing_sr) | `precision` | Small-update survival | `python3 -m lmhub conjectures --lab sparse_rl_lora_bf16_vanishing_sr` | mechanism_demonstrated |
| [`hyperball_angular_lr_control`](https://zaychikliu.github.io/lm-hub/#ablations?lab=hyperball_angular_lr_control) | `optimizer` | Angular learning-rate control | `python3 -m lmhub conjectures --lab hyperball_angular_lr_control` | mixed |
| [`muon_momentum_warmup_and_contra_soft`](https://zaychikliu.github.io/lm-hub/#ablations?lab=muon_momentum_warmup_and_contra_soft) | `optimizer` | Momentum and spectral schedules | `python3 -m lmhub conjectures --lab muon_momentum_warmup_and_contra_soft` | mixed |
| [`rht_protected_moe_combine`](https://zaychikliu.github.io/lm-hub/#ablations?lab=rht_protected_moe_combine) | `precision` | Hadamard expert combination | `python3 -m lmhub conjectures --lab rht_protected_moe_combine` | mixed |
| [`neumann_flashbias_stochastic_spec_oracles`](https://zaychikliu.github.io/lm-hub/#ablations?lab=neumann_flashbias_stochastic_spec_oracles) | `oracles` | Algebra and decoding oracles | `python3 -m lmhub conjectures --lab neumann_flashbias_stochastic_spec_oracles` | verified |
| [`engram_wd_phonebook_and_nc1_tracking`](https://zaychikliu.github.io/lm-hub/#ablations?lab=engram_wd_phonebook_and_nc1_tracking) | `memory` | Memory decay and parity tracking | `python3 -m lmhub conjectures --lab engram_wd_phonebook_and_nc1_tracking` | mechanism_demonstrated |
| [`fp4_tail_exposure_cdf_odo_and_cancellation`](https://zaychikliu.github.io/lm-hub/#ablations?lab=fp4_tail_exposure_cdf_odo_and_cancellation) | `precision` | Precision tails and backward cancellation | `python3 -m lmhub conjectures --lab fp4_tail_exposure_cdf_odo_and_cancellation` | mechanism_demonstrated |
| [`swa_expert_collapse_sink_rescue`](https://zaychikliu.github.io/lm-hub/#ablations?lab=swa_expert_collapse_sink_rescue) | `routing` | Window and sink routing factorial | `python3 -m lmhub conjectures --lab swa_expert_collapse_sink_rescue` | mixed |
| [`hybrid_competing_learning`](https://zaychikliu.github.io/lm-hub/#ablations?lab=hybrid_competing_learning) | `hybrid` | Competing local/global learning | `python3 -m lmhub conjectures --lab hybrid_competing_learning` | mixed |
| [`asymmetric_householder_2n_blowup`](https://zaychikliu.github.io/lm-hub/#ablations?lab=asymmetric_householder_2n_blowup) | `numerics` | Asymmetric recurrence blowup | `python3 -m lmhub conjectures --lab asymmetric_householder_2n_blowup` | mixed |
| [`stable_gdn2_sqrt_t_bound`](https://zaychikliu.github.io/lm-hub/#ablations?lab=stable_gdn2_sqrt_t_bound) | `numerics` | Stable GDN-2 state growth | `python3 -m lmhub conjectures --lab stable_gdn2_sqrt_t_bound` | verified |
| [`model_carving_vs_batch_early_exit`](https://zaychikliu.github.io/lm-hub/#ablations?lab=model_carving_vs_batch_early_exit) | `depth` | Static carving and batch utilization | `python3 -m lmhub conjectures --lab model_carving_vs_batch_early_exit` | mechanism_demonstrated |
| [`platos_key_procrustes_transfer`](https://zaychikliu.github.io/lm-hub/#ablations?lab=platos_key_procrustes_transfer) | `representation` | Orthogonal feature-space transfer | `python3 -m lmhub conjectures --lab platos_key_procrustes_transfer` | verified |
| [`convextok_lp_bound_and_i32_audit`](https://zaychikliu.github.io/lm-hub/#ablations?lab=convextok_lp_bound_and_i32_audit) | `tokenization` | Vocabulary compression and counter width | `python3 -m lmhub conjectures --lab convextok_lp_bound_and_i32_audit` | verified |
| [`loop_moe_router_specialization_vs_collapse`](https://zaychikliu.github.io/lm-hub/#ablations?lab=loop_moe_router_specialization_vs_collapse) | `routing` | Loop expert specialization | `python3 -m lmhub conjectures --lab loop_moe_router_specialization_vs_collapse` | verified |
| [`loop_kv_augmentation_idempotence_and_cache_oracle`](https://zaychikliu.github.io/lm-hub/#ablations?lab=loop_kv_augmentation_idempotence_and_cache_oracle) | `oracles` | Loop cache augmentation oracle | `python3 -m lmhub conjectures --lab loop_kv_augmentation_idempotence_and_cache_oracle` | verified |
| [`loop_residual_conditioning_and_depth_stability`](https://zaychikliu.github.io/lm-hub/#ablations?lab=loop_residual_conditioning_and_depth_stability) | `depth` | Loop residual conditioning | `python3 -m lmhub conjectures --lab loop_residual_conditioning_and_depth_stability` | verified |
| [`mor_moe_joint_routing_and_fragmentation`](https://zaychikliu.github.io/lm-hub/#ablations?lab=mor_moe_joint_routing_and_fragmentation) | `routing` | Joint depth and expert routing | `python3 -m lmhub conjectures --lab mor_moe_joint_routing_and_fragmentation` | verified |
| [`sparse_moe_algorithmic_vs_executed_flops_audit`](https://zaychikliu.github.io/lm-hub/#ablations?lab=sparse_moe_algorithmic_vs_executed_flops_audit) | `compute` | Sparse expert cost accounting | `python3 -m lmhub conjectures --lab sparse_moe_algorithmic_vs_executed_flops_audit` | verified |
| [`mla_qknorm_absorption_and_loop_count_params_oracle`](https://zaychikliu.github.io/lm-hub/#ablations?lab=mla_qknorm_absorption_and_loop_count_params_oracle) | `oracles` | Latent attention and depth oracles | `python3 -m lmhub conjectures --lab mla_qknorm_absorption_and_loop_count_params_oracle` | verified |
| [`derf_vs_dyt_and_norm_jacobian_bounds`](https://zaychikliu.github.io/lm-hub/#ablations?lab=derf_vs_dyt_and_norm_jacobian_bounds) | `numerics` | Normalization Jacobian bounds | `python3 -m lmhub conjectures --lab derf_vs_dyt_and_norm_jacobian_bounds` | verified |
| [`dr_grpo_and_gmpo_variance_stability`](https://zaychikliu.github.io/lm-hub/#ablations?lab=dr_grpo_and_gmpo_variance_stability) | `rl` | Policy normalization and ratio variance | `python3 -m lmhub conjectures --lab dr_grpo_and_gmpo_variance_stability` | verified |
