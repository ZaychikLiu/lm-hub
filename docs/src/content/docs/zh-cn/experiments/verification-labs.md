---
title: 假设验证实验室（42 项）
description: 可由 CLI 单独触发并复现的 42 项控制变量验证实验。
---

所有实验均可在本地 CPU 秒级确定性复现（详见[交互实验室视图](https://zaychikliu.github.io/lm-hub/#ablations)）：

```bash
python3 -m lmhub conjectures --all
```

| 编号 | 分类 | 标题 | CLI 运行命令 | 结论 |
|---|---|---|---|---|
| [`gdn2_spectral_clamp_vs_jproj`](https://zaychikliu.github.io/lm-hub/#ablations?lab=gdn2_spectral_clamp_vs_jproj) | `numerics` | GDN-2 contraction controls | `python3 -m lmhub conjectures --lab gdn2_spectral_clamp_vs_jproj` | 已验证 |
| [`stiefel_analytic_msign_vs_lbfgs`](https://zaychikliu.github.io/lm-hub/#ablations?lab=stiefel_analytic_msign_vs_lbfgs) | `optimizer` | Stiefel analytic tangent map | `python3 -m lmhub conjectures --lab stiefel_analytic_msign_vs_lbfgs` | 已验证 |
| [`situ_glu_vs_swiglu_alignment`](https://zaychikliu.github.io/lm-hub/#ablations?lab=situ_glu_vs_swiglu_alignment) | `numerics` | Aligned gated activation bounds | `python3 -m lmhub conjectures --lab situ_glu_vs_swiglu_alignment` | 已验证 |
| [`moegate_renorm_and_scoring_rules`](https://zaychikliu.github.io/lm-hub/#ablations?lab=moegate_renorm_and_scoring_rules) | `routing` | Gate normalization and proper scores | `python3 -m lmhub conjectures --lab moegate_renorm_and_scoring_rules` | 已验证 |
| [`beta_householder_bf16_ceiling`](https://zaychikliu.github.io/lm-hub/#ablations?lab=beta_householder_bf16_ceiling) | `numerics` | Householder beta ceiling | `python3 -m lmhub conjectures --lab beta_householder_bf16_ceiling` | 已验证 |
| [`v_quant_mxfp8_causality_leak`](https://zaychikliu.github.io/lm-hub/#ablations?lab=v_quant_mxfp8_causality_leak) | `causality` | Causal V quantization | `python3 -m lmhub conjectures --lab v_quant_mxfp8_causality_leak` | 已验证 |
| [`expert_choice_future_leakage_vs_dlm`](https://zaychikliu.github.io/lm-hub/#ablations?lab=expert_choice_future_leakage_vs_dlm) | `causality` | Expert Choice causal boundary | `python3 -m lmhub conjectures --lab expert_choice_future_leakage_vs_dlm` | 已验证 |
| [`attention_key_shift_invariance`](https://zaychikliu.github.io/lm-hub/#ablations?lab=attention_key_shift_invariance) | `numerics` | Attention key-shift conservation | `python3 -m lmhub conjectures --lab attention_key_shift_invariance` | 已验证 |
| [`rope_slash_pattern_and_drope`](https://zaychikliu.github.io/lm-hub/#ablations?lab=rope_slash_pattern_and_drope) | `position` | RoPE slash patterns and dynamic drop | `python3 -m lmhub conjectures --lab rope_slash_pattern_and_drope` | 已验证 |
| [`shortconv_kv_alignment_and_dynamic`](https://zaychikliu.github.io/lm-hub/#ablations?lab=shortconv_kv_alignment_and_dynamic) | `memory` | Short convolution alignment | `python3 -m lmhub conjectures --lab shortconv_kv_alignment_and_dynamic` | 已验证 |
| [`ttt_mlp_layer1_fight`](https://zaychikliu.github.io/lm-hub/#ablations?lab=ttt_mlp_layer1_fight) | `memory` | TTT first-layer adaptation | `python3 -m lmhub conjectures --lab ttt_mlp_layer1_fight` | 已验证 |
| [`lact_dot_vs_squared_loss`](https://zaychikliu.github.io/lm-hub/#ablations?lab=lact_dot_vs_squared_loss) | `memory` | LaCT inner objectives | `python3 -m lmhub conjectures --lab lact_dot_vs_squared_loss` | 已验证 |
| [`dlm_multiepoch_and_order_mixture`](https://zaychikliu.github.io/lm-hub/#ablations?lab=dlm_multiepoch_and_order_mixture) | `diffusion` | DLM epochs and order mixtures | `python3 -m lmhub conjectures --lab dlm_multiepoch_and_order_mixture` | 已验证 |
| [`rlvr_mismatch_tis_gspo_rzero`](https://zaychikliu.github.io/lm-hub/#ablations?lab=rlvr_mismatch_tis_gspo_rzero) | `rl` | RLVR mismatch correction | `python3 -m lmhub conjectures --lab rlvr_mismatch_tis_gspo_rzero` | 已验证 |
| [`sparse_rl_lora_bf16_vanishing_sr`](https://zaychikliu.github.io/lm-hub/#ablations?lab=sparse_rl_lora_bf16_vanishing_sr) | `precision` | Small-update survival | `python3 -m lmhub conjectures --lab sparse_rl_lora_bf16_vanishing_sr` | 已验证 |
| [`hyperball_angular_lr_control`](https://zaychikliu.github.io/lm-hub/#ablations?lab=hyperball_angular_lr_control) | `optimizer` | Angular learning-rate control | `python3 -m lmhub conjectures --lab hyperball_angular_lr_control` | 已验证 |
| [`muon_momentum_warmup_and_contra_soft`](https://zaychikliu.github.io/lm-hub/#ablations?lab=muon_momentum_warmup_and_contra_soft) | `optimizer` | Momentum and spectral schedules | `python3 -m lmhub conjectures --lab muon_momentum_warmup_and_contra_soft` | 已验证 |
| [`rht_protected_moe_combine`](https://zaychikliu.github.io/lm-hub/#ablations?lab=rht_protected_moe_combine) | `precision` | Hadamard expert combination | `python3 -m lmhub conjectures --lab rht_protected_moe_combine` | 已验证 |
| [`neumann_flashbias_stochastic_spec_oracles`](https://zaychikliu.github.io/lm-hub/#ablations?lab=neumann_flashbias_stochastic_spec_oracles) | `oracles` | Algebra and decoding oracles | `python3 -m lmhub conjectures --lab neumann_flashbias_stochastic_spec_oracles` | 已验证 |
| [`engram_wd_phonebook_and_nc1_tracking`](https://zaychikliu.github.io/lm-hub/#ablations?lab=engram_wd_phonebook_and_nc1_tracking) | `memory` | Memory decay and parity tracking | `python3 -m lmhub conjectures --lab engram_wd_phonebook_and_nc1_tracking` | 已验证 |
| [`fp4_tail_exposure_cdf_odo_and_cancellation`](https://zaychikliu.github.io/lm-hub/#ablations?lab=fp4_tail_exposure_cdf_odo_and_cancellation) | `precision` | Precision tails and backward cancellation | `python3 -m lmhub conjectures --lab fp4_tail_exposure_cdf_odo_and_cancellation` | 已验证 |
| [`swa_expert_collapse_sink_rescue`](https://zaychikliu.github.io/lm-hub/#ablations?lab=swa_expert_collapse_sink_rescue) | `routing` | Window and sink routing factorial | `python3 -m lmhub conjectures --lab swa_expert_collapse_sink_rescue` | 已验证 |
| [`hybrid_competing_learning`](https://zaychikliu.github.io/lm-hub/#ablations?lab=hybrid_competing_learning) | `hybrid` | Competing local/global learning | `python3 -m lmhub conjectures --lab hybrid_competing_learning` | 已验证 |
| [`asymmetric_householder_2n_blowup`](https://zaychikliu.github.io/lm-hub/#ablations?lab=asymmetric_householder_2n_blowup) | `numerics` | Asymmetric recurrence blowup | `python3 -m lmhub conjectures --lab asymmetric_householder_2n_blowup` | 已验证 |
| [`stable_gdn2_sqrt_t_bound`](https://zaychikliu.github.io/lm-hub/#ablations?lab=stable_gdn2_sqrt_t_bound) | `numerics` | Stable GDN-2 state growth | `python3 -m lmhub conjectures --lab stable_gdn2_sqrt_t_bound` | 已验证 |
| [`model_carving_vs_batch_early_exit`](https://zaychikliu.github.io/lm-hub/#ablations?lab=model_carving_vs_batch_early_exit) | `depth` | Static carving and batch utilization | `python3 -m lmhub conjectures --lab model_carving_vs_batch_early_exit` | 机制已验证 |
| [`platos_key_procrustes_transfer`](https://zaychikliu.github.io/lm-hub/#ablations?lab=platos_key_procrustes_transfer) | `representation` | Orthogonal feature-space transfer | `python3 -m lmhub conjectures --lab platos_key_procrustes_transfer` | 已验证 |
| [`convextok_lp_bound_and_i32_audit`](https://zaychikliu.github.io/lm-hub/#ablations?lab=convextok_lp_bound_and_i32_audit) | `tokenization` | Vocabulary compression and counter width | `python3 -m lmhub conjectures --lab convextok_lp_bound_and_i32_audit` | 已验证 |
| [`loop_moe_router_specialization_vs_collapse`](https://zaychikliu.github.io/lm-hub/#ablations?lab=loop_moe_router_specialization_vs_collapse) | `routing` | Loop expert specialization | `python3 -m lmhub conjectures --lab loop_moe_router_specialization_vs_collapse` | 已验证 |
| [`loop_kv_augmentation_idempotence_and_cache_oracle`](https://zaychikliu.github.io/lm-hub/#ablations?lab=loop_kv_augmentation_idempotence_and_cache_oracle) | `oracles` | Loop cache augmentation oracle | `python3 -m lmhub conjectures --lab loop_kv_augmentation_idempotence_and_cache_oracle` | 已验证 |
| [`loop_residual_conditioning_and_depth_stability`](https://zaychikliu.github.io/lm-hub/#ablations?lab=loop_residual_conditioning_and_depth_stability) | `depth` | Loop residual conditioning | `python3 -m lmhub conjectures --lab loop_residual_conditioning_and_depth_stability` | 已验证 |
| [`mor_moe_joint_routing_and_fragmentation`](https://zaychikliu.github.io/lm-hub/#ablations?lab=mor_moe_joint_routing_and_fragmentation) | `routing` | Joint depth and expert routing | `python3 -m lmhub conjectures --lab mor_moe_joint_routing_and_fragmentation` | 已验证 |
| [`sparse_moe_algorithmic_vs_executed_flops_audit`](https://zaychikliu.github.io/lm-hub/#ablations?lab=sparse_moe_algorithmic_vs_executed_flops_audit) | `compute` | Sparse expert cost accounting | `python3 -m lmhub conjectures --lab sparse_moe_algorithmic_vs_executed_flops_audit` | 已验证 |
| [`mla_qknorm_absorption_and_loop_count_params_oracle`](https://zaychikliu.github.io/lm-hub/#ablations?lab=mla_qknorm_absorption_and_loop_count_params_oracle) | `oracles` | Latent attention and depth oracles | `python3 -m lmhub conjectures --lab mla_qknorm_absorption_and_loop_count_params_oracle` | 已验证 |
| [`derf_vs_dyt_and_norm_jacobian_bounds`](https://zaychikliu.github.io/lm-hub/#ablations?lab=derf_vs_dyt_and_norm_jacobian_bounds) | `numerics` | Normalization Jacobian bounds | `python3 -m lmhub conjectures --lab derf_vs_dyt_and_norm_jacobian_bounds` | 已验证 |
| [`dr_grpo_and_gmpo_variance_stability`](https://zaychikliu.github.io/lm-hub/#ablations?lab=dr_grpo_and_gmpo_variance_stability) | `rl` | Policy normalization and ratio variance | `python3 -m lmhub conjectures --lab dr_grpo_and_gmpo_variance_stability` | 已验证 |
| [`precond_gdn_atk_eigenstability`](https://zaychikliu.github.io/lm-hub/#ablations?lab=precond_gdn_atk_eigenstability) | `numerics` | ATK preconditioning and parity | `python3 -m lmhub conjectures --lab precond_gdn_atk_eigenstability` | 已验证 |
| [`momentum_deltanet_and_gka_parity`](https://zaychikliu.github.io/lm-hub/#ablations?lab=momentum_deltanet_and_gka_parity) | `numerics` | Momentum DeltaNet and GKA Chebyshev oracle | `python3 -m lmhub conjectures --lab momentum_deltanet_and_gka_parity` | 已验证 |
| [`stickbreaking_parallax_and_cla_kv`](https://zaychikliu.github.io/lm-hub/#ablations?lab=stickbreaking_parallax_and_cla_kv) | `kv_friendly` | Stick-breaking, Parallax, and KV sharing | `python3 -m lmhub conjectures --lab stickbreaking_parallax_and_cla_kv` | 已验证 |
| [`polar_express_vs_ns_and_psgd_shampoo`](https://zaychikliu.github.io/lm-hub/#ablations?lab=polar_express_vs_ns_and_psgd_shampoo) | `optimizer` | Polar Express, PSGD-Kron, and Shampoo | `python3 -m lmhub conjectures --lab polar_express_vs_ns_and_psgd_shampoo` | 已验证 |
| [`doc_packing_and_kv_quant_fidelity`](https://zaychikliu.github.io/lm-hub/#ablations?lab=doc_packing_and_kv_quant_fidelity) | `causality` | Packed boundary isolation and KV quantization | `python3 -m lmhub conjectures --lab doc_packing_and_kv_quant_fidelity` | 已验证 |
| [`completep_and_posttrain_invariants`](https://zaychikliu.github.io/lm-hub/#ablations?lab=completep_and_posttrain_invariants) | `scaling` | CompleteP scaling and post-training invariants | `python3 -m lmhub conjectures --lab completep_and_posttrain_invariants` | 已验证 |
