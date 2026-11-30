---
title: 假设验证实验室（24 项）
description: 可由 CLI 单独触发并复现的 24 项控制变量验证实验。
---

所有实验均可在本地 CPU 秒级确定性复现（详见[交互实验室视图](https://zaychikliu.github.io/lm-hub/#ablations)）：

```bash
python3 -m lmhub conjectures --all
```

| 编号 | 分类 | 标题 | CLI 运行命令 | 结论 |
|---|---|---|---|---|
| `beta_householder_bf16_ceiling` | `numerics` | Householder beta ceiling | `python3 -m lmhub conjectures --lab beta_householder_bf16_ceiling` | mechanism_demonstrated |
| `v_quant_mxfp8_causality_leak` | `causality` | Causal V quantization | `python3 -m lmhub conjectures --lab v_quant_mxfp8_causality_leak` | verified |
| `expert_choice_future_leakage_vs_dlm` | `causality` | Expert Choice causal boundary | `python3 -m lmhub conjectures --lab expert_choice_future_leakage_vs_dlm` | mechanism_demonstrated |
| `attention_key_shift_invariance` | `numerics` | Attention key-shift conservation | `python3 -m lmhub conjectures --lab attention_key_shift_invariance` | mechanism_demonstrated |
| `rope_slash_pattern_and_drope` | `position` | RoPE slash patterns and dynamic drop | `python3 -m lmhub conjectures --lab rope_slash_pattern_and_drope` | mixed |
| `shortconv_kv_alignment_and_dynamic` | `memory` | Short convolution alignment | `python3 -m lmhub conjectures --lab shortconv_kv_alignment_and_dynamic` | mixed |
| `ttt_mlp_layer1_fight` | `memory` | TTT first-layer adaptation | `python3 -m lmhub conjectures --lab ttt_mlp_layer1_fight` | mixed |
| `lact_dot_vs_squared_loss` | `memory` | LaCT inner objectives | `python3 -m lmhub conjectures --lab lact_dot_vs_squared_loss` | mixed |
| `dlm_multiepoch_and_order_mixture` | `diffusion` | DLM epochs and order mixtures | `python3 -m lmhub conjectures --lab dlm_multiepoch_and_order_mixture` | mechanism_demonstrated |
| `rlvr_mismatch_tis_gspo_rzero` | `rl` | RLVR mismatch correction | `python3 -m lmhub conjectures --lab rlvr_mismatch_tis_gspo_rzero` | mixed |
| `sparse_rl_lora_bf16_vanishing_sr` | `precision` | Small-update survival | `python3 -m lmhub conjectures --lab sparse_rl_lora_bf16_vanishing_sr` | mechanism_demonstrated |
| `hyperball_angular_lr_control` | `optimizer` | Angular learning-rate control | `python3 -m lmhub conjectures --lab hyperball_angular_lr_control` | mixed |
| `muon_momentum_warmup_and_contra_soft` | `optimizer` | Momentum and spectral schedules | `python3 -m lmhub conjectures --lab muon_momentum_warmup_and_contra_soft` | mixed |
| `rht_protected_moe_combine` | `precision` | Hadamard expert combination | `python3 -m lmhub conjectures --lab rht_protected_moe_combine` | mixed |
| `neumann_flashbias_stochastic_spec_oracles` | `oracles` | Algebra and decoding oracles | `python3 -m lmhub conjectures --lab neumann_flashbias_stochastic_spec_oracles` | verified |
| `engram_wd_phonebook_and_nc1_tracking` | `memory` | Memory decay and parity tracking | `python3 -m lmhub conjectures --lab engram_wd_phonebook_and_nc1_tracking` | mechanism_demonstrated |
| `fp4_tail_exposure_cdf_odo_and_cancellation` | `precision` | Precision tails and backward cancellation | `python3 -m lmhub conjectures --lab fp4_tail_exposure_cdf_odo_and_cancellation` | mechanism_demonstrated |
| `swa_expert_collapse_sink_rescue` | `routing` | Window and sink routing factorial | `python3 -m lmhub conjectures --lab swa_expert_collapse_sink_rescue` | mixed |
| `hybrid_competing_learning` | `hybrid` | Competing local/global learning | `python3 -m lmhub conjectures --lab hybrid_competing_learning` | mixed |
| `asymmetric_householder_2n_blowup` | `numerics` | Asymmetric recurrence blowup | `python3 -m lmhub conjectures --lab asymmetric_householder_2n_blowup` | mixed |
| `stable_gdn2_sqrt_t_bound` | `numerics` | Stable GDN-2 state growth | `python3 -m lmhub conjectures --lab stable_gdn2_sqrt_t_bound` | verified |
| `model_carving_vs_batch_early_exit` | `depth` | Static carving and batch utilization | `python3 -m lmhub conjectures --lab model_carving_vs_batch_early_exit` | mechanism_demonstrated |
| `platos_key_procrustes_transfer` | `representation` | Orthogonal feature-space transfer | `python3 -m lmhub conjectures --lab platos_key_procrustes_transfer` | verified |
| `convextok_lp_bound_and_i32_audit` | `tokenization` | Vocabulary compression and counter width | `python3 -m lmhub conjectures --lab convextok_lp_bound_and_i32_audit` | verified |
