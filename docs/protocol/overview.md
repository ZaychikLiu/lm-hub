# Protocol Overview

LM Hub treats architectural comparison as a strict experimental contract: candidate designs share the same dataset stream, tokenizer, batch size, optimizer routing policy, learning-rate schedule, random seed, and evaluation checkpoints.

## Fairness Pillars

1. **Matched Compute Budget**: Every IsoFLOP comparison adjusts width (`d_model` or `d_ff`) automatically until theoretical forward + backward FLOPs per token match the `dense_gqa` baseline within **1.0% preflight** (**1.5% preflight** for single-variable ablation suites) and **2.0% cumulative**.
2. **Dual Quality Metrics**: Validation BPB (`val_bpb`) and cross-entropy loss (`val_loss`) are never reported alone — every run pairs language modeling loss with Multi-Query Associative Recall (`mqar_acc`) and in-context induction (`induction_acc`) to expose finite-state capacity limits.
3. **Train–Infer Parity**: Linear, delta-rule, and chunkwise recurrent mixers must pass a canonical FP32 equivalence check (`max_abs_diff < 1e-4`) between parallel chunkwise training and sequential step-by-step decoding, plus batch-invariance checks.
4. **Triple Alignment Disclosure**: Whenever weight tying, looping, or sparse MoE routing decouples parameter counts from compute or KV footprint, LM Hub reports all four quantities explicitly:
   - Total parameters (`params_total`)
   - Active parameters per token (`params_active`)
   - Effective geometric-mean parameters (`params_effective`)
   - Dynamic `kv_or_state_bytes_per_token` alongside static `fixed_state_bytes`

## Health Telemetry (14 Signals)

Every run emits 14 continuous stability signals, including `grad_norm`, `lm_head_grad_norm`, `update_to_weight_rms`, `max_attn_logit`, `attn_entropy`, `hidden_rms_max`, `absmax_to_rms`, MoE violation/CV/dead/tie statistics, `effective_rank`, and tail `nll_p99`.
