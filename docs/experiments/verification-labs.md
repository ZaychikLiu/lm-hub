# Verification Labs (24 Hypotheses)

Beyond aggregate benchmark losses, LM Hub ships **24 deterministic CPU-verifiable hypothesis labs** (`lmhub/experiments/conjectures.py`) designed to expose subtle failure modes, invariance breaks, and precision hazards directly in code.

## Coverage by Category

- **Numerically Sensitive Kernels & Quantization**:
  - Householder DeltaNet BF16 decay stability boundary (`beta_max` ceiling)
  - Causal V per-token/block MXFP8 scaling vs suffix outlier leakage
  - FP4 tail exposure CDF & backward gradient cancellation
  - BF16 round-to-nearest vs stochastic rounding update survival
  - Hadamard basis reduction outlier mitigation across MoE experts
- **Attention, Convolutions & Sequence Mixers**:
  - Softmax key-shift invariance under constant vector offsets
  - RoPE slash-pattern locality and DroPE dynamic drop stability
  - Shared vs dynamic short convolution across K/V recall alignment
  - Two-layer `TTT-MLP` adaptation vs linear `TTT` and `LaCT` inner losses
  - Neumann inverse & FlashBias oracle comparisons
  - Asymmetric rank-1 recurrent state amplification probe
  - `stable_gdn2_sqrt_t_bound`: symmetric erase & decay-constrained write bounding state growth at $O(\sqrt{T})$ with chunk/recurrent parity $< 10^{-4}$
  - Windowed attention & learnable sink routing factorial
  - Hybrid local/global learning competition under LR throttling
- **Architecture, Optimization & Alignment**:
  - Block-diffusion vs autoregressive causal routing boundary
  - Diffusion reveal-order Jensen mixture gap (`logsumexp` vs mean order)
  - RLVR rollout-policy distribution mismatch (`TIS` & sequence-level correction)
  - Hyperball vs Muon angular step matching and momentum warmup
  - Engram weight-decay exclusion & parity state-tracking diagnostics
  - `model_carving_vs_batch_early_exit`: static sublayer carving FLOPs savings vs batched early-exit utilization bottleneck
  - `platos_key_procrustes_transfer`: gradient-free orthogonal Procrustes alignment ($R^* = U V^\top$) across frozen representations
  - `convextok_lp_bound_and_i32_audit`: greedy merge vs convex LP compression bound, pretokenization normalization, and int32 pair-counter overflow audit

Inspect every lab interactively in the Observatory under `#ablations`, or run them locally from the CLI:

```bash
python3 -m lmhub conjectures --all --fast
```
