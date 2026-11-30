---
title: Sparse Attention & KV Caches
description: Sparse Attention & KV Caches reference mechanisms, interfaces, and evidence boundaries.
---

Cache compression, token selection, and cross-layer sharing solve different costs. Compare them with [sparse and KV ablations](https://zaychikliu.github.io/lm-hub/#ablations?suite=sparse_and_kv_families). Implementations live in `mixers/attention.py`, `mixers/sparse.py`, and `mixers/hybrid.py` under `lmhub/models/`.

## Cache representations

For batch `B`, sequence length `T`, stored KV heads `Hkv`, head width `D`, layers `L`, and bytes per element `s`, ordinary KV storage is `2 B T Hkv D L s`. GQA reduces `Hkv`; it does not reduce the number of query heads. [MLA](https://arxiv.org/abs/2405.04434) stores a compressed latent representation; [TPA](https://arxiv.org/abs/2501.06425) factorizes token-conditioned head and channel factors.

```text
MLA: c_t = W_down x_t;  k_t = W_up,k c_t;  v_t = W_up,v c_t
TPA: K_t = Σ_(r=1..Rk) a_(t,r) b_(t,r)ᵀ
     factor storage per token ≈ Rk(Hkv + D) + Rv(Hkv + D)
```

These expressions omit any separately cached positional component. Count the actual tensors and ranks before claiming a reduction. Local `MLAMixer` and `TPAMixer` expose the factorization for inspection; expanding factors to full keys and values during reference attention does not prove a compressed serving path. [Inspect MLA](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla).


Absorbed MLA decode moves the content key up-projection into the query and delays value expansion until after attention:

```text
q'_h = W_up,k,hᵀ q_h
score_(t,j,h) = (q'_hᵀ c_j + q_R,t,hᵀ k_R,j) / sqrt(d_content + d_R)
o_h = W_up,v,h Σ_j p_(t,j,h) c_j
cache bytes per layer = B T (kv_lora_rank + d_R) s
```

The RoPE key term is cached separately and shared across heads. Local absorption requires `mla_absorb_decode`, a one-token query, disabled per-head QK normalization, and no incompatible value augmentation/embedding. Unsupported combinations use explicit projections; test the absorbed and expanded paths with identical cache tensors.

## Cross-layer sharing and hybrid heads

[YOCO](https://arxiv.org/abs/2405.05254) separates self-decoding from cross-decoding, allowing later layers to reuse context. Local `yoco` and `yoco_pp` select `YOCOCrossAttentionMixer`; `yoco_pp` is a local variant label, not a verified paper identity. Sharing keys/values across layers requires compatible shapes and a deliberately chosen producer. Reusing stale hidden-state projections across decoding steps is a different approximation.

[Hymba](https://arxiv.org/abs/2411.13676) combines attention and state-space heads. The local `HymbaMixer` prepends causal meta tokens, runs GQA and Mamba-2 branches in parallel, and mixes each head with a learned sigmoid gate before projection. It demonstrates fusion semantics; production cross-layer sharing and kernel efficiency require separate validation. Compare [YOCO](https://zaychikliu.github.io/lm-hub/#atlas?preset=yoco) and [KDA/MLA hybrid](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_kda_mla_3_1).


[Universal YOCO / YOCO-U](https://arxiv.org/abs/2604.01220) restricts recursive computation to the self-decoder while retaining a shared global KV cache. The local `loop_yoco_u_moe` preset combines `loop_mode='yoco_u'` with MoE. `yoco_pp` (YOCO++) is a separate local cross-layer-context variant; the YOCO-U citation should not be relabeled as a YOCO++ paper. Cache ownership must follow the executed producer schedule, including recurrence boundaries.

## Sparse context selection

For a causal selected set `J_t ⊆ {0,…,t}`, attention reads only the chosen context mathematically.

```text
p_tj = exp(q_tᵀk_j / sqrt(D)) / Σ_(i∈J_t) exp(q_tᵀk_i / sqrt(D))
y_t  = Σ_(j∈J_t) p_tj v_j
```

| Mixer | Selection mechanism | What must still be charged |
|---|---|---|
| `nsa` | Compressed context, selected context, local window | Compression, branch gates, selection and retained KV |
| `moba` | Content-based block routing | Block summaries, routing and active-block reads |
| `dsa` | Lightweight learned indexer | Indexer projections/scores and selected attention |
| `seer` | Local reference selector with learned gates | Selector work and full reference score buffers |

[NSA](https://arxiv.org/abs/2502.11089) and [MoBA](https://arxiv.org/abs/2502.13189) verify the paper mechanisms. The precise DSA and Seer bibliography is not independently verified here; their rows describe repository mechanisms. Masking a dense score matrix can validate selections while still executing quadratic work. Preserve both algorithmic and executed-reference cost columns. Selecting fewer context tokens also does not automatically shrink persistent KV storage.

## State–cache crossover

Let a recurrent layer keep `H d_k d_v` scalars, and an attention layer append `2 Hkv D` scalars per token. Equal element precision gives the approximate single-layer crossover:

```text
T_cross = H d_k d_v / (2 Hkv D)
B_recurrent = B H d_k d_v s
B_attention = 2 B T Hkv D s
```

This comparison excludes projections, temporary activations, allocator overhead, and extra momentum/slot states. Latent attention changes the denominator; shared-layer caching changes the number of cache owners; hybrid models require summing every branch. A byte crossover predicts capacity, not latency. Memory bandwidth, indexer cost and kernel launch overhead can reverse the runtime ordering.

## Validation and scope

Use causal-prefix invariance, selected-set inspection, full-selection parity against dense attention, and exact cache-byte accounting. Test chunk boundaries and producer/consumer cache alignment. The FP32 parity target is `max_abs_diff < 1e-4` for mathematically equivalent paths, not for intentionally sparse approximations. T0 synthetic suites and analytical cache models do not establish production serving throughput or paper benchmark reproduction.
