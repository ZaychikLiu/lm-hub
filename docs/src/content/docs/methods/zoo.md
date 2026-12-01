---
title: Model Zoo (258 Presets)
description: Complete catalog of 258 five-axis architecture presets across 10 families.
---

Auto-generated from `website/src/data/research_atlas.json`, covering all **10 architecture families and 258 canonical presets**. Inspect diagrams, cost audits, and side-by-side curves in the [Interactive Atlas](https://zaychikliu.github.io/lm-hub/#atlas).

## Baseline (`baseline`, 4)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`dense_full`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_full) (Dense Full) | `reference` | `mha` / `rope` / `prenorm` / `swiglu` / `none` | Full causal multi-head attention with value embeddings. | — |
| [`dense_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_gqa) (Dense GQA) | `flagship` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | A compact grouped-query baseline. | [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) |
| [`dense_mha`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_mha) (Dense MHA) | `flagship` | `mha` / `rope` / `prenorm` / `swiglu` / `none` | A full multi-head attention baseline. | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| [`mha_no_ve`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mha_no_ve) (MHA No Ve) | `archive` | `mha` / `rope` / `prenorm` / `swiglu` / `none` | Full multi-head attention without value embeddings. | — |

## Linear / SSM (`linear`, 52)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`abc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=abc) (ABC) | `reference` | `abc` / `nope` / `prenorm` / `swiglu` / `none` | Attention with bounded-memory control slots. | — |
| [`based`](https://zaychikliu.github.io/lm-hub/#atlas?preset=based) (Based) | `reference` | `based` / `nope` / `prenorm` / `swiglu` / `none` | Second-order Taylor polynomial linear attention. | — |
| [`comba`](https://zaychikliu.github.io/lm-hub/#atlas?preset=comba) (Comba) | `reference` | `comba` / `nope` / `prenorm` / `swiglu` / `none` | comba causal recurrent token mixing. | — |
| [`cyfa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cyfa) (CyFA) | `reference` | `cyfa` / `nope` / `prenorm` / `swiglu` / `none` | CYFA causal recurrent token mixing reference. | [arXiv:2609.36259](https://arxiv.org/abs/2609.36259) |
| [`deltaformer`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deltaformer) (Deltaformer) | `reference` | `deltaformer` / `nope` / `prenorm` / `swiglu` / `none` | DELTAFORMER causal recurrent token mixing reference. | — |
| [`deltanet`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deltanet) (DeltaNet) | `reference` | `deltanet` / `nope` / `prenorm` / `swiglu` / `none` | Associative memory with delta updates. | [arXiv:2406.06484](https://arxiv.org/abs/2406.06484) |
| [`deltaproduct`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deltaproduct) (Deltaproduct) | `reference` | `deltaproduct` / `nope` / `prenorm` / `swiglu` / `none` | deltaproduct causal recurrent token mixing. | — |
| [`eda`](https://zaychikliu.github.io/lm-hub/#atlas?preset=eda) (EDA) | `reference` | `eda` / `nope` / `prenorm` / `swiglu` / `none` | EDA causal recurrent token mixing reference. | — |
| [`elu_linear`](https://zaychikliu.github.io/lm-hub/#atlas?preset=elu_linear) (Elu Linear) | `archive` | `elu_linear` / `nope` / `prenorm` / `swiglu` / `none` | elu_linear causal recurrent token mixing. | — |
| [`elu_norm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=elu_norm) (Elu Norm) | `archive` | `elu_norm` / `nope` / `prenorm` / `swiglu` / `none` | elu_norm causal recurrent token mixing. | — |
| [`elu_qknorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=elu_qknorm) (Elu QK Norm) | `archive` | `elu_qknorm` / `nope` / `prenorm` / `swiglu` / `none` | elu_qknorm causal recurrent token mixing. | — |
| [`gated_oja`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gated_oja) (Gated Oja) | `study` | `gated_oja` / `nope` / `prenorm` / `swiglu` / `none` | Normalized gated Oja Hebbian linear recurrence. | — |
| [`gdn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn) (Gated DeltaNet) | `flagship` | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Gated delta-rule recurrent memory. | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) |
| [`gdn2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn2) (GDN-2) | `reference` | `gdn2` / `nope` / `prenorm` / `swiglu` / `none` | gdn2 causal recurrent token mixing. | — |
| [`gka`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gka) (GKA) | `flagship` | `gka` / `nope` / `prenorm` / `swiglu` / `none` | Gated KalmaNet with Chebyshev ridge solver. | — |
| [`gla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gla) (Gated Linear Attention) | `reference` | `gla` / `nope` / `prenorm` / `swiglu` / `none` | Data-dependent forgetting in linear attention. | [arXiv:2312.06635](https://arxiv.org/abs/2312.06635) |
| [`gsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gsa) (Gsa) | `reference` | `gsa` / `nope` / `prenorm` / `swiglu` / `none` | gsa causal recurrent token mixing. | — |
| [`gsa2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gsa2) (GSA-2) | `reference` | `gsa2` / `nope` / `prenorm` / `swiglu` / `none` | GSA2 causal recurrent token mixing reference. | — |
| [`gsa_qknorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gsa_qknorm) (Gsa QK Norm) | `study` | `gsa` / `nope` / `prenorm` / `swiglu` / `none` | Gated slot attention with QK normalization. | — |
| [`ham_lola`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ham_lola) (Ham Lola) | `reference` | `ham` / `nope` / `prenorm` / `swiglu` / `none` | ham_lola causal recurrent token mixing. | — |
| [`hgrn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hgrn) (HGRN) | `reference` | `hgrn` / `nope` / `prenorm` / `swiglu` / `none` | Hierarchical gated vector recurrent network. | — |
| [`hgrn2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hgrn2) (Hgrn2) | `reference` | `hgrn2` / `nope` / `prenorm` / `swiglu` / `none` | hgrn2 causal recurrent token mixing. | — |
| [`kda`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kda) (Kimi Delta Attention) | `flagship` | `kda` / `nope` / `prenorm` / `swiglu` / `none` | Channel-dependent recurrent decay. | — |
| [`kda_no_ve`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kda_no_ve) (KDA No Ve) | `study` | `kda` / `nope` / `prenorm` / `swiglu` / `none` | KDA without token-indexed value embeddings. | — |
| [`kla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kla) (KLA) | `reference` | `kla` / `nope` / `prenorm` / `swiglu` / `none` | KLA causal recurrent token mixing reference. | — |
| [`lact`](https://zaychikliu.github.io/lm-hub/#atlas?preset=lact) (Lact) | `reference` | `lact` / `nope` / `prenorm` / `swiglu` / `none` | lact causal recurrent token mixing. | — |
| [`lightnet`](https://zaychikliu.github.io/lm-hub/#atlas?preset=lightnet) (LightNet) | `reference` | `lightnet` / `nope` / `prenorm` / `swiglu` / `none` | Multiplicative log-cumsum-exp gated linear recurrence. | — |
| [`lightning`](https://zaychikliu.github.io/lm-hub/#atlas?preset=lightning) (Lightning) | `reference` | `lightning` / `nope` / `prenorm` / `swiglu` / `none` | LIGHTNING causal recurrent token mixing reference. | — |
| [`log_linear`](https://zaychikliu.github.io/lm-hub/#atlas?preset=log_linear) (Log Linear) | `reference` | `log_linear` / `nope` / `prenorm` / `swiglu` / `none` | log_linear causal recurrent token mixing. | — |
| [`mamba1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mamba1) (Mamba-1) | `reference` | `mamba1` / `nope` / `prenorm` / `swiglu` / `none` | Selective diagonal state-space recurrence. | — |
| [`mamba2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mamba2) (Mamba-2) | `flagship` | `mamba2` / `nope` / `prenorm` / `swiglu` / `none` | State-space token mixing. | [arXiv:2405.21060](https://arxiv.org/abs/2405.21060) |
| [`mamba3`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mamba3) (Mamba3) | `reference` | `mamba3` / `nope` / `prenorm` / `swiglu` / `none` | mamba3 causal recurrent token mixing. | [arXiv:2603.15569](https://arxiv.org/abs/2603.15569) |
| [`mesanet`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mesanet) (Mesanet) | `reference` | `mesanet` / `nope` / `prenorm` / `swiglu` / `none` | mesanet causal recurrent token mixing. | — |
| [`mlstm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mlstm) (mLSTM) | `reference` | `mlstm` / `nope` / `prenorm` / `swiglu` / `none` | MLSTM causal recurrent token mixing reference. | — |
| [`mom_sse`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mom_sse) (Mom Sse) | `reference` | `mom` / `nope` / `prenorm` / `swiglu` / `none` | mom_sse causal recurrent token mixing. | — |
| [`momentum_deltanet`](https://zaychikliu.github.io/lm-hub/#atlas?preset=momentum_deltanet) (Momentum DeltaNet) | `flagship` | `momentum_deltanet` / `nope` / `prenorm` / `swiglu` / `none` | Dual-state momentum delta-rule recurrence. | [arXiv:2605.05838](https://arxiv.org/abs/2605.05838) |
| [`path`](https://zaychikliu.github.io/lm-hub/#atlas?preset=path) (Path) | `reference` | `path` / `nope` / `prenorm` / `swiglu` / `none` | path causal recurrent token mixing. | [arXiv:2505.16381](https://arxiv.org/abs/2505.16381) |
| [`precond_gdn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=precond_gdn) (Precond-GDN) | `flagship` | `precond_gdn` / `nope` / `prenorm` / `swiglu` / `none` | Diagonal ATK-preconditioned gated delta recurrence. | — |
| [`precond_kda`](https://zaychikliu.github.io/lm-hub/#atlas?preset=precond_kda) (Precond-KDA) | `reference` | `precond_kda` / `nope` / `prenorm` / `swiglu` / `none` | ATK-preconditioned Kimi Delta Attention. | — |
| [`raven`](https://zaychikliu.github.io/lm-hub/#atlas?preset=raven) (Raven) | `reference` | `raven` / `nope` / `prenorm` / `swiglu` / `none` | Top-k slot-routed gated linear recurrence. | — |
| [`rebased`](https://zaychikliu.github.io/lm-hub/#atlas?preset=rebased) (ReBased) | `reference` | `rebased` / `nope` / `prenorm` / `swiglu` / `none` | Normalized squared polynomial linear attention. | — |
| [`retnet`](https://zaychikliu.github.io/lm-hub/#atlas?preset=retnet) (Retnet) | `reference` | `retnet` / `nope` / `prenorm` / `swiglu` / `none` | retnet causal recurrent token mixing. | [arXiv:2307.08621](https://arxiv.org/abs/2307.08621) |
| [`rodimus`](https://zaychikliu.github.io/lm-hub/#atlas?preset=rodimus) (Rodimus) | `reference` | `rodimus` / `nope` / `prenorm` / `swiglu` / `none` | rodimus causal recurrent token mixing. | — |
| [`rwkv6`](https://zaychikliu.github.io/lm-hub/#atlas?preset=rwkv6) (RWKV-6 Finch) | `reference` | `rwkv6` / `nope` / `prenorm` / `swiglu` / `none` | Token-shifted LoRA decay with bonus retention. | — |
| [`rwkv7`](https://zaychikliu.github.io/lm-hub/#atlas?preset=rwkv7) (RWKV-7) | `flagship` | `rwkv7` / `nope` / `prenorm` / `swiglu` / `none` | rwkv7 causal recurrent token mixing. | [arXiv:2503.14456](https://arxiv.org/abs/2503.14456) |
| [`simple_gla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=simple_gla) (Simple GLA) | `reference` | `simple_gla` / `nope` / `prenorm` / `swiglu` / `none` | Scalar-gate linear attention recurrence. | — |
| [`stable_gdn2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=stable_gdn2) (Stable Gated DeltaNet-2) | `flagship` | `stable_gdn2` / `nope` / `prenorm` / `swiglu` / `none` | Symmetric erase with decay-constrained recurrent writes. | [arXiv:2611.34051](https://arxiv.org/abs/2611.34051) |
| [`stable_gdn2_dclamp`](https://zaychikliu.github.io/lm-hub/#atlas?preset=stable_gdn2_dclamp) (Stable GDN-2 Dclamp) | `study` | `stable_gdn2` / `nope` / `prenorm` / `swiglu` / `none` | Asymmetric delta updates with a spectral decay clamp. | — |
| [`stable_gdn2_jproj`](https://zaychikliu.github.io/lm-hub/#atlas?preset=stable_gdn2_jproj) (Stable GDN-2 Jproj) | `study` | `stable_gdn2` / `nope` / `prenorm` / `swiglu` / `none` | Asymmetric delta updates with erasure-preserving j projection. | — |
| [`titans`](https://zaychikliu.github.io/lm-hub/#atlas?preset=titans) (Titans) | `reference` | `titans` / `nope` / `prenorm` / `swiglu` / `none` | titans causal recurrent token mixing. | [arXiv:2501.00663](https://arxiv.org/abs/2501.00663) |
| [`ttt_linear`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ttt_linear) (Ttt Linear) | `reference` | `ttt_linear` / `nope` / `prenorm` / `swiglu` / `none` | ttt_linear causal recurrent token mixing. | — |
| [`ttt_mlp`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ttt_mlp) (Ttt Mlp) | `reference` | `ttt_mlp` / `nope` / `prenorm` / `swiglu` / `none` | ttt_mlp causal recurrent token mixing. | — |

## Sparse (`sparse`, 17)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`cat_attn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cat_attn) (CAT Attention) | `flagship` | `cat_attn` / `rope` / `prenorm` / `swiglu` / `none` | Compressed past chunks concatenated with local attention. | [arXiv:2511.05313](https://arxiv.org/abs/2511.05313) |
| [`cobs_sparse`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cobs_sparse) (Cobs Sparse) | `reference` | `cobs` / `rope` / `prenorm` / `swiglu` / `none` | cobs_sparse causal context selection. | — |
| [`csa2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=csa2) (CSA-2) | `reference` | `csa2` / `rope` / `prenorm` / `swiglu` / `none` | CSA2 causal attention reference. | — |
| [`dosa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dosa) (DOSA) | `study` | `dosa` / `rope` / `prenorm` / `swiglu` / `none` | Dedicated low-dimensional block-selection indexer. | — |
| [`dsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dsa) (DeepSeek Sparse Attention) | `flagship` | `dsa` / `rope` / `prenorm` / `swiglu` / `none` | A lightweight indexer selects token context. | — |
| [`dsa_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dsa_moe) (DSA MoE) | `study` | `dsa` / `rope` / `prenorm` / `moe` / `none` | Sparse context selection with auxiliary-free expert routing. | — |
| [`infllm_v2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=infllm_v2) (InfLLM-v2) | `study` | `infllm_v2` / `rope` / `prenorm` / `swiglu` / `none` | Attention sinks, sliding window, and top-k blocks. | — |
| [`ksa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ksa) (KSA) | `reference` | `ksa` / `rope` / `prenorm` / `swiglu` / `none` | KSA causal attention reference. | — |
| [`maglev`](https://zaychikliu.github.io/lm-hub/#atlas?preset=maglev) (Maglev) | `reference` | `maglev` / `rope` / `prenorm` / `swiglu` / `none` | MAGLEV causal attention reference. | — |
| [`moba`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moba) (Mixture of Block Attention) | `flagship` | `moba` / `rope` / `prenorm` / `swiglu` / `none` | Content-based block routing. | [arXiv:2502.13189](https://arxiv.org/abs/2502.13189) |
| [`moba_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moba_moe) (Moba MoE) | `study` | `moba` / `rope` / `prenorm` / `moe` / `none` | Sparse context selection with auxiliary-free expert routing. | — |
| [`nha`](https://zaychikliu.github.io/lm-hub/#atlas?preset=nha) (NHA) | `reference` | `nha` / `rope` / `prenorm` / `swiglu` / `none` | NHA causal attention reference. | — |
| [`nsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=nsa) (Native Sparse Attention) | `flagship` | `nsa` / `rope` / `prenorm` / `swiglu` / `none` | Compression, selection, and local context. | [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) |
| [`nsa_mla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=nsa_mla) (NSA MLA) | `study` | `nsa` / `rope` / `prenorm` / `swiglu` / `none` | NSA context selection with QK normalization; latent KV compression is not implemented in this composition. | — |
| [`qsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=qsa) (Qsa) | `reference` | `qsa` / `rope` / `prenorm` / `swiglu` / `none` | qsa causal context selection. | — |
| [`seer`](https://zaychikliu.github.io/lm-hub/#atlas?preset=seer) (Seer) | `reference` | `seer` / `rope` / `prenorm` / `swiglu` / `none` | seer causal context selection. | — |
| [`twilight_sparse`](https://zaychikliu.github.io/lm-hub/#atlas?preset=twilight_sparse) (Twilight Sparse) | `study` | `twilight` / `rope` / `prenorm` / `swiglu` / `none` | Adaptive top-p nucleus pruning over attention. | — |

## Hybrid (`hybrid`, 25)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`deltanet_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deltanet_hybrid) (Deltanet Hybrid) | `study` | `deltanet` / `nope` / `prenorm` / `swiglu` / `none` | Delta recurrence interleaved with exact global attention. | — |
| [`gdn_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn_hybrid) (GDN Hybrid) | `study` | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Three delta layers followed by global attention. | — |
| [`gdn_hybrid_1_1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn_hybrid_1_1) (GDN + MHA (1:1)) | `study` | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Alternating GDN and full causal multi-head attention. | — |
| [`gdn_hybrid_swa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn_hybrid_swa) (GDN Hybrid SWA) | `study` | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Alternating gated delta recurrence and sliding-window attention. | — |
| [`gdn_hybrid_swa512`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn_hybrid_swa512) (GDN + SWA-512 (1:1)) | `flagship` | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Alternating GDN and finite sliding-window attention with sub-context window scaling. | — |
| [`gemma4_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gemma4_hybrid) (Gemma-4 Hybrid) | `flagship` | `swa` / `rope` / `prenorm` / `swiglu` / `none` | Sliding-window attention with global tied-KV RoPE and layer scalars. | — |
| [`gpt_oss_swa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gpt_oss_swa) (GPT-OSS SWA MoE) | `flagship` | `swa` / `rope` / `prenorm` / `moe` / `none` | Alternating SWA and GQA with learnable sinks and clamped MoE. | — |
| [`hybrid_gdn2_dsa_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_gdn2_dsa_moe) (Hybrid GDN-2 DSA MoE) | `study` | `gdn2` / `nope` / `prenorm` / `moe` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`hybrid_gdn_full_3_1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_gdn_full_3_1) (GDN + Full Attention (3:1)) | `flagship` | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Three delta layers followed by global attention. | — |
| [`hybrid_kda_mla_3_1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_kda_mla_3_1) (KDA + MLA (3:1)) | `flagship` | `kda` / `nope` / `prenorm` / `swiglu` / `none` | Three recurrent layers followed by latent attention. | — |
| [`hybrid_mamba3_mla_3_1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_mamba3_mla_3_1) (Hybrid Mamba3 MLA 3 1) | `study` | `mamba3` / `nope` / `prenorm` / `swiglu` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`hybrid_rwkv7_gqa_3_1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_rwkv7_gqa_3_1) (Hybrid RWKV-7 GQA 3 1) | `study` | `rwkv7` / `nope` / `prenorm` / `swiglu` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`hybrid_titans_swa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_titans_swa) (Hybrid Titans SWA) | `study` | `titans` / `nope` / `prenorm` / `swiglu` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`hymba`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hymba) (Hymba) | `reference` | `hymba` / `rope` / `prenorm` / `swiglu` / `none` | Parallel attention and state-space heads with causal prefix meta tokens. | [arXiv:2411.13676](https://arxiv.org/abs/2411.13676) |
| [`jamba_mamba2_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=jamba_mamba2_hybrid) (Jamba Mamba2 Hybrid) | `reference` | `mamba2` / `nope` / `prenorm` / `moe` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`k3`](https://zaychikliu.github.io/lm-hub/#atlas?preset=k3) (K3) | `flagship` | `kda` / `nope` / `block_attnres` / `latent_moe` / `none` | KDA and MLA with bounded latent experts. | — |
| [`kda_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kda_hybrid) (KDA Hybrid) | `study` | `kda` / `nope` / `prenorm` / `swiglu` / `none` | Three recurrent layers followed by latent attention. | — |
| [`llama4_irope`](https://zaychikliu.github.io/lm-hub/#atlas?preset=llama4_irope) (Llama-4 iRoPE) | `flagship` | `chunk_attn` / `rope` / `prenorm` / `swiglu` / `none` | Interleaved chunked RoPE attention and NoPE global temperature scaling. | — |
| [`minimax_lightning_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=minimax_lightning_hybrid) (Minimax Lightning Hybrid) | `reference` | `lightning` / `nope` / `prenorm` / `moe` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`moba_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moba_hybrid) (Moba Hybrid) | `study` | `moba` / `rope` / `prenorm` / `swiglu` / `none` | Block-routed attention followed by a full attention layer. | — |
| [`qsa_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=qsa_hybrid) (Qsa Hybrid) | `study` | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Three gated delta layers followed by pooled sparse retrieval. | — |
| [`qwen3_next_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=qwen3_next_hybrid) (Qwen3 Next Hybrid) | `flagship` | `gdn` / `nope` / `prenorm` / `moe` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`samba`](https://zaychikliu.github.io/lm-hub/#atlas?preset=samba) (Samba) | `reference` | `mamba2` / `nope` / `prenorm` / `swiglu` / `none` | Alternating Mamba-2 and sliding-window attention. | — |
| [`t3_hybrid_kda_dsa_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=t3_hybrid_kda_dsa_moe) (T3 Hybrid KDA DSA MoE) | `study` | `kda` / `nope` / `prenorm` / `moe` / `none` | Three KDA layers and one DSA layer over an expert FFN. | — |
| [`zamba_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=zamba_hybrid) (Zamba Hybrid) | `reference` | `mamba2` / `nope` / `prenorm` / `swiglu` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |

## KV-Friendly (`kv_friendly`, 19)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`ced_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ced_gqa) (CED + GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Cross-layer KV sharing across the upper decoder half. | — |
| [`cla_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cla_gqa) (CLA + GQA) | `flagship` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Cross-layer attention KV sharing across odd layers. | — |
| [`dense_mqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_mqa) (Dense MQA) | `archive` | `mqa` / `rope` / `prenorm` / `swiglu` / `none` | A single KV head shared by every query head. | — |
| [`gated_mla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gated_mla) (Gated MLA) | `flagship` | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Latent attention with elementwise output gating. | — |
| [`gva`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gva) (Gva) | `reference` | `gva` / `rope` / `prenorm` / `swiglu` / `none` | gva attention mechanism ablation. | — |
| [`kv_equal_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kv_equal_gqa) (Kv Equal GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with tied key/value projections. | — |
| [`kv_mirror`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kv_mirror) (Kv Mirror) | `reference` | `kv_mirror` / `rope` / `prenorm` / `swiglu` / `none` | kv_mirror attention mechanism ablation. | — |
| [`mla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla) (Multi-head Latent Attention) | `flagship` | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Compress the persistent KV representation. | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) |
| [`mla_absorb`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla_absorb) (MLA Absorb) | `study` | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Latent attention with absorbed content keys for single-token decode. | — |
| [`mla_nope`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla_nope) (MLA NoPE) | `study` | `mla` / `nope` / `prenorm` / `swiglu` / `none` | Latent KV attention with an explicit positional/QK-norm ablation. | — |
| [`mla_nope_qknorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla_nope_qknorm) (MLA NoPE QK Norm) | `study` | `mla` / `nope` / `prenorm` / `swiglu` / `none` | Latent KV attention with an explicit positional/QK-norm ablation. | — |
| [`mla_qknorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla_qknorm) (MLA QK Norm) | `study` | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Latent KV attention with an explicit positional/QK-norm ablation. | — |
| [`mova`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mova) (Mova) | `reference` | `mova` / `rope` / `prenorm` / `swiglu` / `none` | mova attention mechanism ablation. | — |
| [`orthros`](https://zaychikliu.github.io/lm-hub/#atlas?preset=orthros) (Orthros) | `reference` | `orthros` / `rope` / `prenorm` / `swiglu` / `none` | Orthros attention reference. | — |
| [`tpa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=tpa) (TPA) | `flagship` | `tpa` / `rope` / `prenorm` / `swiglu` / `none` | Contextual low-rank head and feature factors reconstruct attention keys and values. | [arXiv:2501.06425](https://arxiv.org/abs/2501.06425) |
| [`tpa_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=tpa_moe) (TPA MoE) | `study` | `tpa` / `rope` / `prenorm` / `moe` / `none` | Tensor-product attention with auxiliary-free expert routing. | — |
| [`yoco`](https://zaychikliu.github.io/lm-hub/#atlas?preset=yoco) (YOCO) | `flagship` | `yoco` / `rope` / `prenorm` / `swiglu` / `none` | Cache once across the decoder midpoint. | [arXiv:2405.05254](https://arxiv.org/abs/2405.05254) |
| [`yoco_pp`](https://zaychikliu.github.io/lm-hub/#atlas?preset=yoco_pp) (YOCO++) | `reference` | `yoco_pp` / `rope` / `prenorm` / `swiglu` / `none` | Shared cross-layer decoder context. | — |
| [`yoco_swa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=yoco_swa) (Yoco SWA) | `study` | `yoco` / `rope` / `prenorm` / `swiglu` / `none` | One sliding-window layer precedes the YOCO self-decoder cache boundary and shared cross-decoder. | — |

## Looped (`looped`, 28)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`loop_attnres_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_attnres_moe) (Loop AttnRes MoE) | `study` | `gqa` / `rope` / `block_attnres` / `moe` / `prc` | Iteration-specific depth attention with sparse experts. | — |
| [`loop_circle`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_circle) (Loop Circle) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `circle` | Tied depth with circle recurrence. | — |
| [`loop_deeploop`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_deeploop) (DeepLoop) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `deeploop` | Scaled residuals stabilize a tied repeated stack. | — |
| [`loop_discoloop`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_discoloop) (Loop Discoloop) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `discoloop` | Tied depth with discoloop recurrence. | — |
| [`loop_engram_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_engram_moe) (Loop Engram MoE) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Recurrent sparse experts with hashed n-gram memory. | — |
| [`loop_fixed_recursive`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_fixed_recursive) (Loop Fixed Recursive) | `archive` | `gqa` / `rope` / `prenorm` / `swiglu` / `fixed_recursive` | Tied depth with fixed_recursive recurrence. | — |
| [`loop_foil`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_foil) (Loop Foil) | `reference` | `gqa` / `rope` / `prenorm` / `moe` / `foil` | Tied depth with foil recurrence. | [arXiv:2609.35751](https://arxiv.org/abs/2609.35751) |
| [`loop_huginn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_huginn) (Loop Huginn) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `huginn` | Tied depth with huginn recurrence. | [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) |
| [`loop_hybrid_kda_mla_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_hybrid_kda_mla_moe) (Loop Hybrid KDA MLA MoE) | `study` | `gqa` / `nope` / `prenorm` / `moe` / `prc` | Recurrent and latent attention with a shared global cache. | — |
| [`loop_iter_adaln_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_iter_adaln_moe) (Loop Iter Adaln MoE) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Iteration-conditioned normalization with sparse experts. | — |
| [`loop_latent_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_latent_moe) (Loop Latent MoE) | `study` | `gqa` / `rope` / `prenorm` / `latent_moe` / `prc` | Recurrent expert dispatch in a compressed latent space. | — |
| [`loop_loom_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_loom_moe) (Loop Loom MoE) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Iteration-specific routers with normalized expert outputs. | [arXiv:2610.01153](https://arxiv.org/abs/2610.01153) |
| [`loop_loopformer`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_loopformer) (Loop Loopformer) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `loopformer` | Tied depth with loopformer recurrence. | — |
| [`loop_mhc_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_mhc_moe) (Loop mHC MoE) | `study` | `gqa` / `rope` / `mhc` / `moe` / `prc` | Recurrent sparse experts with manifold residual routing. | — |
| [`loop_mor`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_mor) (Mixture of Recursions) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `mor` | Route individual tokens through repeated depth. | — |
| [`loop_mor_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_mor_moe) (Loop Mor MoE) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `mor` | Token-wise adaptive recursion through sparse experts. | — |
| [`loop_ouro`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_ouro) (Ouro Multi-exit) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `ouro` | Learn a distribution over recurrent exits. | [arXiv:2510.25741](https://arxiv.org/abs/2510.25741) |
| [`loop_ouro_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_ouro_moe) (Loop Ouro MoE) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `ouro` | Multi-exit supervision of recurrent sparse experts. | — |
| [`loop_plt`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_plt) (Loop Plt) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `plt` | Tied depth with plt recurrence. | — |
| [`loop_prc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_prc) (Prelude–Recurrent–Coda) | `flagship` | `gqa` / `rope` / `prenorm` / `swiglu` / `prc` | Repeat a tied core between untied endpoints. | — |
| [`loop_prc_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_prc_moe) (Loop Prc MoE) | `flagship` | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Sparse experts in a tied recurrent core. | — |
| [`loop_shared_pool_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_shared_pool_moe) (Loop Shared Pool MoE) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `prc` | A shared expert pool across recurrent layers. | — |
| [`loop_shift1_fbt`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_shift1_fbt) (Loop Shift1 Fbt) | `archive` | `gqa` / `rope` / `prenorm` / `swiglu` / `shift1_fbt` | Tied depth with shift1_fbt recurrence. | — |
| [`loop_urm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_urm) (Universal Reasoning Model) | `flagship` | `gqa` / `rope` / `prenorm` / `conv_swiglu` / `fixed_recursive` | Causal ConvSwiGLU with truncated loop backpropagation. | [arXiv:2512.14693](https://arxiv.org/abs/2512.14693) |
| [`loop_urm_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_urm_moe) (Loop Urm MoE) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `fixed_recursive` | Convolutional experts with truncated recurrent backpropagation. | — |
| [`loop_ut_act`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_ut_act) (Loop Ut Act) | `archive` | `gqa` / `rope` / `prenorm` / `swiglu` / `ut_act` | Tied depth with ut_act recurrence. | — |
| [`loop_yoco_u_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_yoco_u_moe) (Loop Yoco U MoE) | `study` | `yoco` / `rope` / `prenorm` / `moe` / `yoco_u` | Repeated self decoding with one shared cross-decoder cache. | [arXiv:2604.01220](https://arxiv.org/abs/2604.01220) |
| [`t3_looped_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=t3_looped_moe) (T3 Looped MoE) | `study` | `mha` / `rope` / `prenorm` / `moe` / `prc` | Shared expert core repeated between independent endpoints. | — |

## Residual (`residual`, 33)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=attnres) (Attention Residuals) | `reference` | `gqa` / `rope` / `attnres` / `swiglu` / `none` | Learned attention over depth. | — |
| [`attnres_canon_abcd`](https://zaychikliu.github.io/lm-hub/#atlas?preset=attnres_canon_abcd) (AttnRes Canon Abcd) | `study` | `gqa` / `rope` / `block_attnres` / `relu2` / `none` | Grouped block attention over depth with causal Canon A/B/C/D filters. | — |
| [`attnres_full_canon_abcd`](https://zaychikliu.github.io/lm-hub/#atlas?preset=attnres_full_canon_abcd) (AttnRes Full Canon Abcd) | `study` | `gqa` / `rope` / `attnres` / `relu2` / `none` | Full attention over depth with causal Canon A/B/C/D filters. | — |
| [`block_attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=block_attnres) (Block Attention Residuals) | `flagship` | `gqa` / `rope` / `block_attnres` / `swiglu` / `none` | Attend over grouped depth sources. | — |
| [`canon_depth_lab`](https://zaychikliu.github.io/lm-hub/#atlas?preset=canon_depth_lab) (Gated AttnRes-Canon) | `study` | `gqa` / `rope` / `attnres` / `relu2` / `none` | Full AttnRes with Canon A-D, zero-init headwise attention gates, and multi-head depth reads. | — |
| [`ddl_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ddl_gqa) (DDL GQA) | `study` | `gqa` / `rope` / `ddl` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`deepnorm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deepnorm_gqa) (Deepnorm GQA) | `archive` | `gqa` / `rope` / `deepnorm` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`denseformer_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=denseformer_gqa) (DenseFormer GQA) | `reference` | `gqa` / `rope` / `denseformer` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | [arXiv:2402.02622](https://arxiv.org/abs/2402.02622) |
| [`go_mhc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=go_mhc) (Go mHC) | `study` | `gqa` / `rope` / `go_mhc` / `swiglu` / `none` | go_mhc depth information routing. | — |
| [`hc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hc) (Hyper-Connections) | `reference` | `gqa` / `rope` / `hc` / `swiglu` / `none` | Learned interactions between parallel residual streams. | [arXiv:2409.19606](https://arxiv.org/abs/2409.19606) |
| [`hydra`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hydra) (Hydra) | `flagship` | `gqa` / `rope` / `attnres` / `relu2` / `none` | Full AttnRes with Canon A-D, depth N-gram hash memory, and Canon-D/MoE FFN. | — |
| [`ihc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ihc) (Identity Hyper-Connections) | `flagship` | `gqa` / `rope` / `ihc` / `swiglu` / `none` | Hy4 identity hyper-connections over four parallel residual streams. | — |
| [`laurel_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=laurel_gqa) (LAuReL GQA) | `reference` | `gqa` / `rope` / `laurel` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | [arXiv:2411.07501](https://arxiv.org/abs/2411.07501) |
| [`lr_attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=lr_attnres) (Lr AttnRes) | `study` | `gqa` / `rope` / `lr_attnres` / `swiglu` / `none` | lr_attnres depth information routing. | — |
| [`mhar`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mhar) (Mhar) | `study` | `gqa` / `rope` / `mhar` / `swiglu` / `none` | mhar depth information routing. | — |
| [`mhc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mhc) (Manifold Hyper-Connections) | `flagship` | `gqa` / `rope` / `mhc` / `swiglu` / `none` | Doubly stochastic residual stream mixing. | — |
| [`mhc_lite`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mhc_lite) (mHC Lite) | `study` | `gqa` / `rope` / `mhc_lite` / `swiglu` / `none` | mhc_lite depth information routing. | — |
| [`moda`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moda) (Moda) | `study` | `gqa` / `rope` / `moda` / `swiglu` / `none` | moda depth information routing. | — |
| [`model_carving`](https://zaychikliu.github.io/lm-hub/#atlas?preset=model_carving) (Model Carving) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Learn static sublayer gates with a sparsity penalty. | [arXiv:2611.27962](https://arxiv.org/abs/2611.27962) |
| [`model_carving_attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=model_carving_attnres) (Model Carving + Block AttnRes) | `study` | `gqa` / `rope` / `block_attnres` / `swiglu` / `none` | Static sublayer gates with grouped depth attention. | [arXiv:2611.27962](https://arxiv.org/abs/2611.27962) |
| [`msar`](https://zaychikliu.github.io/lm-hub/#atlas?preset=msar) (Msar) | `study` | `gqa` / `rope` / `msar` / `swiglu` / `none` | msar depth information routing. | — |
| [`mudd_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mudd_gqa) (Mudd GQA) | `flagship` | `gqa` / `rope` / `mudd` / `swiglu` / `none` | Multiway dynamic dense skip connections with grouped-query attention. | [arXiv:2502.12170](https://arxiv.org/abs/2502.12170) |
| [`nanogpt_speedrun`](https://zaychikliu.github.io/lm-hub/#atlas?preset=nanogpt_speedrun) (NanoGPT Speedrun Synthesis) | `flagship` | `gqa` / `half_truncated_rope` / `mudd` / `relu2` / `none` | A compact synthesis of public speedrun mechanisms. | — |
| [`ngpt`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ngpt) (Ngpt) | `reference` | `gqa` / `rope` / `ngpt` / `swiglu` / `none` | ngpt depth information routing. | — |
| [`ngram_canon_attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ngram_canon_attnres) (N-gram Canon AttnRes) | `study` | `gqa` / `rope` / `attnres` / `relu2` / `none` | Signed bigram hash memory into embedding with Full AttnRes and full Canon sites. | — |
| [`perinorm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=perinorm_gqa) (Perinorm GQA) | `study` | `gqa` / `rope` / `perinorm` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`residual_standard`](https://zaychikliu.github.io/lm-hub/#atlas?preset=residual_standard) (Residual Standard) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Standard pre-normalized residual addition. | — |
| [`sandwich_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=sandwich_gqa) (Sandwich GQA) | `archive` | `gqa` / `rope` / `sandwich` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`simplehc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=simplehc) (Simplehc) | `study` | `gqa` / `rope` / `simple_hc` / `swiglu` / `none` | simplehc depth information routing. | — |
| [`unet_skip`](https://zaychikliu.github.io/lm-hub/#atlas?preset=unet_skip) (Unet Skip) | `archive` | `gqa` / `rope` / `unet_skip` / `swiglu` / `none` | unet_skip depth information routing. | — |
| [`value_residual_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=value_residual_gqa) (Value Residual GQA) | `archive` | `gqa` / `rope` / `value_residual` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`whitematter`](https://zaychikliu.github.io/lm-hub/#atlas?preset=whitematter) (Whitematter) | `study` | `gqa` / `rope` / `whitematter` / `swiglu` / `none` | whitematter depth information routing. | — |
| [`xhc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=xhc) (Xhc) | `study` | `gqa` / `rope` / `xhc` / `swiglu` / `none` | xhc depth information routing. | — |

## MoE (`moe`, 24)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`deepseek_v3_group_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deepseek_v3_group_moe) (Deepseek V3 Group MoE) | `reference` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`engram_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=engram_moe) (Engram MoE) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse experts augmented with hashed n-gram memory. | — |
| [`grug_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=grug_moe) (Grug MoE) | `flagship` | `gqa` / `partial_rope` / `prenorm` / `moe` / `none` | GatedNorm, PKO, Half-RoPE, QK RMSNorm (q_scale=1.3), XSA, headwise gate, and quantile SwiGLU MoE. | — |
| [`grug_moe_hc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=grug_moe_hc) (Grug MoE + HC) | `study` | `gqa` / `partial_rope` / `hc` / `moe` / `none` | Grug MoE recipe paired with unconstrained Hyper-Connections. | — |
| [`grug_moe_ihc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=grug_moe_ihc) (Grug MoE + iHC) | `flagship` | `gqa` / `partial_rope` / `ihc` / `moe` / `none` | Grug MoE recipe paired with Hy4 Identity Hyper-Connections. | — |
| [`grug_moe_mhc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=grug_moe_mhc) (Grug MoE + mHC) | `flagship` | `gqa` / `partial_rope` / `mhc` / `moe` / `none` | Grug MoE recipe paired with 20-step Sinkhorn Manifold Hyper-Connections. | — |
| [`grug_moe_simplehc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=grug_moe_simplehc) (Grug MoE + SimpleHC) | `study` | `gqa` / `partial_rope` / `simple_hc` / `moe` / `none` | Grug MoE recipe paired with SimpleHC shared stream gates. | — |
| [`latent_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=latent_moe) (Latent MoE) | `flagship` | `gqa` / `rope` / `prenorm` / `latent_moe` / `none` | Dispatch experts in a narrower latent space. | — |
| [`moe_attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_attnres) (MoE AttnRes) | `study` | `gqa` / `rope` / `block_attnres` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_aux_free`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_aux_free) (Auxiliary-free MoE) | `flagship` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Fine-grained experts with unbiased output weights. | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) |
| [`moe_conv_swiglu`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_conv_swiglu) (MoE Conv Swiglu) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_expert_choice`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_expert_choice) (MoE Expert Choice) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_fine_grained`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_fine_grained) (MoE Fine Grained) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_hash`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_hash) (Hash-routed MoE) | `reference` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Deterministic token-ID expert selection. | — |
| [`moe_mhc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_mhc) (MoE mHC) | `study` | `gqa` / `rope` / `mhc` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_mqb`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_mqb) (MoE Mqb) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse expert dispatch with mqb balancing. | — |
| [`moe_mtp`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_mtp) (MoE MTP) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_no_renorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_no_renorm) (MoE No Renorm) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Top-k softmax gates retain their selected probability mass. | — |
| [`moe_quantile`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_quantile) (MoE Quantile) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse expert dispatch with quantile balancing. | — |
| [`moe_shared_pool`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_shared_pool) (MoE Shared Pool) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Experts shared between transformer layers. | — |
| [`moe_zero_top_p`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_zero_top_p) (MoE Zero Top P) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse expert dispatch with zero_expert_top_p balancing. | — |
| [`qwen3_moe_gated_shared`](https://zaychikliu.github.io/lm-hub/#atlas?preset=qwen3_moe_gated_shared) (Qwen3 MoE Gated Shared) | `reference` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`remoe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=remoe) (ReMoE) | `flagship` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | [arXiv:2412.14711](https://arxiv.org/abs/2412.14711) |
| [`t3_moe_relu2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=t3_moe_relu2) (T3 MoE Relu2) | `study` | `mha` / `rope` / `prenorm` / `moe` / `none` | Compact T3-style MoE shell with a dense first layer. | — |

## Memory (`memory`, 13)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`cartridge_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cartridge_gqa) (Cartridge GQA) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with cartridge external memory. | — |
| [`cplm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cplm_gqa) (Cplm GQA) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Copy-paste language model output head. | — |
| [`engram_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=engram_gqa) (Engram + GQA) | `flagship` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Hashed local language memory beside attention. | — |
| [`engram_mla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=engram_mla) (Engram MLA) | `study` | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Hashed n-gram memory with latent attention. | — |
| [`hnet_chunk_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hnet_chunk_gqa) (H-Net Chunk GQA) | `flagship` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Causal chunked processing around grouped-query attention. | [arXiv:2507.07955](https://arxiv.org/abs/2507.07955) |
| [`memory_attn_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=memory_attn_gqa) (Memory Attention + GQA) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Augment values with token-indexed memory. | — |
| [`oe_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=oe_gqa) (OE GQA) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Over-encoding memory with grouped-query attention. | — |
| [`pkm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=pkm_gqa) (PKM GQA) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with pkm external memory. | — |
| [`pkm_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=pkm_moe) (PKM MoE) | `study` | `gqa` / `rope` / `prenorm` / `moe` / `none` | Product-key memory with auxiliary-free expert routing. | — |
| [`ple_stem_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ple_stem_gqa) (Ple Stem GQA) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with ple_stem external memory. | — |
| [`smear_backout_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=smear_backout_gqa) (Smear Backout GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Causal input smear and learned output backout. | — |
| [`sps_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=sps_gqa) (Sps GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Separate prediction stream with grouped-query attention. | — |
| [`xgram_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=xgram_gqa) (Xgram GQA) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with xgram external memory. | — |

## Modifiers & PE (`others`, 43)

| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|---|
| [`alibi_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=alibi_gqa) (ALiBi GQA) | `archive` | `gqa` / `alibi` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit positional encoding study. | [arXiv:2108.12409](https://arxiv.org/abs/2108.12409) |
| [`avnorm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=avnorm_gqa) (Avnorm GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | — |
| [`bitnet_158`](https://zaychikliu.github.io/lm-hub/#atlas?preset=bitnet_158) (BitNet b1.58) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Ternary straight-through linear weights with GQA. | — |
| [`dense_sssl`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_sssl) (Dense Sssl) | `study` | `swa` / `rope` / `prenorm` / `swiglu` / `none` | Three sliding-window layers followed by full attention. | — |
| [`derf_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=derf_gqa) (Derf GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | [arXiv:2512.10938](https://arxiv.org/abs/2512.10938) |
| [`diff_attn_v2_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=diff_attn_v2_gqa) (Diff Attn V2 GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Differential attention V2 with grouped KV heads. | — |
| [`drope_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=drope_gqa) (Drope GQA) | `study` | `gqa` / `drope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with drope positions. | — |
| [`dyt_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dyt_gqa) (DyT GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | [arXiv:2503.10622](https://arxiv.org/abs/2503.10622) |
| [`entmax_attn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=entmax_attn) (Entmax Attn) | `archive` | `entmax_attn` / `rope` / `prenorm` / `swiglu` / `none` | entmax_attn attention mechanism ablation. | — |
| [`fix`](https://zaychikliu.github.io/lm-hub/#atlas?preset=fix) (Fix) | `reference` | `fix` / `rope` / `prenorm` / `swiglu` / `none` | fix attention mechanism ablation. | — |
| [`fope_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=fope_gqa) (FoPE GQA) | `study` | `gqa` / `fope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit positional encoding study. | — |
| [`fox`](https://zaychikliu.github.io/lm-hub/#atlas?preset=fox) (Fox) | `reference` | `fox` / `rope` / `prenorm` / `swiglu` / `none` | fox attention mechanism ablation. | — |
| [`gated_attention`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gated_attention) (Gated Attention) | `flagship` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Elementwise gating of attention output. | — |
| [`gated_attention_headwise`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gated_attention_headwise) (Gated Attention Headwise) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | One attention output gate per head. | — |
| [`gatednorm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gatednorm_gqa) (GatedNorm + GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Sigmoid-gated RMS normalization with GQA. | — |
| [`gau_relu2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gau_relu2) (Gau Relu2) | `archive` | `gau_relu2` / `rope` / `prenorm` / `swiglu` / `none` | gau_relu2 attention mechanism ablation. | — |
| [`grape_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=grape_gqa) (Grape GQA) | `study` | `gqa` / `grape` / `prenorm` / `swiglu` / `none` | Grouped-query attention with grape positions. | — |
| [`half_trunc_rope_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=half_trunc_rope_gqa) (Half Trunc RoPE GQA) | `study` | `gqa` / `half_truncated_rope` / `prenorm` / `swiglu` / `none` | Half-truncated rotary positions with grouped-query attention. | — |
| [`hysparse2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hysparse2) (Hysparse2) | `reference` | `hysparse2` / `rope` / `prenorm` / `swiglu` / `none` | hysparse2 attention mechanism ablation. | — |
| [`inkling_rel`](https://zaychikliu.github.io/lm-hub/#atlas?preset=inkling_rel) (Inkling Rel) | `reference` | `inkling_rel` / `nope` / `prenorm` / `swiglu` / `none` | Query-dependent learned relative positional attention. | — |
| [`isru_softcap_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=isru_softcap_gqa) (Isru Softcap GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Inverse-square-root softcapping of language-model logits. | — |
| [`lfm2_conv`](https://zaychikliu.github.io/lm-hub/#atlas?preset=lfm2_conv) (Lfm2 Conv) | `reference` | `lfm2_conv` / `rope` / `prenorm` / `swiglu` / `none` | lfm2_conv attention mechanism ablation. | — |
| [`multimax`](https://zaychikliu.github.io/lm-hub/#atlas?preset=multimax) (Multimax) | `reference` | `multimax` / `rope` / `prenorm` / `swiglu` / `none` | multimax attention mechanism ablation. | — |
| [`paired_head_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=paired_head_gqa) (Paired Head GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Paired query heads and key offsets with grouped-query attention. | — |
| [`parallax`](https://zaychikliu.github.io/lm-hub/#atlas?preset=parallax) (Parallax) | `flagship` | `parallax` / `rope` / `prenorm` / `swiglu` / `none` | Residual-query second-order softmax correction. | [arXiv:2605.29157](https://arxiv.org/abs/2605.29157) |
| [`param_free_rms_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=param_free_rms_gqa) (Param Free Rms GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | — |
| [`partial_rope_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=partial_rope_gqa) (Partial RoPE GQA) | `archive` | `gqa` / `partial_rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit positional encoding study. | [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) |
| [`pko_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=pko_gqa) (PKO + Half-RoPE GQA) | `study` | `gqa` / `partial_rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with Previous-Key Offset on long layers, Half-RoPE, and QK RMSNorm. | — |
| [`pope_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=pope_gqa) (PoPE + GQA) | `study` | `gqa` / `pope` / `prenorm` / `swiglu` / `none` | Polar coordinate positional attention with GQA. | [arXiv:2509.10534](https://arxiv.org/abs/2509.10534) |
| [`powlu_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=powlu_gqa) (PowLU + GQA) | `flagship` | `gqa` / `rope` / `prenorm` / `powlu` / `none` | Polynomial ReLU-gated feed-forward network with GQA. | — |
| [`rope2d_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=rope2d_gqa) (Rope2d GQA) | `study` | `gqa` / `rope_2d` / `prenorm` / `swiglu` / `none` | Grouped-query attention with rope_2d positions. | — |
| [`row_l2_attn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=row_l2_attn) (Row L2 Attn) | `archive` | `row_l2_attn` / `rope` / `prenorm` / `swiglu` / `none` | row_l2_attn attention mechanism ablation. | — |
| [`sconv_dynamic_out`](https://zaychikliu.github.io/lm-hub/#atlas?preset=sconv_dynamic_out) (Dynamic-KV ShortConv Out) | `flagship` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Head-shared dynamic lag taps on K/V plus static ShortConv on attention and MLP outputs. | — |
| [`sconv_out`](https://zaychikliu.github.io/lm-hub/#atlas?preset=sconv_out) (Static ShortConv Out) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Zero-initialized causal depthwise ShortConv on K, V, attention output, and MLP output. | — |
| [`seednorm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=seednorm_gqa) (Seednorm GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | — |
| [`situ_glu_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=situ_glu_gqa) (Situ Glu GQA) | `study` | `gqa` / `rope` / `prenorm` / `situ_glu` / `none` | Bounded SiTU-GLU feed-forward activations with grouped-query attention. | — |
| [`stickbreaking_attn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=stickbreaking_attn) (Stick-Breaking Attention) | `flagship` | `stickbreaking_attn` / `nope` / `prenorm` / `swiglu` / `none` | Cumulative stick-breaking causal weights without softmax. | — |
| [`swa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=swa) (SWA) | `reference` | `swa` / `rope` / `prenorm` / `swiglu` / `none` | swa attention mechanism ablation. | — |
| [`talking_heads_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=talking_heads_gqa) (Talking-Heads + GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Pre- and post-softmax linear head mixing. | — |
| [`tsallis_fy_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=tsallis_fy_gqa) (Tsallis Fy GQA) | `study` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Tsallis Fenchel-Young language loss with alpha 1.5. | — |
| [`wall_attn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=wall_attn) (Wall Attn) | `reference` | `wall_attn` / `rope` / `prenorm` / `swiglu` / `none` | wall_attn attention mechanism ablation. | — |
| [`xsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=xsa) (Xsa) | `reference` | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Remove the self-value projection in FP32. | — |
| [`yarn_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=yarn_gqa) (YaRN GQA) | `study` | `gqa` / `yarn` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit positional encoding study. | [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) |
