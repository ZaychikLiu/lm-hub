---
title: Model Zoo (212 Presets)
description: Complete catalog of 212 five-axis architecture presets across 10 families.
---

Auto-generated from `website/src/data/research_atlas.json`, covering all **10 architecture families and 212 canonical presets**. Inspect diagrams, cost audits, and side-by-side curves in the [Interactive Atlas](https://zaychikliu.github.io/lm-hub/#atlas).

## Baseline (`baseline`, 4)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`dense_full`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_full) (Dense Full) | `mha` / `rope` / `prenorm` / `swiglu` / `none` | Full causal multi-head attention with value embeddings. | — |
| [`dense_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_gqa) (Dense GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | A compact grouped-query baseline. | [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) |
| [`dense_mha`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_mha) (Dense MHA) | `mha` / `rope` / `prenorm` / `swiglu` / `none` | A full multi-head attention baseline. | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| [`mha_no_ve`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mha_no_ve) (MHA No Ve) | `mha` / `rope` / `prenorm` / `swiglu` / `none` | Full multi-head attention without value embeddings. | — |

## Linear / SSM (`linear`, 38)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`comba`](https://zaychikliu.github.io/lm-hub/#atlas?preset=comba) (Comba) | `comba` / `nope` / `prenorm` / `swiglu` / `none` | comba causal recurrent token mixing. | — |
| [`cyfa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cyfa) (CyFA) | `cyfa` / `nope` / `prenorm` / `swiglu` / `none` | CYFA causal recurrent token mixing reference. | [arXiv:2609.36259](https://arxiv.org/abs/2609.36259) |
| [`deltaformer`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deltaformer) (Deltaformer) | `deltaformer` / `nope` / `prenorm` / `swiglu` / `none` | DELTAFORMER causal recurrent token mixing reference. | — |
| [`deltanet`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deltanet) (DeltaNet) | `deltanet` / `nope` / `prenorm` / `swiglu` / `none` | Associative memory with delta updates. | [arXiv:2406.06484](https://arxiv.org/abs/2406.06484) |
| [`deltaproduct`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deltaproduct) (Deltaproduct) | `deltaproduct` / `nope` / `prenorm` / `swiglu` / `none` | deltaproduct causal recurrent token mixing. | — |
| [`eda`](https://zaychikliu.github.io/lm-hub/#atlas?preset=eda) (EDA) | `eda` / `nope` / `prenorm` / `swiglu` / `none` | EDA causal recurrent token mixing reference. | — |
| [`elu_linear`](https://zaychikliu.github.io/lm-hub/#atlas?preset=elu_linear) (Elu Linear) | `elu_linear` / `nope` / `prenorm` / `swiglu` / `none` | elu_linear causal recurrent token mixing. | — |
| [`elu_norm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=elu_norm) (Elu Norm) | `elu_norm` / `nope` / `prenorm` / `swiglu` / `none` | elu_norm causal recurrent token mixing. | — |
| [`elu_qknorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=elu_qknorm) (Elu QK Norm) | `elu_qknorm` / `nope` / `prenorm` / `swiglu` / `none` | elu_qknorm causal recurrent token mixing. | — |
| [`gdn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn) (Gated DeltaNet) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Gated delta-rule recurrent memory. | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) |
| [`gdn2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn2) (GDN-2) | `gdn2` / `nope` / `prenorm` / `swiglu` / `none` | gdn2 causal recurrent token mixing. | — |
| [`gla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gla) (Gated Linear Attention) | `gla` / `nope` / `prenorm` / `swiglu` / `none` | Data-dependent forgetting in linear attention. | [arXiv:2312.06635](https://arxiv.org/abs/2312.06635) |
| [`gsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gsa) (Gsa) | `gsa` / `nope` / `prenorm` / `swiglu` / `none` | gsa causal recurrent token mixing. | — |
| [`gsa2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gsa2) (GSA-2) | `gsa2` / `nope` / `prenorm` / `swiglu` / `none` | GSA2 causal recurrent token mixing reference. | — |
| [`gsa_qknorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gsa_qknorm) (Gsa QK Norm) | `gsa` / `nope` / `prenorm` / `swiglu` / `none` | Gated slot attention with QK normalization. | — |
| [`ham_lola`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ham_lola) (Ham Lola) | `ham` / `nope` / `prenorm` / `swiglu` / `none` | ham_lola causal recurrent token mixing. | — |
| [`hgrn2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hgrn2) (Hgrn2) | `hgrn2` / `nope` / `prenorm` / `swiglu` / `none` | hgrn2 causal recurrent token mixing. | — |
| [`kda`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kda) (Kimi Delta Attention) | `kda` / `nope` / `prenorm` / `swiglu` / `none` | Channel-dependent recurrent decay. | — |
| [`kda_no_ve`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kda_no_ve) (KDA No Ve) | `kda` / `nope` / `prenorm` / `swiglu` / `none` | KDA without token-indexed value embeddings. | — |
| [`kla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kla) (KLA) | `kla` / `nope` / `prenorm` / `swiglu` / `none` | KLA causal recurrent token mixing reference. | — |
| [`lact`](https://zaychikliu.github.io/lm-hub/#atlas?preset=lact) (Lact) | `lact` / `nope` / `prenorm` / `swiglu` / `none` | lact causal recurrent token mixing. | — |
| [`lightning`](https://zaychikliu.github.io/lm-hub/#atlas?preset=lightning) (Lightning) | `lightning` / `nope` / `prenorm` / `swiglu` / `none` | LIGHTNING causal recurrent token mixing reference. | — |
| [`log_linear`](https://zaychikliu.github.io/lm-hub/#atlas?preset=log_linear) (Log Linear) | `log_linear` / `nope` / `prenorm` / `swiglu` / `none` | log_linear causal recurrent token mixing. | — |
| [`mamba2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mamba2) (Mamba-2) | `mamba2` / `nope` / `prenorm` / `swiglu` / `none` | State-space token mixing. | [arXiv:2405.21060](https://arxiv.org/abs/2405.21060) |
| [`mamba3`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mamba3) (Mamba3) | `mamba3` / `nope` / `prenorm` / `swiglu` / `none` | mamba3 causal recurrent token mixing. | [arXiv:2603.15569](https://arxiv.org/abs/2603.15569) |
| [`mesanet`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mesanet) (Mesanet) | `mesanet` / `nope` / `prenorm` / `swiglu` / `none` | mesanet causal recurrent token mixing. | — |
| [`mlstm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mlstm) (mLSTM) | `mlstm` / `nope` / `prenorm` / `swiglu` / `none` | MLSTM causal recurrent token mixing reference. | — |
| [`mom_sse`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mom_sse) (Mom Sse) | `mom` / `nope` / `prenorm` / `swiglu` / `none` | mom_sse causal recurrent token mixing. | — |
| [`path`](https://zaychikliu.github.io/lm-hub/#atlas?preset=path) (Path) | `path` / `nope` / `prenorm` / `swiglu` / `none` | path causal recurrent token mixing. | [arXiv:2505.16381](https://arxiv.org/abs/2505.16381) |
| [`retnet`](https://zaychikliu.github.io/lm-hub/#atlas?preset=retnet) (Retnet) | `retnet` / `nope` / `prenorm` / `swiglu` / `none` | retnet causal recurrent token mixing. | [arXiv:2307.08621](https://arxiv.org/abs/2307.08621) |
| [`rodimus`](https://zaychikliu.github.io/lm-hub/#atlas?preset=rodimus) (Rodimus) | `rodimus` / `nope` / `prenorm` / `swiglu` / `none` | rodimus causal recurrent token mixing. | — |
| [`rwkv7`](https://zaychikliu.github.io/lm-hub/#atlas?preset=rwkv7) (RWKV-7) | `rwkv7` / `nope` / `prenorm` / `swiglu` / `none` | rwkv7 causal recurrent token mixing. | [arXiv:2503.14456](https://arxiv.org/abs/2503.14456) |
| [`stable_gdn2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=stable_gdn2) (Stable Gated DeltaNet-2) | `stable_gdn2` / `nope` / `prenorm` / `swiglu` / `none` | Symmetric erase with decay-constrained recurrent writes. | [arXiv:2611.34051](https://arxiv.org/abs/2611.34051) |
| [`stable_gdn2_dclamp`](https://zaychikliu.github.io/lm-hub/#atlas?preset=stable_gdn2_dclamp) (Stable GDN-2 Dclamp) | `stable_gdn2` / `nope` / `prenorm` / `swiglu` / `none` | Asymmetric delta updates with a spectral decay clamp. | — |
| [`stable_gdn2_jproj`](https://zaychikliu.github.io/lm-hub/#atlas?preset=stable_gdn2_jproj) (Stable GDN-2 Jproj) | `stable_gdn2` / `nope` / `prenorm` / `swiglu` / `none` | Asymmetric delta updates with erasure-preserving j projection. | — |
| [`titans`](https://zaychikliu.github.io/lm-hub/#atlas?preset=titans) (Titans) | `titans` / `nope` / `prenorm` / `swiglu` / `none` | titans causal recurrent token mixing. | [arXiv:2501.00663](https://arxiv.org/abs/2501.00663) |
| [`ttt_linear`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ttt_linear) (Ttt Linear) | `ttt_linear` / `nope` / `prenorm` / `swiglu` / `none` | ttt_linear causal recurrent token mixing. | — |
| [`ttt_mlp`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ttt_mlp) (Ttt Mlp) | `ttt_mlp` / `nope` / `prenorm` / `swiglu` / `none` | ttt_mlp causal recurrent token mixing. | — |

## Sparse (`sparse`, 13)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`cobs_sparse`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cobs_sparse) (Cobs Sparse) | `cobs` / `rope` / `prenorm` / `swiglu` / `none` | cobs_sparse causal context selection. | — |
| [`csa2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=csa2) (CSA-2) | `csa2` / `rope` / `prenorm` / `swiglu` / `none` | CSA2 causal attention reference. | — |
| [`dsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dsa) (DeepSeek Sparse Attention) | `dsa` / `rope` / `prenorm` / `swiglu` / `none` | A lightweight indexer selects token context. | — |
| [`dsa_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dsa_moe) (DSA MoE) | `dsa` / `rope` / `prenorm` / `moe` / `none` | Sparse context selection with auxiliary-free expert routing. | — |
| [`ksa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ksa) (KSA) | `ksa` / `rope` / `prenorm` / `swiglu` / `none` | KSA causal attention reference. | — |
| [`maglev`](https://zaychikliu.github.io/lm-hub/#atlas?preset=maglev) (Maglev) | `maglev` / `rope` / `prenorm` / `swiglu` / `none` | MAGLEV causal attention reference. | — |
| [`moba`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moba) (Mixture of Block Attention) | `moba` / `rope` / `prenorm` / `swiglu` / `none` | Content-based block routing. | [arXiv:2502.13189](https://arxiv.org/abs/2502.13189) |
| [`moba_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moba_moe) (Moba MoE) | `moba` / `rope` / `prenorm` / `moe` / `none` | Sparse context selection with auxiliary-free expert routing. | — |
| [`nha`](https://zaychikliu.github.io/lm-hub/#atlas?preset=nha) (NHA) | `nha` / `rope` / `prenorm` / `swiglu` / `none` | NHA causal attention reference. | — |
| [`nsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=nsa) (Native Sparse Attention) | `nsa` / `rope` / `prenorm` / `swiglu` / `none` | Compression, selection, and local context. | [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) |
| [`nsa_mla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=nsa_mla) (NSA MLA) | `nsa` / `rope` / `prenorm` / `swiglu` / `none` | NSA context selection with QK normalization; latent KV compression is not implemented in this composition. | — |
| [`qsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=qsa) (Qsa) | `qsa` / `rope` / `prenorm` / `swiglu` / `none` | qsa causal context selection. | — |
| [`seer`](https://zaychikliu.github.io/lm-hub/#atlas?preset=seer) (Seer) | `seer` / `rope` / `prenorm` / `swiglu` / `none` | seer causal context selection. | — |

## Hybrid (`hybrid`, 19)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`deltanet_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deltanet_hybrid) (Deltanet Hybrid) | `deltanet` / `nope` / `prenorm` / `swiglu` / `none` | Delta recurrence interleaved with exact global attention. | — |
| [`gdn_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn_hybrid) (GDN Hybrid) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Three delta layers followed by global attention. | — |
| [`gdn_hybrid_swa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gdn_hybrid_swa) (GDN Hybrid SWA) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Alternating gated delta recurrence and sliding-window attention. | — |
| [`hybrid_gdn2_dsa_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_gdn2_dsa_moe) (Hybrid GDN-2 DSA MoE) | `gdn2` / `nope` / `prenorm` / `moe` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`hybrid_gdn_full_3_1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_gdn_full_3_1) (GDN + Full Attention (3:1)) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Three delta layers followed by global attention. | — |
| [`hybrid_kda_mla_3_1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_kda_mla_3_1) (KDA + MLA (3:1)) | `kda` / `nope` / `prenorm` / `swiglu` / `none` | Three recurrent layers followed by latent attention. | — |
| [`hybrid_mamba3_mla_3_1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_mamba3_mla_3_1) (Hybrid Mamba3 MLA 3 1) | `mamba3` / `nope` / `prenorm` / `swiglu` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`hybrid_rwkv7_gqa_3_1`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_rwkv7_gqa_3_1) (Hybrid RWKV-7 GQA 3 1) | `rwkv7` / `nope` / `prenorm` / `swiglu` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`hybrid_titans_swa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hybrid_titans_swa) (Hybrid Titans SWA) | `titans` / `nope` / `prenorm` / `swiglu` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`hymba`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hymba) (Hymba) | `hymba` / `rope` / `prenorm` / `swiglu` / `none` | Parallel attention and state-space heads with causal prefix meta tokens. | [arXiv:2411.13676](https://arxiv.org/abs/2411.13676) |
| [`jamba_mamba2_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=jamba_mamba2_hybrid) (Jamba Mamba2 Hybrid) | `mamba2` / `nope` / `prenorm` / `moe` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`k3`](https://zaychikliu.github.io/lm-hub/#atlas?preset=k3) (K3) | `kda` / `nope` / `block_attnres` / `latent_moe` / `none` | KDA and MLA with bounded latent experts. | — |
| [`kda_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kda_hybrid) (KDA Hybrid) | `kda` / `nope` / `prenorm` / `swiglu` / `none` | Three recurrent layers followed by latent attention. | — |
| [`minimax_lightning_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=minimax_lightning_hybrid) (Minimax Lightning Hybrid) | `lightning` / `nope` / `prenorm` / `moe` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`moba_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moba_hybrid) (Moba Hybrid) | `moba` / `rope` / `prenorm` / `swiglu` / `none` | Block-routed attention followed by a full attention layer. | — |
| [`qsa_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=qsa_hybrid) (Qsa Hybrid) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Three gated delta layers followed by pooled sparse retrieval. | — |
| [`qwen3_next_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=qwen3_next_hybrid) (Qwen3 Next Hybrid) | `gdn` / `nope` / `prenorm` / `moe` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |
| [`t3_hybrid_kda_dsa_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=t3_hybrid_kda_dsa_moe) (T3 Hybrid KDA DSA MoE) | `kda` / `nope` / `prenorm` / `moe` / `none` | Three KDA layers and one DSA layer over an expert FFN. | — |
| [`zamba_hybrid`](https://zaychikliu.github.io/lm-hub/#atlas?preset=zamba_hybrid) (Zamba Hybrid) | `mamba2` / `nope` / `prenorm` / `swiglu` / `none` | Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction. | — |

## KV-Friendly (`kv_friendly`, 16)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`dense_mqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_mqa) (Dense MQA) | `mqa` / `rope` / `prenorm` / `swiglu` / `none` | A single KV head shared by every query head. | — |
| [`gva`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gva) (Gva) | `gva` / `rope` / `prenorm` / `swiglu` / `none` | gva attention mechanism ablation. | — |
| [`kv_equal_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kv_equal_gqa) (Kv Equal GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with tied key/value projections. | — |
| [`kv_mirror`](https://zaychikliu.github.io/lm-hub/#atlas?preset=kv_mirror) (Kv Mirror) | `kv_mirror` / `rope` / `prenorm` / `swiglu` / `none` | kv_mirror attention mechanism ablation. | — |
| [`mla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla) (Multi-head Latent Attention) | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Compress the persistent KV representation. | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) |
| [`mla_absorb`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla_absorb) (MLA Absorb) | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Latent attention with normalized absorbed keys for decode. | — |
| [`mla_nope`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla_nope) (MLA NoPE) | `mla` / `nope` / `prenorm` / `swiglu` / `none` | Latent KV attention with an explicit positional/QK-norm ablation. | — |
| [`mla_nope_qknorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla_nope_qknorm) (MLA NoPE QK Norm) | `mla` / `nope` / `prenorm` / `swiglu` / `none` | Latent KV attention with an explicit positional/QK-norm ablation. | — |
| [`mla_qknorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mla_qknorm) (MLA QK Norm) | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Latent KV attention with an explicit positional/QK-norm ablation. | — |
| [`mova`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mova) (Mova) | `mova` / `rope` / `prenorm` / `swiglu` / `none` | mova attention mechanism ablation. | — |
| [`orthros`](https://zaychikliu.github.io/lm-hub/#atlas?preset=orthros) (Orthros) | `orthros` / `rope` / `prenorm` / `swiglu` / `none` | Orthros attention reference. | — |
| [`tpa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=tpa) (TPA) | `tpa` / `rope` / `prenorm` / `swiglu` / `none` | Contextual low-rank head and feature factors reconstruct attention keys and values. | [arXiv:2501.06425](https://arxiv.org/abs/2501.06425) |
| [`tpa_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=tpa_moe) (TPA MoE) | `tpa` / `rope` / `prenorm` / `moe` / `none` | Tensor-product attention with auxiliary-free expert routing. | — |
| [`yoco`](https://zaychikliu.github.io/lm-hub/#atlas?preset=yoco) (YOCO) | `yoco` / `rope` / `prenorm` / `swiglu` / `none` | Cache once across the decoder midpoint. | [arXiv:2405.05254](https://arxiv.org/abs/2405.05254) |
| [`yoco_pp`](https://zaychikliu.github.io/lm-hub/#atlas?preset=yoco_pp) (YOCO++) | `yoco_pp` / `rope` / `prenorm` / `swiglu` / `none` | Shared cross-layer decoder context. | — |
| [`yoco_swa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=yoco_swa) (Yoco SWA) | `yoco` / `rope` / `prenorm` / `swiglu` / `none` | One sliding-window layer precedes the YOCO self-decoder cache boundary and shared cross-decoder. | — |

## Looped (`looped`, 28)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`loop_attnres_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_attnres_moe) (Loop AttnRes MoE) | `gqa` / `rope` / `block_attnres` / `moe` / `prc` | Iteration-specific depth attention with sparse experts. | — |
| [`loop_circle`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_circle) (Loop Circle) | `gqa` / `rope` / `prenorm` / `swiglu` / `circle` | Tied depth with circle recurrence. | — |
| [`loop_deeploop`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_deeploop) (DeepLoop) | `gqa` / `rope` / `prenorm` / `swiglu` / `deeploop` | Scaled residuals stabilize a tied repeated stack. | — |
| [`loop_discoloop`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_discoloop) (Loop Discoloop) | `gqa` / `rope` / `prenorm` / `swiglu` / `discoloop` | Tied depth with discoloop recurrence. | — |
| [`loop_engram_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_engram_moe) (Loop Engram MoE) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Recurrent sparse experts with hashed n-gram memory. | — |
| [`loop_fixed_recursive`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_fixed_recursive) (Loop Fixed Recursive) | `gqa` / `rope` / `prenorm` / `swiglu` / `fixed_recursive` | Tied depth with fixed_recursive recurrence. | — |
| [`loop_foil`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_foil) (Loop Foil) | `gqa` / `rope` / `prenorm` / `moe` / `foil` | Tied depth with foil recurrence. | [arXiv:2609.35751](https://arxiv.org/abs/2609.35751) |
| [`loop_huginn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_huginn) (Loop Huginn) | `gqa` / `rope` / `prenorm` / `swiglu` / `huginn` | Tied depth with huginn recurrence. | [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) |
| [`loop_hybrid_kda_mla_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_hybrid_kda_mla_moe) (Loop Hybrid KDA MLA MoE) | `gqa` / `nope` / `prenorm` / `moe` / `prc` | Recurrent and latent attention with a shared global cache. | — |
| [`loop_iter_adaln_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_iter_adaln_moe) (Loop Iter Adaln MoE) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Iteration-conditioned normalization with sparse experts. | — |
| [`loop_latent_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_latent_moe) (Loop Latent MoE) | `gqa` / `rope` / `prenorm` / `latent_moe` / `prc` | Recurrent expert dispatch in a compressed latent space. | — |
| [`loop_loom_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_loom_moe) (Loop Loom MoE) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Iteration-specific routers with normalized expert outputs. | [arXiv:2610.01153](https://arxiv.org/abs/2610.01153) |
| [`loop_loopformer`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_loopformer) (Loop Loopformer) | `gqa` / `rope` / `prenorm` / `swiglu` / `loopformer` | Tied depth with loopformer recurrence. | — |
| [`loop_mhc_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_mhc_moe) (Loop mHC MoE) | `gqa` / `rope` / `mhc` / `moe` / `prc` | Recurrent sparse experts with manifold residual routing. | — |
| [`loop_mor`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_mor) (Mixture of Recursions) | `gqa` / `rope` / `prenorm` / `swiglu` / `mor` | Route individual tokens through repeated depth. | — |
| [`loop_mor_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_mor_moe) (Loop Mor MoE) | `gqa` / `rope` / `prenorm` / `moe` / `mor` | Token-wise adaptive recursion through sparse experts. | — |
| [`loop_ouro`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_ouro) (Ouro Multi-exit) | `gqa` / `rope` / `prenorm` / `swiglu` / `ouro` | Learn a distribution over recurrent exits. | [arXiv:2510.25741](https://arxiv.org/abs/2510.25741) |
| [`loop_ouro_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_ouro_moe) (Loop Ouro MoE) | `gqa` / `rope` / `prenorm` / `moe` / `ouro` | Multi-exit supervision of recurrent sparse experts. | — |
| [`loop_plt`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_plt) (Loop Plt) | `gqa` / `rope` / `prenorm` / `swiglu` / `plt` | Tied depth with plt recurrence. | — |
| [`loop_prc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_prc) (Prelude–Recurrent–Coda) | `gqa` / `rope` / `prenorm` / `swiglu` / `prc` | Repeat a tied core between untied endpoints. | — |
| [`loop_prc_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_prc_moe) (Loop Prc MoE) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Sparse experts in a tied recurrent core. | — |
| [`loop_shared_pool_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_shared_pool_moe) (Loop Shared Pool MoE) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | A shared expert pool across recurrent layers. | — |
| [`loop_shift1_fbt`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_shift1_fbt) (Loop Shift1 Fbt) | `gqa` / `rope` / `prenorm` / `swiglu` / `shift1_fbt` | Tied depth with shift1_fbt recurrence. | — |
| [`loop_urm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_urm) (Universal Reasoning Model) | `gqa` / `rope` / `prenorm` / `conv_swiglu` / `fixed_recursive` | Causal ConvSwiGLU with truncated loop backpropagation. | [arXiv:2512.14693](https://arxiv.org/abs/2512.14693) |
| [`loop_urm_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_urm_moe) (Loop Urm MoE) | `gqa` / `rope` / `prenorm` / `moe` / `fixed_recursive` | Convolutional experts with truncated recurrent backpropagation. | — |
| [`loop_ut_act`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_ut_act) (Loop Ut Act) | `gqa` / `rope` / `prenorm` / `swiglu` / `ut_act` | Tied depth with ut_act recurrence. | — |
| [`loop_yoco_u_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=loop_yoco_u_moe) (Loop Yoco U MoE) | `yoco` / `rope` / `prenorm` / `moe` / `yoco_u` | Repeated self decoding with one shared cross-decoder cache. | [arXiv:2604.01220](https://arxiv.org/abs/2604.01220) |
| [`t3_looped_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=t3_looped_moe) (T3 Looped MoE) | `mha` / `rope` / `prenorm` / `moe` / `prc` | Shared expert core repeated between independent endpoints. | — |

## Residual (`residual`, 29)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=attnres) (Attention Residuals) | `gqa` / `rope` / `attnres` / `swiglu` / `none` | Learned attention over depth. | — |
| [`attnres_canon_abcd`](https://zaychikliu.github.io/lm-hub/#atlas?preset=attnres_canon_abcd) (AttnRes Canon Abcd) | `gqa` / `rope` / `block_attnres` / `relu2` / `none` | Grouped block attention over depth with causal Canon A/B/C/D filters. | — |
| [`attnres_full_canon_abcd`](https://zaychikliu.github.io/lm-hub/#atlas?preset=attnres_full_canon_abcd) (AttnRes Full Canon Abcd) | `gqa` / `rope` / `attnres` / `relu2` / `none` | Full attention over depth with causal Canon A/B/C/D filters. | — |
| [`block_attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=block_attnres) (Block Attention Residuals) | `gqa` / `rope` / `block_attnres` / `swiglu` / `none` | Attend over grouped depth sources. | — |
| [`ddl_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ddl_gqa) (DDL GQA) | `gqa` / `rope` / `ddl` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`deepnorm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deepnorm_gqa) (Deepnorm GQA) | `gqa` / `rope` / `deepnorm` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`denseformer_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=denseformer_gqa) (DenseFormer GQA) | `gqa` / `rope` / `denseformer` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | [arXiv:2402.02622](https://arxiv.org/abs/2402.02622) |
| [`go_mhc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=go_mhc) (Go mHC) | `gqa` / `rope` / `go_mhc` / `swiglu` / `none` | go_mhc depth information routing. | — |
| [`hc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hc) (Hyper-Connections) | `gqa` / `rope` / `hc` / `swiglu` / `none` | Learned interactions between parallel residual streams. | [arXiv:2409.19606](https://arxiv.org/abs/2409.19606) |
| [`laurel_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=laurel_gqa) (LAuReL GQA) | `gqa` / `rope` / `laurel` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | [arXiv:2411.07501](https://arxiv.org/abs/2411.07501) |
| [`lr_attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=lr_attnres) (Lr AttnRes) | `gqa` / `rope` / `lr_attnres` / `swiglu` / `none` | lr_attnres depth information routing. | — |
| [`mhar`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mhar) (Mhar) | `gqa` / `rope` / `mhar` / `swiglu` / `none` | mhar depth information routing. | — |
| [`mhc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mhc) (Manifold Hyper-Connections) | `gqa` / `rope` / `mhc` / `swiglu` / `none` | Doubly stochastic residual stream mixing. | — |
| [`mhc_lite`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mhc_lite) (mHC Lite) | `gqa` / `rope` / `mhc_lite` / `swiglu` / `none` | mhc_lite depth information routing. | — |
| [`moda`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moda) (Moda) | `gqa` / `rope` / `moda` / `swiglu` / `none` | moda depth information routing. | — |
| [`model_carving`](https://zaychikliu.github.io/lm-hub/#atlas?preset=model_carving) (Model Carving) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Learn static sublayer gates with a sparsity penalty. | [arXiv:2611.27962](https://arxiv.org/abs/2611.27962) |
| [`model_carving_attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=model_carving_attnres) (Model Carving + Block AttnRes) | `gqa` / `rope` / `block_attnres` / `swiglu` / `none` | Static sublayer gates with grouped depth attention. | [arXiv:2611.27962](https://arxiv.org/abs/2611.27962) |
| [`msar`](https://zaychikliu.github.io/lm-hub/#atlas?preset=msar) (Msar) | `gqa` / `rope` / `msar` / `swiglu` / `none` | msar depth information routing. | — |
| [`mudd_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=mudd_gqa) (Mudd GQA) | `gqa` / `rope` / `mudd` / `swiglu` / `none` | Multiway dynamic dense skip connections with grouped-query attention. | [arXiv:2502.12170](https://arxiv.org/abs/2502.12170) |
| [`nanogpt_speedrun`](https://zaychikliu.github.io/lm-hub/#atlas?preset=nanogpt_speedrun) (NanoGPT Speedrun Synthesis) | `gqa` / `half_truncated_rope` / `mudd` / `relu2` / `none` | A compact synthesis of public speedrun mechanisms. | — |
| [`ngpt`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ngpt) (Ngpt) | `gqa` / `rope` / `ngpt` / `swiglu` / `none` | ngpt depth information routing. | — |
| [`perinorm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=perinorm_gqa) (Perinorm GQA) | `gqa` / `rope` / `perinorm` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`residual_standard`](https://zaychikliu.github.io/lm-hub/#atlas?preset=residual_standard) (Residual Standard) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Standard pre-normalized residual addition. | — |
| [`sandwich_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=sandwich_gqa) (Sandwich GQA) | `gqa` / `rope` / `sandwich` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`simplehc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=simplehc) (Simplehc) | `gqa` / `rope` / `simple_hc` / `swiglu` / `none` | simplehc depth information routing. | — |
| [`unet_skip`](https://zaychikliu.github.io/lm-hub/#atlas?preset=unet_skip) (Unet Skip) | `gqa` / `rope` / `unet_skip` / `swiglu` / `none` | unet_skip depth information routing. | — |
| [`value_residual_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=value_residual_gqa) (Value Residual GQA) | `gqa` / `rope` / `value_residual` / `swiglu` / `none` | Grouped-query attention with an explicit residual-path study. | — |
| [`whitematter`](https://zaychikliu.github.io/lm-hub/#atlas?preset=whitematter) (Whitematter) | `gqa` / `rope` / `whitematter` / `swiglu` / `none` | whitematter depth information routing. | — |
| [`xhc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=xhc) (Xhc) | `gqa` / `rope` / `xhc` / `swiglu` / `none` | xhc depth information routing. | — |

## MoE (`moe`, 19)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`deepseek_v3_group_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=deepseek_v3_group_moe) (Deepseek V3 Group MoE) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`engram_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=engram_moe) (Engram MoE) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse experts augmented with hashed n-gram memory. | — |
| [`latent_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=latent_moe) (Latent MoE) | `gqa` / `rope` / `prenorm` / `latent_moe` / `none` | Dispatch experts in a narrower latent space. | — |
| [`moe_attnres`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_attnres) (MoE AttnRes) | `gqa` / `rope` / `block_attnres` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_aux_free`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_aux_free) (Auxiliary-free MoE) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Fine-grained experts with unbiased output weights. | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) |
| [`moe_conv_swiglu`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_conv_swiglu) (MoE Conv Swiglu) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_expert_choice`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_expert_choice) (MoE Expert Choice) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_fine_grained`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_fine_grained) (MoE Fine Grained) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_hash`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_hash) (Hash-routed MoE) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Deterministic token-ID expert selection. | — |
| [`moe_mhc`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_mhc) (MoE mHC) | `gqa` / `rope` / `mhc` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_mqb`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_mqb) (MoE Mqb) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse expert dispatch with mqb balancing. | — |
| [`moe_mtp`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_mtp) (MoE MTP) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`moe_no_renorm`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_no_renorm) (MoE No Renorm) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Top-k softmax gates retain their selected probability mass. | — |
| [`moe_quantile`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_quantile) (MoE Quantile) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse expert dispatch with quantile balancing. | — |
| [`moe_shared_pool`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_shared_pool) (MoE Shared Pool) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Experts shared between transformer layers. | — |
| [`moe_zero_top_p`](https://zaychikliu.github.io/lm-hub/#atlas?preset=moe_zero_top_p) (MoE Zero Top P) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse expert dispatch with zero_expert_top_p balancing. | — |
| [`qwen3_moe_gated_shared`](https://zaychikliu.github.io/lm-hub/#atlas?preset=qwen3_moe_gated_shared) (Qwen3 MoE Gated Shared) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | — |
| [`remoe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=remoe) (ReMoE) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Compact expert-routing mechanism study; not a published checkpoint recipe. | [arXiv:2412.14711](https://arxiv.org/abs/2412.14711) |
| [`t3_moe_relu2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=t3_moe_relu2) (T3 MoE Relu2) | `mha` / `rope` / `prenorm` / `moe` / `none` | Compact T3-style MoE shell with a dense first layer. | — |

## Memory (`memory`, 13)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`cartridge_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cartridge_gqa) (Cartridge GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with cartridge external memory. | — |
| [`cplm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=cplm_gqa) (Cplm GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Copy-paste language model output head. | — |
| [`engram_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=engram_gqa) (Engram + GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Hashed local language memory beside attention. | — |
| [`engram_mla`](https://zaychikliu.github.io/lm-hub/#atlas?preset=engram_mla) (Engram MLA) | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Hashed n-gram memory with latent attention. | — |
| [`hnet_chunk_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hnet_chunk_gqa) (H-Net Chunk GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Causal chunked processing around grouped-query attention. | [arXiv:2507.07955](https://arxiv.org/abs/2507.07955) |
| [`memory_attn_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=memory_attn_gqa) (Memory Attention + GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Augment values with token-indexed memory. | — |
| [`oe_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=oe_gqa) (OE GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Over-encoding memory with grouped-query attention. | — |
| [`pkm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=pkm_gqa) (PKM GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with pkm external memory. | — |
| [`pkm_moe`](https://zaychikliu.github.io/lm-hub/#atlas?preset=pkm_moe) (PKM MoE) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Product-key memory with auxiliary-free expert routing. | — |
| [`ple_stem_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=ple_stem_gqa) (Ple Stem GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with ple_stem external memory. | — |
| [`smear_backout_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=smear_backout_gqa) (Smear Backout GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Causal input smear and learned output backout. | — |
| [`sps_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=sps_gqa) (Sps GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Separate prediction stream with grouped-query attention. | — |
| [`xgram_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=xgram_gqa) (Xgram GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with xgram external memory. | — |

## Modifiers & PE (`others`, 33)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| [`alibi_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=alibi_gqa) (ALiBi GQA) | `gqa` / `alibi` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit positional encoding study. | [arXiv:2108.12409](https://arxiv.org/abs/2108.12409) |
| [`avnorm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=avnorm_gqa) (Avnorm GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | — |
| [`dense_sssl`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dense_sssl) (Dense Sssl) | `swa` / `rope` / `prenorm` / `swiglu` / `none` | Three sliding-window layers followed by full attention. | — |
| [`derf_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=derf_gqa) (Derf GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | [arXiv:2512.10938](https://arxiv.org/abs/2512.10938) |
| [`diff_attn_v2_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=diff_attn_v2_gqa) (Diff Attn V2 GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Differential attention V2 with grouped KV heads. | — |
| [`drope_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=drope_gqa) (Drope GQA) | `gqa` / `drope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with drope positions. | — |
| [`dyt_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=dyt_gqa) (DyT GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | [arXiv:2503.10622](https://arxiv.org/abs/2503.10622) |
| [`entmax_attn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=entmax_attn) (Entmax Attn) | `entmax_attn` / `rope` / `prenorm` / `swiglu` / `none` | entmax_attn attention mechanism ablation. | — |
| [`fix`](https://zaychikliu.github.io/lm-hub/#atlas?preset=fix) (Fix) | `fix` / `rope` / `prenorm` / `swiglu` / `none` | fix attention mechanism ablation. | — |
| [`fope_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=fope_gqa) (FoPE GQA) | `gqa` / `fope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit positional encoding study. | — |
| [`fox`](https://zaychikliu.github.io/lm-hub/#atlas?preset=fox) (Fox) | `fox` / `rope` / `prenorm` / `swiglu` / `none` | fox attention mechanism ablation. | — |
| [`gated_attention`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gated_attention) (Gated Attention) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Elementwise gating of attention output. | — |
| [`gated_attention_headwise`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gated_attention_headwise) (Gated Attention Headwise) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | One attention output gate per head. | — |
| [`gau_relu2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=gau_relu2) (Gau Relu2) | `gau_relu2` / `rope` / `prenorm` / `swiglu` / `none` | gau_relu2 attention mechanism ablation. | — |
| [`grape_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=grape_gqa) (Grape GQA) | `gqa` / `grape` / `prenorm` / `swiglu` / `none` | Grouped-query attention with grape positions. | — |
| [`half_trunc_rope_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=half_trunc_rope_gqa) (Half Trunc RoPE GQA) | `gqa` / `half_truncated_rope` / `prenorm` / `swiglu` / `none` | Half-truncated rotary positions with grouped-query attention. | — |
| [`hysparse2`](https://zaychikliu.github.io/lm-hub/#atlas?preset=hysparse2) (Hysparse2) | `hysparse2` / `rope` / `prenorm` / `swiglu` / `none` | hysparse2 attention mechanism ablation. | — |
| [`inkling_rel`](https://zaychikliu.github.io/lm-hub/#atlas?preset=inkling_rel) (Inkling Rel) | `inkling_rel` / `nope` / `prenorm` / `swiglu` / `none` | Query-dependent learned relative positional attention. | — |
| [`isru_softcap_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=isru_softcap_gqa) (Isru Softcap GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Inverse-square-root softcapping of language-model logits. | — |
| [`lfm2_conv`](https://zaychikliu.github.io/lm-hub/#atlas?preset=lfm2_conv) (Lfm2 Conv) | `lfm2_conv` / `rope` / `prenorm` / `swiglu` / `none` | lfm2_conv attention mechanism ablation. | — |
| [`multimax`](https://zaychikliu.github.io/lm-hub/#atlas?preset=multimax) (Multimax) | `multimax` / `rope` / `prenorm` / `swiglu` / `none` | multimax attention mechanism ablation. | — |
| [`paired_head_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=paired_head_gqa) (Paired Head GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Paired query heads and key offsets with grouped-query attention. | — |
| [`param_free_rms_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=param_free_rms_gqa) (Param Free Rms GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | — |
| [`partial_rope_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=partial_rope_gqa) (Partial RoPE GQA) | `gqa` / `partial_rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit positional encoding study. | [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) |
| [`rope2d_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=rope2d_gqa) (Rope2d GQA) | `gqa` / `rope_2d` / `prenorm` / `swiglu` / `none` | Grouped-query attention with rope_2d positions. | — |
| [`row_l2_attn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=row_l2_attn) (Row L2 Attn) | `row_l2_attn` / `rope` / `prenorm` / `swiglu` / `none` | row_l2_attn attention mechanism ablation. | — |
| [`seednorm_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=seednorm_gqa) (Seednorm GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit normalization study. | — |
| [`situ_glu_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=situ_glu_gqa) (Situ Glu GQA) | `gqa` / `rope` / `prenorm` / `situ_glu` / `none` | Bounded SiTU-GLU feed-forward activations with grouped-query attention. | — |
| [`swa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=swa) (SWA) | `swa` / `rope` / `prenorm` / `swiglu` / `none` | swa attention mechanism ablation. | — |
| [`tsallis_fy_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=tsallis_fy_gqa) (Tsallis Fy GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Tsallis Fenchel-Young language loss with alpha 1.5. | — |
| [`wall_attn`](https://zaychikliu.github.io/lm-hub/#atlas?preset=wall_attn) (Wall Attn) | `wall_attn` / `rope` / `prenorm` / `swiglu` / `none` | wall_attn attention mechanism ablation. | — |
| [`xsa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=xsa) (Xsa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Remove the self-value projection in FP32. | — |
| [`yarn_gqa`](https://zaychikliu.github.io/lm-hub/#atlas?preset=yarn_gqa) (YaRN GQA) | `gqa` / `yarn` / `prenorm` / `swiglu` / `none` | Grouped-query attention with an explicit positional encoding study. | [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) |
