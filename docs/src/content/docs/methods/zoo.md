---
title: Model Zoo (143 Presets)
description: Complete catalog of 143 five-axis architecture presets across 10 families.
---

Auto-generated from `website/src/data/research_atlas.json`, covering all **10 architecture families and 143 canonical presets**. Inspect diagrams, cost audits, and side-by-side curves in the [Interactive Atlas](https://zaychikliu.github.io/lm-hub/#atlas).

## Baseline (`baseline`, 4)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `dense_full` (dense full) | `mha` / `rope` / `prenorm` / `swiglu` / `none` | Full causal multi-head attention with value embeddings. | — |
| `dense_gqa` (Dense GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | A compact grouped-query baseline. | 2305.13245 |
| `dense_mha` (Dense MHA) | `mha` / `rope` / `prenorm` / `swiglu` / `none` | A full multi-head attention baseline. | 1706.03762 |
| `mha_no_ve` (mha no ve) | `mha` / `rope` / `prenorm` / `swiglu` / `none` | Full multi-head attention without value embeddings. | — |

## Linear / SSM (`linear`, 29)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `comba` (comba) | `comba` / `nope` / `prenorm` / `swiglu` / `none` | comba causal recurrent token mixing. | — |
| `deltanet` (DeltaNet) | `deltanet` / `nope` / `prenorm` / `swiglu` / `none` | Associative memory with delta updates. | — |
| `deltaproduct` (deltaproduct) | `deltaproduct` / `nope` / `prenorm` / `swiglu` / `none` | deltaproduct causal recurrent token mixing. | — |
| `elu_linear` (elu linear) | `elu_linear` / `nope` / `prenorm` / `swiglu` / `none` | elu_linear causal recurrent token mixing. | — |
| `elu_norm` (elu norm) | `elu_norm` / `nope` / `prenorm` / `swiglu` / `none` | elu_norm causal recurrent token mixing. | — |
| `elu_qknorm` (elu qknorm) | `elu_qknorm` / `nope` / `prenorm` / `swiglu` / `none` | elu_qknorm causal recurrent token mixing. | — |
| `gdn` (Gated DeltaNet) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Gated delta-rule recurrent memory. | 2412.06464 |
| `gdn2` (gdn2) | `gdn2` / `nope` / `prenorm` / `swiglu` / `none` | gdn2 causal recurrent token mixing. | — |
| `gla` (Gated Linear Attention) | `gla` / `nope` / `prenorm` / `swiglu` / `none` | Data-dependent forgetting in linear attention. | 2312.06635 |
| `gsa` (gsa) | `gsa` / `nope` / `prenorm` / `swiglu` / `none` | gsa causal recurrent token mixing. | — |
| `gsa_qknorm` (gsa qknorm) | `gsa` / `nope` / `prenorm` / `swiglu` / `none` | Gated slot attention with QK normalization. | — |
| `ham_lola` (ham lola) | `ham` / `nope` / `prenorm` / `swiglu` / `none` | ham_lola causal recurrent token mixing. | — |
| `hgrn2` (hgrn2) | `hgrn2` / `nope` / `prenorm` / `swiglu` / `none` | hgrn2 causal recurrent token mixing. | — |
| `kda` (Kimi Delta Attention) | `kda` / `nope` / `prenorm` / `swiglu` / `none` | Channel-dependent recurrent decay. | — |
| `kda_no_ve` (kda no ve) | `kda` / `nope` / `prenorm` / `swiglu` / `none` | KDA without token-indexed value embeddings. | — |
| `lact` (lact) | `lact` / `nope` / `prenorm` / `swiglu` / `none` | lact causal recurrent token mixing. | — |
| `log_linear` (log linear) | `log_linear` / `nope` / `prenorm` / `swiglu` / `none` | log_linear causal recurrent token mixing. | — |
| `mamba2` (Mamba-2) | `mamba2` / `nope` / `prenorm` / `swiglu` / `none` | State-space token mixing. | 2405.21060 |
| `mamba3` (mamba3) | `mamba3` / `nope` / `prenorm` / `swiglu` / `none` | mamba3 causal recurrent token mixing. | — |
| `mesanet` (mesanet) | `mesanet` / `nope` / `prenorm` / `swiglu` / `none` | mesanet causal recurrent token mixing. | — |
| `mom_sse` (mom sse) | `mom` / `nope` / `prenorm` / `swiglu` / `none` | mom_sse causal recurrent token mixing. | — |
| `path` (path) | `path` / `nope` / `prenorm` / `swiglu` / `none` | path causal recurrent token mixing. | — |
| `retnet` (retnet) | `retnet` / `nope` / `prenorm` / `swiglu` / `none` | retnet causal recurrent token mixing. | — |
| `rodimus` (rodimus) | `rodimus` / `nope` / `prenorm` / `swiglu` / `none` | rodimus causal recurrent token mixing. | — |
| `rwkv7` (rwkv7) | `rwkv7` / `nope` / `prenorm` / `swiglu` / `none` | rwkv7 causal recurrent token mixing. | — |
| `stable_gdn2` (Stable Gated DeltaNet-2) | `stable_gdn2` / `nope` / `prenorm` / `swiglu` / `none` | Symmetric erase with decay-constrained recurrent writes. | 2611.34051 |
| `titans` (titans) | `titans` / `nope` / `prenorm` / `swiglu` / `none` | titans causal recurrent token mixing. | — |
| `ttt_linear` (ttt linear) | `ttt_linear` / `nope` / `prenorm` / `swiglu` / `none` | ttt_linear causal recurrent token mixing. | — |
| `ttt_mlp` (ttt mlp) | `ttt_mlp` / `nope` / `prenorm` / `swiglu` / `none` | ttt_mlp causal recurrent token mixing. | — |

## Sparse (`sparse`, 6)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `cobs_sparse` (cobs sparse) | `cobs` / `rope` / `prenorm` / `swiglu` / `none` | cobs_sparse causal context selection. | — |
| `dsa` (DeepSeek Sparse Attention) | `dsa` / `rope` / `prenorm` / `swiglu` / `none` | A lightweight indexer selects token context. | — |
| `moba` (Mixture of Block Attention) | `moba` / `rope` / `prenorm` / `swiglu` / `none` | Content-based block routing. | 2502.13189 |
| `nsa` (Native Sparse Attention) | `nsa` / `rope` / `prenorm` / `swiglu` / `none` | Compression, selection, and local context. | 2502.11089 |
| `qsa` (qsa) | `qsa` / `rope` / `prenorm` / `swiglu` / `none` | qsa causal context selection. | — |
| `seer` (seer) | `seer` / `rope` / `prenorm` / `swiglu` / `none` | seer causal context selection. | — |

## Hybrid (`hybrid`, 9)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `deltanet_hybrid` (deltanet hybrid) | `deltanet` / `nope` / `prenorm` / `swiglu` / `none` | Delta recurrence interleaved with exact global attention. | — |
| `gdn_hybrid` (GDN + Full Attention (3:1)) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Three delta layers followed by global attention. | — |
| `gdn_hybrid_swa` (gdn hybrid swa) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Alternating gated delta recurrence and sliding-window attention. | — |
| `hybrid_gdn_full_3_1` (GDN + Full Attention (3:1)) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Three delta layers followed by global attention. | — |
| `hybrid_kda_mla_3_1` (KDA + MLA (3:1)) | `kda` / `nope` / `prenorm` / `swiglu` / `none` | Three recurrent layers followed by latent attention. | — |
| `kda_hybrid` (KDA + MLA (3:1)) | `kda` / `nope` / `prenorm` / `swiglu` / `none` | Three recurrent layers followed by latent attention. | — |
| `moba_hybrid` (moba hybrid) | `moba` / `rope` / `prenorm` / `swiglu` / `none` | Block-routed attention followed by a full attention layer. | — |
| `qsa_hybrid` (qsa hybrid) | `gdn` / `nope` / `prenorm` / `swiglu` / `none` | Three gated delta layers followed by pooled sparse retrieval. | — |
| `t3_hybrid_kda_dsa_moe` (t3 hybrid kda dsa moe) | `kda` / `nope` / `prenorm` / `moe` / `none` | Three KDA layers and one DSA layer over an expert FFN. | — |

## KV-Friendly (`kv_friendly`, 10)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `dense_mqa` (dense mqa) | `mqa` / `rope` / `prenorm` / `swiglu` / `none` | A single KV head shared by every query head. | — |
| `gva` (gva) | `gva` / `rope` / `prenorm` / `swiglu` / `none` | gva attention mechanism ablation. | — |
| `kv_mirror` (kv mirror) | `kv_mirror` / `rope` / `prenorm` / `swiglu` / `none` | kv_mirror attention mechanism ablation. | — |
| `mla` (Multi-head Latent Attention) | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Compress the persistent KV representation. | 2405.04434 |
| `mla_nope` (mla nope) | `mla` / `nope` / `prenorm` / `swiglu` / `none` | Latent KV attention with an explicit positional/QK-norm ablation. | — |
| `mla_nope_qknorm` (mla nope qknorm) | `mla` / `nope` / `prenorm` / `swiglu` / `none` | Latent KV attention with an explicit positional/QK-norm ablation. | — |
| `mla_qknorm` (mla qknorm) | `mla` / `rope` / `prenorm` / `swiglu` / `none` | Latent KV attention with an explicit positional/QK-norm ablation. | — |
| `mova` (mova) | `mova` / `rope` / `prenorm` / `swiglu` / `none` | mova attention mechanism ablation. | — |
| `yoco` (YOCO) | `yoco` / `rope` / `prenorm` / `swiglu` / `none` | Cache once across the decoder midpoint. | 2405.05254 |
| `yoco_pp` (YOCO++) | `yoco_pp` / `rope` / `prenorm` / `swiglu` / `none` | Shared cross-layer decoder context. | — |

## Looped (`looped`, 28)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `loop_attnres_moe` (loop attnres moe) | `gqa` / `rope` / `block_attnres` / `moe` / `prc` | Iteration-specific depth attention with sparse experts. | — |
| `loop_circle` (loop circle) | `gqa` / `rope` / `prenorm` / `swiglu` / `circle` | Tied depth with circle recurrence. | — |
| `loop_deeploop` (DeepLoop) | `gqa` / `rope` / `prenorm` / `swiglu` / `deeploop` | Scaled residuals stabilize a tied repeated stack. | — |
| `loop_discoloop` (loop discoloop) | `gqa` / `rope` / `prenorm` / `swiglu` / `discoloop` | Tied depth with discoloop recurrence. | — |
| `loop_engram_moe` (loop engram moe) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Recurrent sparse experts with hashed n-gram memory. | — |
| `loop_fixed_recursive` (loop fixed recursive) | `gqa` / `rope` / `prenorm` / `swiglu` / `fixed_recursive` | Tied depth with fixed_recursive recurrence. | — |
| `loop_foil` (loop foil) | `gqa` / `rope` / `prenorm` / `moe` / `foil` | Tied depth with foil recurrence. | — |
| `loop_huginn` (loop huginn) | `gqa` / `rope` / `prenorm` / `swiglu` / `huginn` | Tied depth with huginn recurrence. | — |
| `loop_hybrid_kda_mla_moe` (loop hybrid kda mla moe) | `gqa` / `nope` / `prenorm` / `moe` / `prc` | Recurrent and latent attention with a shared global cache. | — |
| `loop_iter_adaln_moe` (loop iter adaln moe) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Iteration-conditioned normalization with sparse experts. | — |
| `loop_latent_moe` (loop latent moe) | `gqa` / `rope` / `prenorm` / `latent_moe` / `prc` | Recurrent expert dispatch in a compressed latent space. | — |
| `loop_loom_moe` (loop loom moe) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Iteration-specific routers with normalized expert outputs. | — |
| `loop_loopformer` (loop loopformer) | `gqa` / `rope` / `prenorm` / `swiglu` / `loopformer` | Tied depth with loopformer recurrence. | — |
| `loop_mhc_moe` (loop mhc moe) | `gqa` / `rope` / `mhc` / `moe` / `prc` | Recurrent sparse experts with manifold residual routing. | — |
| `loop_mor` (Mixture of Recursions) | `gqa` / `rope` / `prenorm` / `swiglu` / `mor` | Route individual tokens through repeated depth. | — |
| `loop_mor_moe` (loop mor moe) | `gqa` / `rope` / `prenorm` / `moe` / `mor` | Token-wise adaptive recursion through sparse experts. | — |
| `loop_ouro` (Ouro Multi-exit) | `gqa` / `rope` / `prenorm` / `swiglu` / `ouro` | Learn a distribution over recurrent exits. | — |
| `loop_ouro_moe` (loop ouro moe) | `gqa` / `rope` / `prenorm` / `moe` / `ouro` | Multi-exit supervision of recurrent sparse experts. | — |
| `loop_plt` (loop plt) | `gqa` / `rope` / `prenorm` / `swiglu` / `plt` | Tied depth with plt recurrence. | — |
| `loop_prc` (Prelude–Recurrent–Coda) | `gqa` / `rope` / `prenorm` / `swiglu` / `prc` | Repeat a tied core between untied endpoints. | — |
| `loop_prc_moe` (loop prc moe) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | Sparse experts in a tied recurrent core. | — |
| `loop_shared_pool_moe` (loop shared pool moe) | `gqa` / `rope` / `prenorm` / `moe` / `prc` | A shared expert pool across recurrent layers. | — |
| `loop_shift1_fbt` (loop shift1 fbt) | `gqa` / `rope` / `prenorm` / `swiglu` / `shift1_fbt` | Tied depth with shift1_fbt recurrence. | — |
| `loop_urm` (Universal Reasoning Model) | `gqa` / `rope` / `prenorm` / `conv_swiglu` / `fixed_recursive` | Causal ConvSwiGLU with truncated loop backpropagation. | 2512.14693 |
| `loop_urm_moe` (loop urm moe) | `gqa` / `rope` / `prenorm` / `moe` / `fixed_recursive` | Convolutional experts with truncated recurrent backpropagation. | — |
| `loop_ut_act` (loop ut act) | `gqa` / `rope` / `prenorm` / `swiglu` / `ut_act` | Tied depth with ut_act recurrence. | — |
| `loop_yoco_u_moe` (loop yoco u moe) | `yoco` / `rope` / `prenorm` / `moe` / `yoco_u` | Repeated self decoding with one shared cross-decoder cache. | — |
| `t3_looped_moe` (t3 looped moe) | `mha` / `rope` / `prenorm` / `moe` / `prc` | Shared expert core repeated between independent endpoints. | — |

## Residual (`residual`, 20)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `attnres` (Attention Residuals) | `gqa` / `rope` / `attnres` / `swiglu` / `none` | Learned attention over depth. | — |
| `attnres_canon_abcd` (attnres canon abcd) | `gqa` / `rope` / `block_attnres` / `relu2` / `none` | Grouped block attention over depth with causal Canon A/B/C/D filters. | — |
| `attnres_full_canon_abcd` (attnres full canon abcd) | `gqa` / `rope` / `attnres` / `relu2` / `none` | Full attention over depth with causal Canon A/B/C/D filters. | — |
| `block_attnres` (Block Attention Residuals) | `gqa` / `rope` / `block_attnres` / `swiglu` / `none` | Attend over grouped depth sources. | — |
| `go_mhc` (go mhc) | `gqa` / `rope` / `go_mhc` / `swiglu` / `none` | go_mhc depth information routing. | — |
| `hc` (Hyper-Connections) | `gqa` / `rope` / `hc` / `swiglu` / `none` | Learned interactions between parallel residual streams. | 2409.19606 |
| `lr_attnres` (lr attnres) | `gqa` / `rope` / `lr_attnres` / `swiglu` / `none` | lr_attnres depth information routing. | — |
| `mhar` (mhar) | `gqa` / `rope` / `mhar` / `swiglu` / `none` | mhar depth information routing. | — |
| `mhc` (Manifold Hyper-Connections) | `gqa` / `rope` / `mhc` / `swiglu` / `none` | Doubly stochastic residual stream mixing. | — |
| `mhc_lite` (mhc lite) | `gqa` / `rope` / `mhc_lite` / `swiglu` / `none` | mhc_lite depth information routing. | — |
| `moda` (moda) | `gqa` / `rope` / `moda` / `swiglu` / `none` | moda depth information routing. | — |
| `model_carving` (Model Carving) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Learn static sublayer gates with a sparsity penalty. | 2611.27962 |
| `model_carving_attnres` (Model Carving + Block AttnRes) | `gqa` / `rope` / `block_attnres` / `swiglu` / `none` | Static sublayer gates with grouped depth attention. | 2611.27962 |
| `msar` (msar) | `gqa` / `rope` / `msar` / `swiglu` / `none` | msar depth information routing. | — |
| `ngpt` (ngpt) | `gqa` / `rope` / `ngpt` / `swiglu` / `none` | ngpt depth information routing. | — |
| `residual_standard` (residual standard) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Standard pre-normalized residual addition. | — |
| `simplehc` (simplehc) | `gqa` / `rope` / `simple_hc` / `swiglu` / `none` | simplehc depth information routing. | — |
| `unet_skip` (unet skip) | `gqa` / `rope` / `unet_skip` / `swiglu` / `none` | unet_skip depth information routing. | — |
| `whitematter` (whitematter) | `gqa` / `rope` / `whitematter` / `swiglu` / `none` | whitematter depth information routing. | — |
| `xhc` (xhc) | `gqa` / `rope` / `xhc` / `swiglu` / `none` | xhc depth information routing. | — |

## MoE (`moe`, 9)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `engram_moe` (engram moe) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse experts augmented with hashed n-gram memory. | — |
| `latent_moe` (Latent MoE) | `gqa` / `rope` / `prenorm` / `latent_moe` / `none` | Dispatch experts in a narrower latent space. | — |
| `moe_aux_free` (Auxiliary-free MoE) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Fine-grained experts with unbiased output weights. | 2412.19437 |
| `moe_hash` (Hash-routed MoE) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Deterministic token-ID expert selection. | — |
| `moe_mqb` (moe mqb) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse expert dispatch with mqb balancing. | — |
| `moe_quantile` (moe quantile) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse expert dispatch with quantile balancing. | — |
| `moe_shared_pool` (moe shared pool) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Experts shared between transformer layers. | — |
| `moe_zero_top_p` (moe zero top p) | `gqa` / `rope` / `prenorm` / `moe` / `none` | Sparse expert dispatch with zero_expert_top_p balancing. | — |
| `t3_moe_relu2` (t3 moe relu2) | `mha` / `rope` / `prenorm` / `moe` / `none` | Compact T3-style MoE shell with a dense first layer. | — |

## Memory (`memory`, 9)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `cartridge_gqa` (cartridge gqa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with cartridge external memory. | — |
| `cplm_gqa` (cplm gqa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Copy-paste language model output head. | — |
| `engram_gqa` (Engram + GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Hashed local language memory beside attention. | — |
| `memory_attn_gqa` (Memory Attention + GQA) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Augment values with token-indexed memory. | — |
| `pkm_gqa` (pkm gqa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with pkm external memory. | — |
| `ple_stem_gqa` (ple stem gqa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with ple_stem external memory. | — |
| `smear_backout_gqa` (smear backout gqa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Causal input smear and learned output backout. | — |
| `sps_gqa` (sps gqa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Separate prediction stream with grouped-query attention. | — |
| `xgram_gqa` (xgram gqa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with xgram external memory. | — |

## Modifiers & PE (`others`, 19)

| Preset (`id`) | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |
|---|---|---|---|
| `dense_sssl` (dense sssl) | `swa` / `rope` / `prenorm` / `swiglu` / `none` | Three sliding-window layers followed by full attention. | — |
| `diff_attn_v2_gqa` (diff attn v2 gqa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Differential attention V2 with grouped KV heads. | — |
| `drope_gqa` (drope gqa) | `gqa` / `drope` / `prenorm` / `swiglu` / `none` | Grouped-query attention with drope positions. | — |
| `entmax_attn` (entmax attn) | `entmax_attn` / `rope` / `prenorm` / `swiglu` / `none` | entmax_attn attention mechanism ablation. | — |
| `fix` (fix) | `fix` / `rope` / `prenorm` / `swiglu` / `none` | fix attention mechanism ablation. | — |
| `fox` (fox) | `fox` / `rope` / `prenorm` / `swiglu` / `none` | fox attention mechanism ablation. | — |
| `gated_attention` (gated attention) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Elementwise gating of attention output. | — |
| `gated_attention_headwise` (gated attention headwise) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | One attention output gate per head. | — |
| `gau_relu2` (gau relu2) | `gau_relu2` / `rope` / `prenorm` / `swiglu` / `none` | gau_relu2 attention mechanism ablation. | — |
| `grape_gqa` (grape gqa) | `gqa` / `grape` / `prenorm` / `swiglu` / `none` | Grouped-query attention with grape positions. | — |
| `hysparse2` (hysparse2) | `hysparse2` / `rope` / `prenorm` / `swiglu` / `none` | hysparse2 attention mechanism ablation. | — |
| `inkling_rel` (inkling rel) | `inkling_rel` / `nope` / `prenorm` / `swiglu` / `none` | Query-dependent learned relative positional attention. | — |
| `lfm2_conv` (lfm2 conv) | `lfm2_conv` / `rope` / `prenorm` / `swiglu` / `none` | lfm2_conv attention mechanism ablation. | — |
| `multimax` (multimax) | `multimax` / `rope` / `prenorm` / `swiglu` / `none` | multimax attention mechanism ablation. | — |
| `rope2d_gqa` (rope2d gqa) | `gqa` / `rope_2d` / `prenorm` / `swiglu` / `none` | Grouped-query attention with rope_2d positions. | — |
| `row_l2_attn` (row l2 attn) | `row_l2_attn` / `rope` / `prenorm` / `swiglu` / `none` | row_l2_attn attention mechanism ablation. | — |
| `swa` (swa) | `swa` / `rope` / `prenorm` / `swiglu` / `none` | swa attention mechanism ablation. | — |
| `wall_attn` (wall attn) | `wall_attn` / `rope` / `prenorm` / `swiglu` / `none` | wall_attn attention mechanism ablation. | — |
| `xsa` (xsa) | `gqa` / `rope` / `prenorm` / `swiglu` / `none` | Remove the self-value projection in FP32. | — |
