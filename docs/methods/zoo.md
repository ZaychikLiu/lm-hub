# Model Zoo (129 Presets Across 10 Families)

LM Hub registers **129 validated configurations** in JSON under `configs/` and `lmhub/models/registry.py`, spanning ten top-level architectural families and twelve research domains.

![Five-axis architecture composition](../../assets/five_axis_architecture.svg)

## Family Summary

| Family | Representative Presets | Core Architectural Idea |
|---|---|---|
| `baseline` | `dense_gqa`, `dense_mha`, `dense_full`, `mha_no_ve` | Standard causal Transformer baselines with GQA/MHA and residual streams |
| `linear` | `deltanet`, `gdn`, `gdn2`, `stable_gdn2`, `kda`, `gla`, `gsa`, `retnet`, `hgrn2`, `mamba2`, `mamba3`, `rwkv7`, `titans`, `ttt_linear`, `ttt_mlp`, `lact`, `comba` | Fixed-size recurrent / fast-weight state updates with $O(1)$ decode memory |
| `sparse` | `dsa`, `nsa`, `moba`, `qsa`, `seer`, `cobs_sparse` | Dynamic block/token selection reducing attention compute on long contexts |
| `hybrid` | `gdn_hybrid`, `kda_hybrid`, `hybrid_gdn_full_3_1`, `hybrid_kda_mla_3_1`, `t3_hybrid_kda_dsa_moe` | Interleaved recurrent layers + global attention recovery layers (e.g., 3:1 or 7:1) |
| `kv_friendly` | `mla`, `mla_nope`, `mla_qknorm`, `gva`, `yoco`, `yoco_pp`, `mova`, `kv_mirror` | Low-rank KV compression, cross-layer KV sharing, and absorbed decode |
| `looped` | `loop_prc`, `loop_ouro`, `loop_urm`, `loop_huginn`, `loop_deeploop`, `loop_ut_act`, `loop_circle`, `loop_plt`, `loop_discoloop`, `loop_mor` | Weight sharing across repeated depth passes and early-exit halting |
| `residual` | `attnres`, `model_carving`, `model_carving_attnres`, `block_attnres`, `attnres_canon_abcd`, `attnres_full_canon_abcd`, `hc`, `mhc`, `msar`, `simplehc`, `mhar` | Cross-layer depth mixing, Sinkhorn doubly-stochastic streams, and residual highways |
| `moe` | `moe_aux_free`, `latent_moe`, `moe_quantile`, `moe_mqb`, `moe_hash`, `moe_shared_pool`, `moe_zero_top_p` | Conditional FFN computation with bias, quantile, or batch-level balancing |
| `memory` | `engram_gqa`, `ple_stem_gqa`, `xgram_gqa`, `pkm_gqa`, `cartridge_gqa`, `memory_attn_gqa` | Decoupled parametric n-gram and associative lookup tables |
| `others` | `drope_gqa`, `grape_gqa`, `rope2d_gqa`, `fox`, `swa`, `diff_attn_v2_gqa`, `xsa`, `gated_attention`, `inkling_rel` | Positional encodings, forgetting gates, differential/exclusive attention, and convolutions |

Every preset exposes a machine-verifiable `config_fingerprint`, audited FLOPs/token, total/active/effective parameters, and a concise `design_caveat` highlighting real engineering trade-offs.
