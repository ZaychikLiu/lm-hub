# Core Model Library (`lmhub/models/`)

`lmhub/models/` implements the composable 5-axis `ModularLM` architecture shell (`LMConfig`), reference sequence mixers, residual highways, FFN/MoE routing strategies, looped recurrence schedules, parametric memory augmentations, and drop-in `method.json` plugins.

## Structure

- `config.py`: Canonical frozen `LMConfig` dataclass and deterministic SHA-256 `fingerprint` builder.
- `lm.py`: `TransformerBlock` and `ModularLM` executing `execution_plan()` (including looped recurrence, `Model Carving` sublayer gates, `TBPTL` truncated unrolling, optional `cu_seqlens` packed block-diagonal masking, and telemetry capture).
- `mixers/`:
  - `attention.py`: Causal MHA/GQA/MQA/MLA/GVA/SWA/FoX/YOCO/DiffAttnV2/XSA/HeadwiseGate/LearnableSink (`F.scaled_dot_product_attention` fast path on standard attention, eager fallback when custom score modifiers are active).
  - `linear.py`: Unified causal linear/fast-weight/SSM/Delta-rule reference mixers (`deltanet`, `gdn`, `gdn2`, `stable_gdn2`, `kda`, `gla`, `retnet`, `rwkv7`, `hgrn2`, `mamba2`, `mamba3`, `ttt_*`, `titans`, `lact`, `comba`, `mesanet`, `path`, `cyfa`, `kla`, `eda`, `lightning`, `mlstm`) with exact FP32 chunkwise-vs-recurrent parity checks.
  - `sparse.py`: Structural sparse selection mechanisms (`dsa`, `nsa`, `moba`, `qsa`, `seer`, `cobs`, `indexcache`, `hysparse2`).
- `macro/`:
  - `residual.py`: `PreNorm`, `PeriNorm`, `AttnRes`, `Block AttnRes`, `HC`, `mHC`, `mHC-lite`, `go-mHC`, `xHC`, `MHAR`, `MSAR`, `SimpleHC`, `Canon-A/B/C/D`, `Smear`, and `Backout`.
  - `moe.py`: `DenseFFN` (`swiglu`, `conv_swiglu`, `relu2`), MoE routing (`aux_free`, `quantile`, `causal_mqb`, `hash`, `zero_top_p`, `shared_pool`, `latent_moe`).
  - `looped.py` & `memory.py`: `PRC`, `Ouro`, `DeepLoop`, `UT-ACT`, `Circle`, `Fixed Recursive` / `URM`, `DEQ`, plus `Engram`, `PLE`, `XGram`, `PKM`, `Cartridge`, `MemoryAttn`.
- `registry.py` & `plugins.py`: Canonical preset descriptors (`PRESETS`, `PRESET_META`) and manifest-driven plugin loader (`HOOKS`).

## Version 0.3 Architecture Extensions

`mixers/hybrid.py` dispatches Hymba and tensor-product attention alongside the existing mixer families. DeltaFormer has a reference recurrence in `mixers/linear.py`; tensor-product attention is implemented in `mixers/attention.py`. `macro/residual.py` supplies DenseFormer depth mixing and LAuReL residual transforms, while `macro/moe.py` includes ReLU routing. Presets remain compositions of the five axes and orthogonal depth, memory and precision controls.

The supported top-level FFN values are `swiglu`, `conv_swiglu`, `relu2`, `moe`, and `latent_moe`. Router selection belongs to `moe_balance`, separately from the FFN type. Check `config.py` for accepted configuration values and `registry.py` for the current preset inventory.

Reference implementations and deterministic diagnostics establish local behavior. They do not establish large-scale pretraining quality or measured accelerator throughput.
