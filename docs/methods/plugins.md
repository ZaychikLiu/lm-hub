# Drop-in Method Plugins

In addition to parameterized JSON presets under `configs/`, LM Hub supports standalone self-contained plugins under `lmhub/methods/<name>/` discovered lazily via `method.json` manifests (`lmhub/models/plugins.py`).

## Registered Reference Plugins (8)

| Plugin | Directory | Family & Hook Highlights |
|---|---|---|
| `attnres_canon_abcd` | `lmhub/methods/attnres_canon_abcd/` | `residual`: Blockwise attention residual mixing (`blocks=4`) with causal Canon short convolutions |
| `attnres_full_canon_abcd` | `lmhub/methods/attnres_full_canon_abcd/` | `residual`: Full unblocked cross-depth attention residual with causal 4-point Canon convolutions |
| `gated_attention` | `lmhub/methods/gated_attention/` | `others`: Elementwise input-dependent output gating over self-attention |
| `gated_attention_headwise` | `lmhub/methods/gated_attention_headwise/` | `others`: Per-head scalar gating suppressing outlier attention sinks |
| `inkling_rel` | `lmhub/methods/inkling_rel/` | `others`: Relative/value-embedding attention normalization modification |
| `msar` | `lmhub/methods/msar/` | `residual`: Multi-scale attention residuals mixing across depth strata |
| `simplehc` | `lmhub/methods/simplehc/` | `residual`: Simplified Hyper-Connections balancing stream capacity cleanly |
| `xsa` | `lmhub/methods/xsa/` | `others`: Exclusive Self-Attention orthogonally subtracting value self-components |

## Authoring a New Plugin

1. Create `lmhub/methods/<your_plugin>/method.json` specifying `name`, `family`, `title`, and hook exports (`mixer`, `ffn`, `block`, `model`, `init`, `stages`, `check`, `config_overrides`, `frozen`).
2. Implement the declared Python hook module(s) returning `(output, loss, extras)` for mixers or `(output, loss)` for FFN blocks.
3. Validate contracts and cost accounting with:

```bash
python3 -m lmhub plugins --audit
python3 -m lmhub audit --preset <your_plugin>
```
