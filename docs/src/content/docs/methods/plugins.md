---
title: Drop-In Method Plugins
description: Author isolated method.json manifests and module-hook PyTorch extensions under lmhub/methods/ without modifying core files (16 built-in plugins in v0.8).
---

Plugins allow adding new sequence mixers, FFNs, residual blocks, full models, or training stage schedules without editing shared `lmhub/models/lm.py` or `lmhub/models/config.py`.

## Plugin Manifest Schema (`method.json`)

Every plugin lives in its own subdirectory (`lmhub/methods/<name>/` or any external directory in `LMHUB_METHOD_PATHS`):

```json
{
  "name": "my_method",
  "family": "others",
  "title": "My Custom Method",
  "description": "Short 1-sentence technical summary.",
  "options": { "output_gate": "headwise", "width": 32 },
  "debug_options": { "width": 32 },
  "config_fields": { "width": "d_model" },
  "layer_multiple": 1
}
```

## Module Hooks (`lmhub/models/plugins.py`)

Expose any combination of the module hooks in `__init__.py` (note: LM Hub uses explicit module hooks rather than a monolithic base class):

| Hook Name | Signature / Type | Purpose |
|---|---|---|
| `config_overrides` | `dict[str, Any]` | Static `LMConfig` field overrides |
| `mixer` | `(config, layer_idx) -> nn.Module` | Replace or wrap block sequence mixer |
| `ffn` | `(config, layer_idx) -> nn.Module` | Replace feed-forward / MoE block |
| `block` | `(block, config, layer_idx) -> nn.Module` | Replace entire transformer block |
| `model` | `ModularLM` subclass | Build full custom model shell |
| `init` | `(model) -> None` | Post-build weight initialization / `_lmhub_role` parameter tagging |
| `stages` | `(config) -> list[dict]` | Multi-stage schedule metadata surfaced to cost auditing & `audit-run` |
| `frozen` | `list[str]` | Parameter patterns set to `requires_grad_(False)` |
| `check` | `(config) -> None` | Custom configuration check |

## Minimal Working Example

```python
from lmhub.models.mixers.attention import StandardAttentionMixer

def mixer(config, layer_idx):
    return StandardAttentionMixer(config, layer_idx, mixer_type="gqa", pe_type=config.pe)

def init(model):
    for p in model.parameters():
        if p.ndim == 1:
            setattr(p, "_lmhub_role", "gate_1d")
```

Validate all discovered plugins cleanly against the contract:

```bash
python3 -m lmhub plugins --audit
```
