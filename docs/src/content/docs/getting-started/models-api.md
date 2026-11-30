---
title: Models Python API
description: Instantiate presets, composable 5-axis LMConfig objects, ModularLM shells, and parameter role groups.
---

Every architecture in LM Hub binds to a frozen, SHA-256-fingerprinted `LMConfig` (`lmhub/models/config.py`) executed inside the unified `ModularLM` shell (`lmhub/models/lm.py`).

## Loading a Registered Preset

```python
from lmhub.models.registry import get_preset, build_model, list_presets

print(len(list_presets()))
cfg = get_preset("hybrid_kda_mla_3_1", d_model=256, n_layers=8)
print(cfg.fingerprint)
model = build_model(cfg)
```

## Composing Custom 5-Axis Architectures

```python
from lmhub.models.config import LMConfig
from lmhub.models.lm import ModularLM

cfg = LMConfig(
    d_model=128,
    n_layers=4,
    n_heads=4,
    n_kv_heads=2,
    head_dim=32,
    d_ff=352,
    mixer="stable_gdn2",
    pe="nope",
    residual="block_attnres",
    norm="rmsnorm",
    ffn="conv_swiglu",
    carving_gates=True,
    loop_mode="fixed_recursive",
    loop_repeats=4,
    loop_truncate_bptt=2,
)
model = ModularLM(cfg)
```

## Parameter Groups by Optimizer Role

`model.parameter_groups_by_role()` separates tensors into `embedding`, `lm_head`, `matrix_muon` (2D hidden projections), `router`, `norm_1d`, `gate_1d`, and `memory_no_wd` so matrix optimizers (`Muon`, `NorMuon`, `Hyperball`) apply strictly to 2D hidden maps while 1D norms/gates/routers stay on `AdamW` with role-appropriate weight decay.

## Packed-Sequence Inputs (`cu_seqlens`)

`ModularLM.forward(input_ids, targets=..., cu_seqlens=...)` propagates block-diagonal causal masking across packed documents to isolate attention, short convolutions, recurrent state resets, and external memory lookups per sequence segment.
