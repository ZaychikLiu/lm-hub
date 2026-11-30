---
title: Protocol Versions
description: Registered protocol specifications (T0 micro through T3 scaling) and SHA-256 fingerprinting.
---

Protocol contracts are defined in `lmhub/protocol/spec.py`. Each `Protocol` dataclass binds to a deterministic SHA-256 `protocol_fingerprint`.

## Registered Specifications

| Protocol ID | Tier / Intent | Seq Len | Vocab | Global Batch Tokens | Optimizer | LR Schedule | Current Status |
|---|---|---:|---:|---:|---|---|---|
| `local-micro-v1` | `T0` local & Gym micro validation | 64 | 256 | 256 | `adamw` | `constant` | Active (CPU / Gym) |
| `lab-mps-v1` | `T1` workstation dev exploration | 512 | 4,096 | 32,768 | `muon_hybrid` | `cosine` | Dev recipe (`train.py`) |
| `scaling-ladder-v1` | `T0` synthetic multi-width check | 256 | 1,024 | 8,192 | `muon_hybrid` | `cosine` | Active diagnostic |
| `longctx-32k-v1` | `T2` long-context recall spec | 32,768 | 32,768 | 262,144 | `muon_hybrid` | `cosine` | Requires CUDA + shard data |
| `formal-50b-v1` | `T2` full-scale comparison budget | 2,048 | 32,768 | 1,048,576 | `muon_hybrid` | `wsd` | Open / cluster compute |
| `nextt-reference-50b-v1` | Reference 49.152B-token alignment | 2,048 | 32,768 | 1,048,576 | `muon_hybrid` | `wsd` | Reference alignment spec |
| `nextt-scale-2k-v1` | **`T3`** `10²⁰`-FLOPs 2K scaling ladder | 2,048 | 32,768 | 524,288 | `muon_hybrid` | `wsd` | 16 open cells (`configs/scaling/t3.json`) |

## Cumulative Weight-Decay Exposure

LM Hub tracks effective weight decay across schedule steps via `cumulative_decay_exposure(lrs, weight_decay)`, guaranteeing that comparisons across learning rates and warmup shapes log actual parameter shrinkage exposure alongside `weight_decay`.
