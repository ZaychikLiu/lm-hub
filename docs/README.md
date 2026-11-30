# LM Hub Documentation

LM Hub is an open, modular framework and compute-matched observatory for comparing sequence mixers, positional encodings, residual highways, normalization strategies, sparse MoE routing, looped recurrence, optimizers, scaling laws, and serving ceilings under one shared protocol.

## Documentation Map

| Section | Guide | What It Covers |
|---|---|---|
| **Getting Started** | [Quick Start](getting-started/quick-start.md) | Installation, pytest checks, CLI inspection, and observatory export |
| **Protocol** | [Protocol Overview](protocol/overview.md) | IsoFLOP admission rules, baselines, and benchmark fairness guarantees |
| **Protocol** | [Compute Calibration & Audits](protocol/compute.md) | Exact FLOPs hooks, 1%/2% admission tolerances, and parameter accounting |
| **Methods** | [Model Zoo (125 Presets)](methods/zoo.md) | Complete taxonomy across 10 architecture families and 12 domains |
| **Methods** | [Drop-in Plugins](methods/plugins.md) | `PLUGIN_CLASS` contract and the 8 reference plugins |
| **Experiments** | [Controlled Ablations (10 Suites)](experiments/ablations.md) | Triple-aligned ablation matrices including `AttnRes 2x2x2` |
| **Experiments** | [Verification Labs (20 Labs)](experiments/verification-labs.md) | Controlled hypothesis tests across numerics, optimizers, MoE, DLM & RLVR |
| **Systems** | [Roofline, KV Wall & Parallelism](systems/roofline-and-parallelism.md) | Prefill/decode crossovers, HBM ceilings, speculative decoding & 3D+ sharding |
| **Guides** | [Engineering Playbook (28 Rules)](guides/engineering-playbook.md) | Seven design principles and 28 verified stability/systems rules |
| **Arena** | [Signed Research Gym](arena/gym.md) | Budget-enforced autonomous agent experiments with HMAC receipts |

## Key Visuals

- [System Overview Banner](../assets/banner.svg)
- [Five-Axis Modular Diagram](../assets/five_axis_architecture.svg)
- [Sequence Mixer Taxonomy](../assets/mixer_taxonomy.svg)
- [Residual Highways & Optimizers](../assets/residual_and_optim.svg)
