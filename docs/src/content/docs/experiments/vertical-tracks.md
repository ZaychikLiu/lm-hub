---
title: Vertical Tracks (DLM · RLVR · Post-Training · Inference)
description: Deterministic micro probes for diffusion language models, RLVR parity stability, PEFT/merging, and decoding.
---

Beyond causal pretraining comparisons, `lmhub` ships focused diagnostic modules examining training objectives, post-training methods, and inference schemes.

## Diffusion Language Models (`lmhub/dlm/diffusion.py`)

`run_dlm_vs_ar_multiepoch(...)` compares autoregressive next-token cross-entropy, masked diffusion (`mdm`), and block-diffusion losses across repeated data epochs, illustrating data-constrained implicit regularization and causal-vs-bidirectional tradeoffs.

```bash
python3 -m lmhub dlm-demo --fast
```

## RLVR Train–Infer Parity (`lmhub/rl/{algorithms,trainer}.py`)

Supports **10 verifiable-reward policy optimization formulations**: `grpo`, `dapo`, `reinforce_pp`, `rloo`, `maxrl`, `gspo`, `cispo`, `sapo`, `reinforce_zero`, and `vimco`, plus token-level Importance Sampling (`TIS`), mismatch noise injection (`--mismatch-noise`), `opo_length_weighted_baseline`, and `length_penalty_reward`.

```bash
python3 -m lmhub rl-demo --algorithm grpo --mismatch-noise 0.6
```

## Post-Training & Inference Utilities

- **Post-Training (`lmhub/posttrain/peft_distill_merge.py`)**: low-rank & orthogonal PEFT (`LoRA`, `NoRA`, `PISSA`, `OFT`), on-policy distillation (`OPD`), and WSM checkpoint merging.
- **Inference (`lmhub/inference/decoding.py`)**: speculative verification, Jacobi parallel decoding, and tree-based verification helpers wired cleanly into `python3 -m lmhub generate`.
