# Roofline, KV Wall & Parallelism

Architectural improvements at fixed training FLOPs frequently invert under real serving and distributed training hardware constraints. `lmhub/systems/` models four production bottlenecks explicitly:

## 1. Context KV Wall (`kv_cache.py`)

Compares memory consumption across 12 attention, sparse, compressed, recurrent, and hybrid architectures up to `1024K` tokens, exposing where MHA/GQA hits HBM limits while MLA, YOCO, SWA, GDN, and 3:1 Hybrids stay memory-feasible.

## 2. Prefill & Decode Crossover (`serving.py`)

Models hardware-specific arithmetic intensity and bandwidth across **H100 SXM**, **B200 SXM**, **H20 96GB**, and **Apple M4 Max** to locate exact sequence lengths where linear recurrent prefill becomes faster than dense attention prefill.

## 3. Roofline, Speculative Decoding & P/D Disaggregation

- Sweeps 120 `(hardware, architecture)` pairs (10 hardware targets × 12 architectures at default BF16 precision, plus precision sweeps on demand via CLI) highlighting compute-bound vs memory-bandwidth-bound decode and GQA tensor-core utilization limits.
- Quantifies **MoE expert-union inflation** under multi-step batched speculative decoding.
- Evaluates chunked prefill, KV-cache prefix hits, and Prefill/Decode disaggregated multi-turn serving latency.

## 4. 3D+ Parallelism Planner (`parallelism.py`)

Models weight, gradient, AdamW/Muon optimizer state, activation checkpointing, and FSDP transient buffers alongside TP/PP/EP/CP/FSDP communication latency and estimated Model FLOPs Utilization (MFU).

```bash
python3 -m lmhub roofline --hw h100_sxm --arch gqa --seq-len 8192
python3 -m lmhub parallelism --params-total 671 --params-active 37 --n-gpus 64
```
