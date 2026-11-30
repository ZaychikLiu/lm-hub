---
title: Compute Calibration & Audits
description: Exact FakeTensor __torch_dispatch__ FLOPs accounting, 19-optimizer cost keys, and FFN calibration rules.
---

LM Hub accounts FLOPs mechanically from PyTorch ATen operations executed inside `FakeTensorMode` (`lmhub/protocol/compute.py`), allocating zero real device memory during auditing.

## Audited Operator Accounting (`CostLedger`)

| Operator Category | Forward + Backward Formula | Notes |
|---|---|---|
| Matrix Multiplies (`mm`, `addmm`, `bmm`, `matmul`) | Exact $2 M N K$ per gemm × (`1` fwd + `2` bwd) | Captures all Q/K/V/O, FFN, latent, and routing projections |
| Scaled Dot-Product Attention (SDPA) | Causal triangular edge count $4 \cdot B \cdot H \cdot \frac{S(S+1)}{2} \cdot (d_k + d_v)$ (fwd+bwd scaling) | Respects packed `cu_seqlens` segment boundaries |
| Depthwise / Short Convolutions (`conv1d`) | $2 \cdot B \cdot C_{out} \cdot L_{out} \cdot \frac{C_{in}}{groups} \cdot K$ per pass | Includes Q/K/V short convs and `ConvSwiGLU` FFN convs |
| Matrix Factorizations (`linalg_solve_triangular`, `cholesky`, `lu`, `matrix_exp`, `svd`, `qr`) | Polynomial $O(n^3)$ operation counts | Covers chunkwise `(I + L)^{-1}` solves & Householder orthogonalization |
| Elementwise Activations & Norms | Exact tensor element multipliers | `silu`, `gelu`, `tanh`, `pow`, `rsqrt`, `softmax`, `log_softmax`, scatter/gather |
| Optimizer Step (`OPTIMIZER_COST_KEYS`) | Parameter-tensor elementwise & Newton-Schulz matrix cost across all 19 registered optimizers | Covers AdamW, Cautious AdamW, Adam-atan2, Lion, Schedule-Free, Muon/NorMuon/Hyperball/SSO/SOAP/Dion/MARS/GaLore hybrids, Scion, PolarAdamW |

**Fail-closed guarantee:** Any unrecognized floating-point ATen operator increments `unknown_ops` and raises `ValueError` during benchmark export (`export_data.py`) or ledger admission (`audit_run.py`).

## CLI Usage

```bash
python3 -m lmhub audit --preset model_carving_attnres --seq-len 128
python3 -m lmhub calibrate --preset moe_aux_free --anchor dense_gqa --tol 0.01
```
