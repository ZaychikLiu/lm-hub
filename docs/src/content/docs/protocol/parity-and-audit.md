---
title: Parity, Fingerprinting & Audits
description: FP32 chunkwise/recurrent equivalence, per-method source fingerprinting, and post-run cumulative auditing.
---

## Train–Inference Numerical Parity (`lmhub/optim/parity.py`)

Linear and fast-weight sequence mixers implement both parallel **chunkwise** and step-by-step **recurrent** forward paths. Every benchmarked linear architecture must pass:

1. **`chunk_vs_recurrent` parity**: FP32 max absolute difference **`< 1e-4`** on identical tokens and seeds.
2. **`batch_invariance` check**: Batched evaluation logits match per-sample sliced execution within tolerance.
3. **Low-precision stress simulation**: Quantifies `bf16` / `mxfp8` / `fp4` rounding and accumulation drift cleanly via `precision.py`.

```bash
python3 -m lmhub parity --preset stable_gdn2
```

## Source & Config Fingerprinting (`lmhub/protocol/fingerprint.py`)

- `LMConfig.fingerprint`: deterministic 16-char / 64-char SHA-256 of canonical JSON parameters.
- `method_source_fingerprint(config)`: execution-traced SHA-256 (`sys.settrace`) over the Python modules touched during FakeTensor tracing (including plugin directories under `lmhub/methods/<name>/`), isolating per-method proofs so unrelated edits do not invalidate untouched presets.

## Post-Run Audit & Public Hygiene Gates

- **`lmhub audit-run <run_dir>`**: verifies step monotonicity, token totals, cumulative amortized FLOPs within `<= 2%` of proof, and software/config hashes.
- **`lmhub export-run <run_dir>` / `--check`**: creates immutable run records under `results/runs/` and validates every committed ledger JSON.
- **`lmhub check-public`**: scans tracked repository files for leaked user-home paths, hostnames, credentials, or private terms.
