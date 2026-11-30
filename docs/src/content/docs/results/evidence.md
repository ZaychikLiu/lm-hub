---
title: Evidence & Audit Ledger
description: Immutable preflight cost proofs, post-run audits (lmhub-run-audit-v1), and HMAC-signed Gym receipts.
---

LM Hub persists verifiable audit records under `evidence/` alongside published run summaries in `results/`:

- **`evidence/costs/`**: `FakeTensorMode` FLOPs proofs for baseline anchors and candidate architectures (`unknown_ops: {}`).
- **`evidence/audits/`**: outputs of `python3 -m lmhub audit-run` checking monotonic training steps, cumulative FLOPs variance (`<= 2%`), config/protocol hashes, and host-path sanitization.
- **`results/arena/`**: disclosure cards matching `lmhub-arena-card-v1`.

Verify all committed ledger files at any time:

```bash
python3 -m lmhub export-run --check
python3 -m lmhub check-public
```
