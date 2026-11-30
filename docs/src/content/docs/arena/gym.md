---
title: Signed Research Gym
description: MCP/HTTP experimentation server, isolated plugin validation, SQLite FLOPs accounting, and HMAC receipts.
---

`lmhub/gym/` exposes a local JSON-RPC / MCP and HTTP server (`GymController`) enabling autonomous research agents to inspect presets, audit costs, calibrate FLOPs, run bounded sandboxed candidate trials, and sign evidence receipts.

## Exposed Tools

| Tool | Role |
|---|---|
| `list_methods` | Enumerate built-in presets and discovered `LMHUB_METHOD_PATHS` plugins |
| `audit_candidate` | Run fail-closed `FakeTensorMode` FLOPs accounting |
| `calibrate_candidate` | Match FFN/MoE width to `dense_gqa` within `<= 1%` across supported optimizers |
| `submit_candidate_run` | Reserve FLOPs, validate config + optional isolated plugin package via deterministic child sandbox steps + `dev_bpb` check, sign receipt, and settle budget |
| `get_budget` | Inspect `total_flops`, `reserved_flops`, `spent_flops`, `available_flops`, and remaining runs |
| `list_runs` | List recorded candidate runs filtered by status and limit |
| `compare_against_noise_floor` | Compare candidate run scores against a baseline noise floor with configurable z-threshold |
| `verify_evidence` | Authenticate `lmhub-gym-evidence-v1` payloads via HMAC-SHA256 |

```bash
python3 -m lmhub gym-demo
```

Gym trials are bounded local validation runs. A signed receipt authenticates the recorded evidence; it does not establish T3 completion or measured accelerator performance.
