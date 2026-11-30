---
title: Claim a T3 Scaling Cell
description: Workflow for preregistering and contributing an audited T3 scaling cell result.
---

1. Open the **`Claim a T3 Scaling Cell`** issue form (`.github/ISSUE_TEMPLATE/scaling_cell.yml`) naming an open `cell_id` from `configs/scaling/t3.json`.
2. Pin dataset shards (`lmhub/data/pipeline.py` disjoint splits) and site configuration (`site.local.json`).
3. Run distributed training via `launch/train_ddp.sh` or `launch/train_fsdp2.sh` under `--mode formal`.
4. Verify the run directory with `python3 -m lmhub audit-run <run_dir>` and submit an immutable PR with the sanitized audit and result JSON (`python3 -m lmhub check-public`).
