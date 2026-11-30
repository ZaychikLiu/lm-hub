---
title: Data & Evaluation
description: Synthetic multitask/MQAR/induction benchmarks, shard-isolated data pipelines, BPB accounting, and checkpoint evaluation.
---

LM Hub separates fast deterministic micro diagnostics (`T0`) from local shard-based training and downstream checkpoint evaluation.

## Deterministic T0 Multitask Probes (`lmhub/experiments/runner.py`)

`make_multitask_dataset(...)` generates deterministic sequences mixing three sub-tasks in one stream so perplexity can never hide retrieval collapse:

- **Background Markov/Autoregressive tokens**: tests base next-token compression (`val_loss` and `val_bpb = val_loss / log(2)`).
- **MQAR (Multi-Query Associative Recall)**: plants key-value pairs early in context and queries a random subset at tail positions.
- **Induction Head Copying**: plants a random 4-token motif mid-sequence and tests exact continuation upon motif repetition.

Held-out validation rows are sampled from disjoint draws so keys/motifs cannot be memorized across splits.

## Shard-Isolated Training Data (`lmhub/data/pipeline.py`)

When running `lmhub train --dataset shards --data-dir <dir>`:

- Expected subdirectories: `train/`, `dev/`, and `heldout_val/` containing `.txt`, `.jsonl`, `.bin`, or `.parquet` shards.
- `SplitManager` verifies disjointness by canonical file paths, inodes, and cached SHA-256 content digests—refusing accidental split overlap.
- `ShardDataset` tracks document cursors and residual token buffers via `state_dict()` / `load_state_dict()`, enabling deterministic checkpoint resumption.

## Checkpoint Evaluation CLI (`lmhub/evaluate.py`)

```bash
python3 -m lmhub eval --checkpoint runs/example/checkpoints/step-60 --probes
```

Computes validation loss, exact bits-per-byte (`BPB`), and optional `MQAR`, `Induction`, and `NC¹` state-tracking accuracy, emitting sanitized JSON metrics.
