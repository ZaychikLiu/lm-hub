#!/usr/bin/env bash
# Pass a training Python file (or -m module) that calls apply_fsdp2 before
# creating its optimizer. This launcher does not convert serial scripts to FSDP.
set -euo pipefail
if [[ $# -eq 0 ]]; then
  echo 'Usage: launch/train_fsdp2.sh training.py [args...] (or -m module [args...])' >&2
  exit 2
fi
exec torchrun \
  --nnodes="${NNODES:-1}" \
  --nproc-per-node="${NPROC_PER_NODE:-1}" \
  --node-rank="${NODE_RANK:-0}" \
  --master-addr="${MASTER_ADDR:-127.0.0.1}" \
  --master-port="${MASTER_PORT:-29500}" \
  "$@"
