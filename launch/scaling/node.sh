#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/scaling/t3_moe_relu2.json}"
OUTPUT_DIR="${2:-runs/scaling_run}"
SITE_CONFIG="${LMHUB_SITE_CONFIG:-}"

NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
MICRO_BATCH="${MICRO_BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SPEEDUPS="${LMHUB_SPEEDUPS:-exact}"

SITE_ARGS=()
if [[ -n "$SITE_CONFIG" ]]; then
  SITE_ARGS=(--site-config "$SITE_CONFIG")
fi

exec torchrun \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  --nproc_per_node="$GPUS_PER_NODE" \
  -m lmhub train \
  --config "$CONFIG_PATH" \
  ${SITE_ARGS[@]+"${SITE_ARGS[@]}"} \
  --output "$OUTPUT_DIR" \
  --backend fsdp2 \
  --mode formal \
  --resume auto \
  --batch-size "$MICRO_BATCH" \
  --grad-accum "$GRAD_ACCUM" \
  --speedups "$SPEEDUPS" \
  --bf16
