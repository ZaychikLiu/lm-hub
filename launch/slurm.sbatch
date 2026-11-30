#!/usr/bin/env bash
#SBATCH --job-name=lmhub-fsdp2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=lmhub-%j.log
# Submit from repository root: sbatch launch/slurm.sbatch training.py [args...]
# Override both --gpus-per-node and NPROC_PER_NODE for multi-GPU nodes.
set -euo pipefail
if [[ $# -eq 0 ]]; then
  echo 'Pass an FSDP2-aware training entrypoint to sbatch.' >&2
  exit 2
fi
export NNODES="${SLURM_NNODES:-1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
export MASTER_ADDR
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="${MASTER_PORT:-29500}"
srun bash -c 'export NODE_RANK="$SLURM_PROCID"; exec bash launch/train_fsdp2.sh "$@"' _ "$@"
