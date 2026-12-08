#!/bin/bash
set -euo pipefail
SNAPSHOT="${SLURM_SUBMIT_DIR}/artifacts/long_record_40y_v1/stage2_snapshot"
source "${SNAPSHOT}/frontier_env.sh"
export OMP_NUM_THREADS=6
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=3444
export NCCL_SOCKET_IFNAME=hsn0
export GLOO_SOCKET_IFNAME=hsn0
export NCCL_IB_DISABLE=1
export MIOPEN_USER_DB_PATH=/tmp/long40-stage2-${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH"
if [[ "$1" == predict ]]; then
    srun python -u "${SNAPSHOT}/continue_long_record.py" "$1"
else
    python -u "${SNAPSHOT}/continue_long_record.py" "$1"
fi
