#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -J s2_prcp_full
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 12:00:00
#SBATCH -o logs/stage2_precip_train-%j.out
#SBATCH -e logs/stage2_precip_train-%j.err

set -euo pipefail
BASE_DIR=${MV_BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$BASE_DIR"
source scripts/lux_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export SLURM_EXPORT_ENV=ALL
export MIOPEN_USER_DB_PATH=/tmp/refine-prcp-train-${USER}-${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH"

SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
DATA_DIR=${MV_DATA_DIR:-${BASE_DIR}/daymet/prepared/${SPLIT}/stage2}
SOURCE=${MV_INIT_MODEL:-${BASE_DIR}/artifacts/runs/${SPLIT}/stage2_precip_adapter_406370/best.pt}
RUN_DIR=${MV_RUN_DIR:-${BASE_DIR}/artifacts/runs/${SPLIT}/stage2_precip_full_${SLURM_JOB_ID}}
test -f "$DATA_DIR/manifest.json"
test -f "$SOURCE"
if [[ -e "$RUN_DIR" ]]; then
    echo "Run directory already exists: $RUN_DIR" >&2
    exit 1
fi

echo "Full-data Stage 2 precipitation-only training on $(hostname) at $(date -Is)"
echo "Data: $DATA_DIR"
echo "Initialization: $SOURCE"
echo "Run: $RUN_DIR"
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u -c '
import torch
assert torch.cuda.is_available(), "GPU required"
assert torch.version.hip is not None, "ROCm required"
assert "gfx950" in torch._C._cuda_getArchFlags(), "gfx950 support required"
print("GPU:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__, flush=True)
'
# FP32 matches the recovered adapter's training and validation precision.
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u pipeline_02_train.py \
    --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" --init-model "$SOURCE" \
    --precipitation-adapter --adapter-only \
    --epochs 30 --early-stop-patience 5 --warmup-epochs 2 \
    --batch-size 16 --num-workers 2 \
    --patches-per-day 8 --validation-patches-per-day 4 \
    --core-size 8 --halo 2 \
    --embed-dim 96 --num-groups 6 --blocks-per-group 6 \
    --num-heads 6 --window-size 8 \
    --learning-rate 5e-4 --gradient-clip 1.0 \
    --precipitation-conservation-weight 0.05 --seed 42
echo "Finished at $(date -Is)"
