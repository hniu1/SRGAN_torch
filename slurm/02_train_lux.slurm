#!/bin/bash
#SBATCH -A geo172
#SBATCH -J tva_train_lux
#SBATCH -o logs/tva_train_lux-%A_%a.out
#SBATCH -e logs/tva_train_lux-%A_%a.err
#SBATCH -p batch
#SBATCH --array=1-2
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 24:00:00

set -euo pipefail

BASE_DIR=${MV_BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
STAGE=${MV_STAGE:-${SLURM_ARRAY_TASK_ID:?Set MV_STAGE or submit as an array}}
case "$STAGE" in
    1|2) ;;
    *) echo "Invalid stage: $STAGE" >&2; exit 1 ;;
esac
SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
DATA_DIR=${MV_DATA_DIR:-${BASE_DIR}/daymet/prepared/${SPLIT}/stage${STAGE}}
RUN_DIR=${MV_RUN_DIR:-${BASE_DIR}/artifacts/runs/${SPLIT}/stage${STAGE}_lux_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}}
LEARNING_RATE=${MV_LEARNING_RATE:-2e-4}

cd "$BASE_DIR"
source scripts/lux_env.sh
PYTHON=${REFINE_PYTHON:-${CONDA_PREFIX}/bin/python}
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export SLURM_EXPORT_ENV=ALL
export MIOPEN_USER_DB_PATH=/tmp/refine-lux-miopen-${USER}-${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH" "${BASE_DIR}/logs"

test -f "$DATA_DIR/manifest.json"
RESUME_ARGS=()
if [[ -n "${MV_RESUME:-}" ]]; then
    test -f "$MV_RESUME"
    RESUME_ARGS=(--resume "$MV_RESUME")
elif [[ -e "$RUN_DIR" ]]; then
    echo "Run directory exists; select a new MV_RUN_DIR or set MV_RESUME: $RUN_DIR" >&2
    exit 1
fi

echo "Training TVA stage $STAGE on $(hostname) at $(date -Is)"
echo "Data: $DATA_DIR"
echo "Run: $RUN_DIR"
echo "Learning rate: $LEARNING_RATE"
# Lux allocates 16 CPUs per GPU; avoid srun's default one-CPU task binding.
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$PYTHON" -u -c '
import sys, torch
assert torch.cuda.is_available(), "GPU required"
assert torch.version.hip is not None, "ROCm PyTorch required"
assert "gfx950" in torch._C._cuda_getArchFlags(), "gfx950 support required"
assert torch.cuda.is_bf16_supported(), "bfloat16 required for --amp"
print("Python:", sys.executable)
print("PyTorch:", torch.__version__, "HIP:", torch.version.hip)
print("GPU:", torch.cuda.get_device_name(0))
'
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$PYTHON" -u pipeline_02_train.py \
    --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" \
    "${RESUME_ARGS[@]}" \
    --epochs 100 --batch-size 4 --num-workers 2 \
    --patches-per-day 8 --validation-patches-per-day 4 \
    --core-size 8 --halo 2 \
    --embed-dim 96 --num-groups 6 --blocks-per-group 6 \
    --num-heads 6 --window-size 8 \
    --learning-rate "$LEARNING_RATE" --warmup-epochs 5 --gradient-clip 1.0 --amp
echo "Finished TVA stage $STAGE training at $(date -Is)"
