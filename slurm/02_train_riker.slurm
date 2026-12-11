#!/bin/bash
#SBATCH -A cli138
#SBATCH -J tva_train
#SBATCH -o logs/tva_train_riker-%A_%a.out
#SBATCH -e logs/tva_train_riker-%A_%a.err
#SBATCH -p gpu
#SBATCH --array=1-2
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=375104M
#SBATCH -t 12:00:00

set -euo pipefail

BASE_DIR=${MV_BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
STAGE=${MV_STAGE:-${SLURM_ARRAY_TASK_ID:?Set MV_STAGE or submit as an array}}
case "$STAGE" in
    1|2) ;;
    *) echo "Invalid stage: $STAGE" >&2; exit 1 ;;
esac
SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
DATA_DIR=${MV_DATA_DIR:-${BASE_DIR}/daymet/prepared/${SPLIT}/stage${STAGE}}
RUN_DIR=${MV_RUN_DIR:-${BASE_DIR}/artifacts/runs/${SPLIT}/stage${STAGE}_riker_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}}
PYTHON=${REFINE_PYTHON:-/lustre/orion/proj-shared/cli138/7hn/triton/Triton_Lite_Ornl/.venv_native3h/bin/python}
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export SLURM_EXPORT_ENV=ALL
cd "$BASE_DIR"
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
"$PYTHON" -u -c 'import sys, torch; assert torch.cuda.is_available(), "CUDA GPU required"; print("Python:", sys.executable); print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda); print("GPU:", torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported(), "bfloat16 required for --amp"'
srun "$PYTHON" -u pipeline_02_train.py \
    --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" \
    "${RESUME_ARGS[@]}" \
    --epochs 100 --batch-size 4 --num-workers 2 \
    --patches-per-day 8 --validation-patches-per-day 4 \
    --core-size 8 --halo 2 \
    --embed-dim 96 --num-groups 6 --blocks-per-group 6 \
    --num-heads 6 --window-size 8 \
    --learning-rate 2e-4 --warmup-epochs 5 --gradient-clip 1.0 --amp
echo "Finished TVA stage $STAGE training at $(date -Is)"
