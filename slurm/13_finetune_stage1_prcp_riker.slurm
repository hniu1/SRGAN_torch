#!/bin/bash
# Fine-tune the long-record Stage 1 (1 deg -> 0.25 deg, 1980-2019) for rainfall
# detail. Both tasks start from long_record_40y_v1/stage1/run/best.pt, keep the
# combined tmin/tmax/prcp model and its architecture, and change only training:
#   - 32 fixed validation patches per day (4x8 grid, 99% of the domain; the
#     original 8 patches covered the top and bottom edge rows only, 28%);
#   - one L40S per task (two-GPU NCCL hung at its first collective on riker-gpu7);
#   - fine-tune schedule: LR 5e-5, 1 warmup epoch, at most 12 epochs,
#     patience 4; 4 random patches per training day.
#   Task 1 "loss":    rainfall Huber beta 0.1 (wet |residual| median 0.082,
#                     p90 0.33 normalized) and rainfall gradient weight 0.3;
#                     temperature terms unchanged.
#   Task 2 "control": original loss (beta 1.0, gradient weight 0.1), to separate
#                     the loss change from the extra fine-tuning itself.
# The starting model's validation score is the incumbent best.pt, so a run that
# never improves keeps it. Resubmitting the same MV_TAG resumes from last.pt.
#SBATCH -A cli138
#SBATCH -J s1_ft_prcp
#SBATCH -o logs/s1_ft_prcp-%A_%a.out
#SBATCH -e logs/s1_ft_prcp-%A_%a.err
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
WORK=${BASE_DIR}/artifacts/long_record_40y_v1
DATA_DIR=${WORK}/stage1/data
SOURCE=${WORK}/stage1/run/best.pt
TAG=${MV_TAG:?Set MV_TAG to a fixed name shared by resubmissions}
case "${SLURM_ARRAY_TASK_ID:?Submit as an array}" in
    1) NAME=loss;    LOSS=(--precipitation-huber-beta 0.1 --precipitation-gradient-weight 0.3) ;;
    2) NAME=control; LOSS=() ;;
    *) echo "Invalid task: $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
RUN_DIR=${WORK}/stage1_ft_prcp_${NAME}_${TAG}
PYTHON=${REFINE_PYTHON:-/lustre/orion/proj-shared/cli138/7hn/triton/Triton_Lite_Ornl/.venv_native3h/bin/python}

cd "$BASE_DIR"
export PYTHONPATH=$BASE_DIR
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export SLURM_EXPORT_ENV=ALL
mkdir -p "${BASE_DIR}/logs"

if [[ -f "$RUN_DIR/COMPLETE" ]]; then
    echo "Already complete: $RUN_DIR"; exit 0
fi
if [[ -f "$RUN_DIR/last.pt" ]]; then
    INIT=(--resume "$RUN_DIR/last.pt")
elif [[ -e "$RUN_DIR" ]]; then
    echo "Run directory exists without last.pt: $RUN_DIR" >&2; exit 1
else
    INIT=(--init-model "$SOURCE")
fi

echo "Stage-1 fine-tune $NAME on $(hostname) at $(date -Is); run $RUN_DIR; init ${INIT[*]}"
srun --ntasks=1 --cpu-bind=none "$PYTHON" -u pipeline_02_train.py \
    --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" \
    "${INIT[@]}" \
    "${LOSS[@]}" \
    --core-size 16 --halo 4 \
    --patches-per-day 4 --validation-patches-per-day 32 \
    --batch-size 16 --num-workers 12 \
    --embed-dim 96 --num-groups 6 --blocks-per-group 6 --num-heads 6 --window-size 8 \
    --variable-dropout 0.1 --drop-path 0.1 \
    --epochs 12 --learning-rate 5e-5 --warmup-epochs 1 --early-stop-patience 4 \
    --gradient-clip 1.0 --amp
touch "$RUN_DIR/COMPLETE"
echo "Finished $NAME at $(date -Is)"
