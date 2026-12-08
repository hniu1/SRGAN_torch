#!/bin/bash
# Rainfall-only fine-tune of the long-record Stage 2 (0.25 deg -> 1/24 deg).
# Inputs are the long-record Stage-1 predictions (tmin, tmax, prcp; 1980-2019
# training, 2020-2021 validation), as in the cascade; the target is Daymet prcp.
# Both tasks warm-start every shared tensor plus the prcp decoder from
# long_record_40y_v1/stage2/run/best.pt (--init-from-model) and predict prcp
# only; temperature keeps coming from that existing three-output model.
# Changes common to both tasks (TVA lessons):
#   - rainfall-only network: no temperature heads, variable dropout 0;
#   - core 16 + halo 4 (24x24 LR context, no zero padding inside the 8x8
#     attention windows; was core 8 + halo 2 = 12x12);
#   - 60 fixed validation patches per day (5 rows x 12 columns spanning the
#     domain; the original 4 patches sat in a single edge band);
#   - one L40S per task (two-GPU NCCL hung on riker-gpu7); 1 random patch per
#     training day, batch 8, LR 1e-4, 1 warmup epoch, <= 15 epochs, patience 4.
#   Task 1 "loss":    rainfall Huber beta 0.08 (wet |residual| on Stage-1
#                     input: median 0.052, p90 0.235 normalized), rainfall
#                     gradient weight 0.3.
#   Task 2 "control": original loss (beta 1.0, gradient weight 0.1), to
#                     separate the loss change from the other changes.
# The starting model's validation score is the incumbent best.pt. Resubmitting
# with the same MV_TAG resumes from last.pt; a COMPLETE marker stops reruns.
#SBATCH -A cli138
#SBATCH -J s2_ft_prcp
#SBATCH -o logs/s2_ft_prcp-%A_%a.out
#SBATCH -e logs/s2_ft_prcp-%A_%a.err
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
DATA_DIR=${WORK}/stage2/data
SOURCE=${WORK}/stage2/run/best.pt
TAG=${MV_TAG:?Set MV_TAG to a fixed name shared by resubmissions}
case "${SLURM_ARRAY_TASK_ID:?Submit as an array}" in
    1) NAME=loss;    LOSS=(--precipitation-huber-beta 0.08 --precipitation-gradient-weight 0.3) ;;
    2) NAME=control; LOSS=() ;;
    *) echo "Invalid task: $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
RUN_DIR=${WORK}/stage2_ft_prcp_${NAME}_${TAG}
PYTHON=${REFINE_PYTHON:-/lustre/orion/proj-shared/cli138/7hn/triton/Triton_Lite_Ornl/.venv_native3h/bin/python}

cd "$BASE_DIR"
export PYTHONPATH=$BASE_DIR
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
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
    INIT=(--init-from-model "$SOURCE")
fi

echo "Stage-2 rainfall fine-tune $NAME on $(hostname) at $(date -Is); run $RUN_DIR; init ${INIT[*]}"
srun --ntasks=1 --cpu-bind=none "$PYTHON" -u pipeline_02_train.py \
    --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" \
    "${INIT[@]}" \
    --variables tmin tmax prcp --output-variables prcp \
    "${LOSS[@]}" \
    --variable-dropout 0 --drop-path 0.1 --temperature-order-weight 0 \
    --core-size 16 --halo 4 \
    --patches-per-day 1 --validation-patches-per-day 60 \
    --batch-size 8 --num-workers 15 \
    --embed-dim 96 --num-groups 6 --blocks-per-group 6 --num-heads 6 --window-size 8 \
    --epochs 15 --learning-rate 1e-4 --warmup-epochs 1 --early-stop-patience 4 \
    --gradient-clip 1.0 --amp
touch "$RUN_DIR/COMPLETE"
echo "Finished $NAME at $(date -Is)"
