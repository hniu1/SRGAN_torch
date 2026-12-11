#!/bin/bash
# Stage-1 (25 km -> 5 km) rainfall-only REFINE experiments.
# Both read tmin/tmax/prcp, predict prcp only, and use the detail-oriented
# rainfall loss (Huber beta 0.1, gradient weight 0.3).
#   Task 1 "fresh_norm": trained from scratch with decoder GroupNorm and a
#       small random decoder-output init (std 0.01). Both are needed to
#       avoid the zero-detail stall seen in jobs 391896 (25 epochs) and 447742.
#   Task 2 "warm": every layer, including the trained prcp head, warm-started
#       from the original three-variable Stage 1 model (stage1_lux_391896),
#       then fine-tuned at a lower LR. Its initial validation is the incumbent.
# Rerunning the same array resumes each run from last.pt (24 h wall limit);
# a COMPLETE marker prevents training past early stopping.
#SBATCH -A geo172
#SBATCH -J s1_prcp
#SBATCH -o logs/s1_prcp-%A_%a.out
#SBATCH -e logs/s1_prcp-%A_%a.err
#SBATCH -p batch
#SBATCH --array=1-2
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 24:00:00

set -euo pipefail

BASE_DIR=${MV_BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
DATA_DIR=${BASE_DIR}/daymet/prepared/${SPLIT}/stage1
SOURCE=${BASE_DIR}/artifacts/runs/${SPLIT}/stage1_lux_391896/best.pt
TAG=${MV_TAG:?Set MV_TAG to a fixed name shared by resubmissions}
case "${SLURM_ARRAY_TASK_ID:?Submit as an array}" in
    1) NAME=fresh_norm
       INIT=()
       EXTRA=(--decoder-norm --decoder-output-init-std 0.01
              --epochs 100 --learning-rate 2e-4 --warmup-epochs 5 --early-stop-patience 20) ;;
    2) NAME=warm
       INIT=(--init-from-model "$SOURCE")
       EXTRA=(--epochs 40 --learning-rate 5e-5 --warmup-epochs 1 --early-stop-patience 10) ;;
    *) echo "Invalid task: $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
RUN_DIR=${BASE_DIR}/artifacts/runs/${SPLIT}/stage1_prcp_${NAME}_${TAG}

cd "$BASE_DIR"
source scripts/lux_env.sh
PYTHON=${REFINE_PYTHON:-${CONDA_PREFIX}/bin/python}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export SLURM_EXPORT_ENV=ALL
export MIOPEN_USER_DB_PATH=/tmp/refine-lux-miopen-${USER}-${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH" "${BASE_DIR}/logs"

if [[ -f "$RUN_DIR/COMPLETE" ]]; then
    echo "Already complete: $RUN_DIR"; exit 0
fi
if [[ -f "$RUN_DIR/last.pt" ]]; then
    INIT=(--resume "$RUN_DIR/last.pt")
elif [[ -e "$RUN_DIR" ]]; then
    echo "Run directory exists without last.pt: $RUN_DIR" >&2; exit 1
fi

echo "Stage-1 rainfall experiment $NAME on $(hostname) at $(date -Is)"
echo "Run: $RUN_DIR  Init: ${INIT[*]:-fresh}  Extra: ${EXTRA[*]}"
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$PYTHON" -u pipeline_02_train.py \
    --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" \
    "${INIT[@]}" \
    --variables tmin tmax prcp --output-variables prcp \
    --variable-dropout 0 \
    --temperature-order-weight 0 \
    --precipitation-huber-beta 0.1 --gradient-weight 0.3 \
    --batch-size 4 --num-workers 8 \
    --patches-per-day 8 --validation-patches-per-day 4 \
    --core-size 8 --halo 2 \
    --embed-dim 96 --num-groups 6 --blocks-per-group 6 \
    --num-heads 6 --window-size 8 \
    --gradient-clip 1.0 --amp "${EXTRA[@]}"
touch "$RUN_DIR/COMPLETE"
echo "Finished $NAME at $(date -Is)"
