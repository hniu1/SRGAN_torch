#!/bin/bash
# Stage-2 (5 km -> 1 km) rainfall-only REFINE experiments, replacing the
# 12k-parameter direct adapter with a full model dedicated to rainfall.
# Both read tmin/tmax/prcp (true 5 km Daymet), predict prcp only, and use:
#   - 32-cell cores with 4-cell halos: 200 km of 5 km context (was 60 km);
#   - decoder GroupNorm + output init std 0.004 (avoids the zero-detail stall;
#     scaled from Stage 1's 0.01 to the ~2.4x smaller Stage-2 residual);
#   - rainfall Huber beta 0.02 (Stage-2 wet-pixel |residual|: median 0.007,
#     90th percentile 0.067 normalized) and gradient weight 0.3;
#   - 12 fixed validation patches per day (3x4 grid, ~47% of the domain; the
#     original 4 patches covered a single 8-cell band).
#   Task 1 "fresh":  everything from scratch.
#   Task 2 "bbwarm": encoder initialized from stage2_lux_395028 (upsampling and
#                    the rainfall decoder start fresh).
# Rerunning the same array resumes each run from last.pt (24 h wall limit);
# a COMPLETE marker prevents training past early stopping.
#SBATCH -A geo172
#SBATCH -J s2_prcp
#SBATCH -o logs/s2_prcp-%A_%a.out
#SBATCH -e logs/s2_prcp-%A_%a.err
#SBATCH -p batch
#SBATCH --array=1-2
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 24:00:00

set -euo pipefail

BASE_DIR=${MV_BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
DATA_DIR=${BASE_DIR}/daymet/prepared/${SPLIT}/stage2
SOURCE=${BASE_DIR}/artifacts/runs/${SPLIT}/stage2_lux_395028/best.pt
TAG=${MV_TAG:?Set MV_TAG to a fixed name shared by resubmissions}
case "${SLURM_ARRAY_TASK_ID:?Submit as an array}" in
    1) NAME=fresh;  INIT=() ;;
    2) NAME=bbwarm; INIT=(--init-backbone "$SOURCE") ;;
    *) echo "Invalid task: $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
RUN_DIR=${BASE_DIR}/artifacts/runs/${SPLIT}/stage2_prcp_${NAME}_${TAG}

cd "$BASE_DIR"
source scripts/lux_env.sh
PYTHON=${REFINE_PYTHON:-${CONDA_PREFIX}/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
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

echo "Stage-2 rainfall experiment $NAME on $(hostname) at $(date -Is)"
echo "Run: $RUN_DIR  Init: ${INIT[*]:-fresh}"
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$PYTHON" -u pipeline_02_train.py \
    --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" \
    "${INIT[@]}" \
    --variables tmin tmax prcp --output-variables prcp \
    --variable-dropout 0 \
    --temperature-order-weight 0 \
    --decoder-norm --decoder-output-init-std 0.004 \
    --precipitation-huber-beta 0.02 --gradient-weight 0.3 \
    --batch-size 8 --num-workers 12 \
    --patches-per-day 2 --validation-patches-per-day 12 \
    --core-size 32 --halo 4 \
    --embed-dim 96 --num-groups 6 --blocks-per-group 6 \
    --num-heads 6 --window-size 8 \
    --epochs 60 --learning-rate 2e-4 --warmup-epochs 3 --early-stop-patience 12 \
    --gradient-clip 1.0 --amp
touch "$RUN_DIR/COMPLETE"
echo "Finished $NAME at $(date -Is)"
