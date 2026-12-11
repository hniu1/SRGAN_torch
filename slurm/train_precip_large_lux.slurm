#!/bin/bash
# Rainfall-only REFINE with ~600 km training patches (full domain height),
# context sizes that are multiples of the 8-cell attention window (no padding).
# All runs: tmin/tmax/prcp inputs, prcp output, decoder GroupNorm + small
# random output init (stall fix), no variable dropout, bf16 AMP.
#   Task 1 "s1_large_fresh":  Stage 1, core 16 + halo 4 (24x24 LR, 600 km),
#                             from scratch.
#   Task 2 "s1_large_bbwarm": as task 1, encoder from stage1_lux_391896.
#   Task 3 "s2_large_bbwarm": Stage 2, core 96 + halo 12 (120x120 LR, 600x600
#                             HR), encoder from stage2_lux_395028.
# Six fixed validation patches per day cover the whole domain in both stages.
# Rerunning the same array resumes each run from last.pt (24 h wall limit);
# a COMPLETE marker prevents training past early stopping.
#SBATCH -A geo172
#SBATCH -J prcp_large
#SBATCH -o logs/prcp_large-%A_%a.out
#SBATCH -e logs/prcp_large-%A_%a.err
#SBATCH -p batch
#SBATCH --array=1-3
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 24:00:00

set -euo pipefail

BASE_DIR=${MV_BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
RUNS=${BASE_DIR}/artifacts/runs/${SPLIT}
TAG=${MV_TAG:?Set MV_TAG to a fixed name shared by resubmissions}
STAGE1=(--core-size 16 --halo 4 --patches-per-day 4 --validation-patches-per-day 6
        --batch-size 8 --decoder-output-init-std 0.01
        --precipitation-huber-beta 0.1 --epochs 100 --early-stop-patience 15)
STAGE2=(--core-size 96 --halo 12 --patches-per-day 1 --validation-patches-per-day 6
        --batch-size 4 --decoder-output-init-std 0.004
        --precipitation-huber-beta 0.02 --epochs 60 --early-stop-patience 12)
case "${SLURM_ARRAY_TASK_ID:?Submit as an array}" in
    1) NAME=stage1_prcp_large_fresh;  STAGE=1; INIT=(); SETTINGS=("${STAGE1[@]}") ;;
    2) NAME=stage1_prcp_large_bbwarm; STAGE=1
       INIT=(--init-backbone "$RUNS/stage1_lux_391896/best.pt"); SETTINGS=("${STAGE1[@]}") ;;
    3) NAME=stage2_prcp_large_bbwarm; STAGE=2
       INIT=(--init-backbone "$RUNS/stage2_lux_395028/best.pt"); SETTINGS=("${STAGE2[@]}") ;;
    *) echo "Invalid task: $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
DATA_DIR=${BASE_DIR}/daymet/prepared/${SPLIT}/stage${STAGE}
RUN_DIR=${RUNS}/${NAME}_${TAG}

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

echo "Large-patch rainfall experiment $NAME on $(hostname) at $(date -Is)"
echo "Run: $RUN_DIR  Init: ${INIT[*]:-fresh}  Settings: ${SETTINGS[*]}"
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$PYTHON" -u pipeline_02_train.py \
    --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" \
    "${INIT[@]}" \
    --variables tmin tmax prcp --output-variables prcp \
    --variable-dropout 0 \
    --temperature-order-weight 0 \
    --decoder-norm --gradient-weight 0.3 \
    --num-workers 12 \
    --embed-dim 96 --num-groups 6 --blocks-per-group 6 \
    --num-heads 6 --window-size 8 \
    --learning-rate 2e-4 --warmup-epochs 3 \
    --gradient-clip 1.0 --amp "${SETTINGS[@]}"
touch "$RUN_DIR/COMPLETE"
echo "Finished $NAME at $(date -Is)"
