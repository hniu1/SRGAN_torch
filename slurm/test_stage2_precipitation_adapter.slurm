#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -J s2_prcp_adapter
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 00:15:00
#SBATCH -o logs/stage2_precip_adapter-%j.out
#SBATCH -e logs/stage2_precip_adapter-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/lux_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export MIOPEN_USER_DB_PATH=/tmp/refine-prcp-adapter-${USER}-${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH"
SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u -m scripts.test_stage2_precipitation_adapter \
    --checkpoint "artifacts/runs/$SPLIT/stage2_lux_395028/best.pt" \
    --data-dir "daymet/prepared/$SPLIT/stage2" \
    --output-dir "artifacts/diagnostics/stage2_precip_adapter_${SLURM_JOB_ID}"
