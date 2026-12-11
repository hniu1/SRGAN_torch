#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 00:20:00
#SBATCH -J tva_prcp_detail
#SBATCH -o logs/tva_prcp_detail-%j.out
#SBATCH -e logs/tva_prcp_detail-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/lux_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 SLURM_EXPORT_ENV=ALL
export MPLCONFIGDIR=/tmp/tva-prcp-detail-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/tva-prcp-detail-cache-${SLURM_JOB_ID}
RUN=artifacts/inference/tva_train1982_2016_val2017_2018_test2019_2019/cascade_2019_428352
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u \
    -m scripts.diagnose_precipitation_smoothing --run-dir "$RUN" \
    --output-dir "artifacts/diagnostics/precipitation_smoothing_${SLURM_JOB_ID}"
