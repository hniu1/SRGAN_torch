#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -J tva_expand_2019
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 02:00:00
#SBATCH -o logs/tva_expand_2019-%j.out
#SBATCH -e logs/tva_expand_2019-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/lux_env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export MPLCONFIGDIR=/tmp/tva-expand-mpl-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/tva-expand-cache-${SLURM_JOB_ID}
export SLURM_EXPORT_ENV=ALL
OUTPUT=artifacts/inference/tva_train1982_2016_val2017_2018_test2019_2019/expanded_inputs_2019_${SLURM_JOB_ID}
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u scripts/prepare_expanded_tva_2019.py --output "$OUTPUT"
