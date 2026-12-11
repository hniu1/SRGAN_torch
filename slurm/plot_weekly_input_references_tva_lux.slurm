#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -J tva_weekly_products
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 00:20:00
#SBATCH -o logs/tva_weekly_products-%j.out
#SBATCH -e logs/tva_weekly_products-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/lux_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 SLURM_EXPORT_ENV=ALL
export MPLCONFIGDIR=/tmp/tva-weekly-products-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/tva-weekly-products-cache-${SLURM_JOB_ID}
RUN=artifacts/inference/tva_train1982_2016_val2017_2018_test2019_2019/cascade_2019_selected_weeks_437486
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u \
    -m scripts.plot_weekly_input_references_tva --run-dir "$RUN" \
    --output-dir "$RUN/weekly_input_reference_tva_masked"
