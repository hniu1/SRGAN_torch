#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 00:20:00
#SBATCH -J tva_2019_seasons
#SBATCH -o logs/tva_2019_seasons-%j.out
#SBATCH -e logs/tva_2019_seasons-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/lux_env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/refine-seasons-mpl-${SLURM_JOB_ID}
OUTPUT=artifacts/inference/tva_train1982_2016_val2017_2018_test2019_2019/cascade_2019_428352
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u \
    -m scripts.plot_seasonal_inference --predictions "$OUTPUT/predicted_001deg.nc" \
    --reference-root /lustre/orion/proj-shared/cli138/dr6/Daymet1km/daymet_TVA_latlon \
    --output-dir "$OUTPUT/seasonal_statistics"
