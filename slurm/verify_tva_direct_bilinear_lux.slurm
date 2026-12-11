#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -J tva_verify_interp
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 00:10:00
#SBATCH -o logs/tva_verify_interp-%j.out
#SBATCH -e logs/tva_verify_interp-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/lux_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 SLURM_EXPORT_ENV=ALL
export MPLCONFIGDIR=/tmp/tva-verify-interp-${SLURM_JOB_ID}
RUN=artifacts/inference/tva_train1982_2016_val2017_2018_test2019_2019/cascade_2019_selected_weeks_437486
srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u -m scripts.verify_tva_direct_bilinear \
 --run "$RUN" --evaluation "$RUN/baseline_evaluation_28days_437539" \
 --boundary artifacts/tva_shape/tva_power_service_area.geojson
