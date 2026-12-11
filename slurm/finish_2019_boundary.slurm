#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 00:20:00
#SBATCH -J tva_boundary_final
#SBATCH -o logs/tva_boundary_final-%j.out
#SBATCH -e logs/tva_boundary_final-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/lux_env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/refine-final-mpl-${SLURM_JOB_ID}
SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
OUTPUT=artifacts/inference/$SPLIT/cascade_2019_428352
PREVIOUS=artifacts/inference/$SPLIT/cascade_2019_428282
STEP=(srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u)
for stage in 1 2; do
    if [[ -f "$OUTPUT/stage${stage}_metrics.json" ]]; then continue; fi
    if [[ "$stage" == 1 ]]; then
        RESOLUTION=005deg
        COMPARISON=(--rainfall-boundary-width 10 --temperature-tolerance 5e-5)
    else
        RESOLUTION=001deg
        COMPARISON=(--rainfall-boundary-width 55 --allow-temperature-changes)
    fi
    "${STEP[@]}" -m scripts.evaluate_inference \
        --predictions "$OUTPUT/predicted_${RESOLUTION}.nc" \
        --data-dir "daymet/prepared/$SPLIT/stage$stage" --output "$OUTPUT/stage${stage}_metrics.json" \
        --compare-predictions "$PREVIOUS/predicted_${RESOLUTION}.nc" \
        --rainfall-absolute-tolerance 1e-4 --rainfall-relative-tolerance 5e-5 "${COMPARISON[@]}"
done
"${STEP[@]}" -m scripts.plot_annual_inference \
    --predictions "$OUTPUT/predicted_001deg.nc" \
    --reference-root /lustre/orion/proj-shared/cli138/dr6/Daymet1km/daymet_TVA_latlon \
    --output-dir "$OUTPUT/annual_statistics"
