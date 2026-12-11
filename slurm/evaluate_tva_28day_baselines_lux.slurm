#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -J tva_28d_baseline
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 00:30:00
#SBATCH -o logs/tva_28day_baselines-%j.out
#SBATCH -e logs/tva_28day_baselines-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/lux_env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 SLURM_EXPORT_ENV=ALL
export MIOPEN_USER_DB_PATH=/tmp/tva-baseline-${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
export MPLCONFIGDIR=/tmp/tva-baseline-mpl-${SLURM_JOB_ID}
mkdir -p "$MIOPEN_USER_DB_PATH"
SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
RUN=artifacts/inference/$SPLIT/cascade_2019_selected_weeks_437486
EXPANDED=artifacts/inference/$SPLIT/expanded_inputs_2019_437476
OUTPUT=$RUN/baseline_evaluation_28days_${SLURM_JOB_ID}
mkdir "$OUTPUT"
BOUNDARY=artifacts/tva_shape/tva_power_service_area.geojson
CHECKPOINT=artifacts/runs/$SPLIT/stage2_precip_full_406381/best.pt
STEP=(srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u)
sha256sum "$CHECKPOINT" scripts/evaluate_tva_28day_baselines.py pipeline_04_infer_expanded.py scripts/expanded_tva_static.py > "$OUTPUT/checkpoint_and_code_sha256.txt"
"${STEP[@]}" -m scripts.evaluate_tva_28day_baselines --run "$RUN" --expanded "$EXPANDED" --output "$OUTPUT" --boundary "$BOUNDARY" --prepare-inputs
"${STEP[@]}" pipeline_04_infer_expanded.py --data-dir "daymet/prepared/$SPLIT/stage2" \
 --expanded-static-dir "$EXPANDED/inference_static/stage2" --checkpoint "$CHECKPOINT" \
 --input "tmin=$OUTPUT/real005_inputs/tmin.nc" --input "tmax=$OUTPUT/real005_inputs/tmax.nc" --input "prcp=$OUTPUT/real005_inputs/prcp.nc" \
 --output "$OUTPUT/stage2_real005.nc" --enforce-temperature-order
"${STEP[@]}" -m scripts.evaluate_tva_28day_baselines --run "$RUN" --expanded "$EXPANDED" --output "$OUTPUT" --boundary "$BOUNDARY"
sha256sum -c "$OUTPUT/checkpoint_and_code_sha256.txt"
echo "COMPLETE: $OUTPUT"
