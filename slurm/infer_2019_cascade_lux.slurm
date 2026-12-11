#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -J tva_2019_cascade
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 04:00:00
#SBATCH -o logs/tva_2019_cascade-%j.out
#SBATCH -e logs/tva_2019_cascade-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/lux_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export SLURM_EXPORT_ENV=ALL
export MIOPEN_USER_DB_PATH=/tmp/refine-cascade-${USER}-${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH"

SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
DATA=daymet/prepared/$SPLIT
RUNS=artifacts/runs/$SPLIT
SOURCE=/lustre/orion/proj-shared/cli138/dr6/Daymet1km/daymet_TVA_latlon
OUTPUT=${MV_OUTPUT_DIR:-artifacts/inference/$SPLIT/cascade_2019_${SLURM_JOB_ID}}
mkdir -p "$OUTPUT"
PYTHON=$CONDA_PREFIX/bin/python
STEP=(srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$PYTHON" -u)

"${STEP[@]}" -c 'import torch; assert torch.cuda.is_available(), "GPU required"; print("GPU:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__, flush=True)'
echo "2019 cascade inference, FP32; outputs: $OUTPUT"
# No --amp: preserve the precision used to validate the precipitation adapter.
"${STEP[@]}" pipeline_04_infer.py \
    --data-dir "$DATA/stage1" --checkpoint "$RUNS/stage1_lux_391896/best.pt" \
    --input "tmin=$SOURCE/025deg/tmin/daymet_TVA_tmin_2019_025deg.nc" \
    --input "tmax=$SOURCE/025deg/tmax/daymet_TVA_tmax_2019_025deg.nc" \
    --input "prcp=$SOURCE/025deg/prcp/daymet_TVA_prcp_2019_025deg.nc" \
    --output "$OUTPUT/predicted_005deg.nc" --batch-size 1 --enforce-temperature-order

"${STEP[@]}" pipeline_04_infer.py \
    --data-dir "$DATA/stage2" --checkpoint "$RUNS/stage2_precip_full_406381/best.pt" \
    --input "tmin=$OUTPUT/predicted_005deg.nc" \
    --input "tmax=$OUTPUT/predicted_005deg.nc" \
    --input "prcp=$OUTPUT/predicted_005deg.nc" \
    --output "$OUTPUT/predicted_001deg.nc" --batch-size 1 --enforce-temperature-order

for stage in 1 2; do
    if [[ "$stage" == 1 ]]; then RESOLUTION=005deg; else RESOLUTION=001deg; fi
    COMPARISON=()
    if [[ -n "${MV_COMPARE_DIR:-}" ]]; then
        COMPARISON=(--compare-predictions "$MV_COMPARE_DIR/predicted_${RESOLUTION}.nc")
        if [[ "$stage" == 1 ]]; then
            COMPARISON+=(--rainfall-boundary-width 10 --temperature-tolerance 5e-5)
        else
            # Ten corrected 5km pixels, 5x upsampling, and five pixels of
            # interpolation/adapter context. Joint temperature heads see the
            # corrected upstream rainfall input too.
            COMPARISON+=(--rainfall-boundary-width 55 --allow-temperature-changes)
        fi
        COMPARISON+=(--rainfall-absolute-tolerance 1e-4 --rainfall-relative-tolerance 5e-5)
    fi
    "${STEP[@]}" -m scripts.evaluate_inference \
        --data-dir "$DATA/stage$stage" --predictions "$OUTPUT/predicted_${RESOLUTION}.nc" \
        --output "$OUTPUT/stage${stage}_metrics.json" "${COMPARISON[@]}"
done
if [[ "${MV_PLOT_ANNUAL:-0}" == 1 ]]; then
    export MPLCONFIGDIR=/tmp/refine-cascade-mpl-${SLURM_JOB_ID}
    "${STEP[@]}" -m scripts.plot_annual_inference \
        --predictions "$OUTPUT/predicted_001deg.nc" --reference-root "$SOURCE" \
        --output-dir "$OUTPUT/annual_statistics"
fi
echo "Finished 2019 cascade and reference comparisons at $(date -Is)"
