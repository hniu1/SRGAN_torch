#!/bin/bash
#SBATCH -A geo172
#SBATCH -p batch
#SBATCH -J tva_28days_2019
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 01:00:00
#SBATCH -o logs/tva_selected_weeks_2019-%j.out
#SBATCH -e logs/tva_selected_weeks_2019-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/lux_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export SLURM_EXPORT_ENV=ALL
export MIOPEN_USER_DB_PATH=/tmp/refine-weeks-${USER}-${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
export MPLCONFIGDIR=/tmp/refine-weeks-mpl-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/refine-weeks-cache-${SLURM_JOB_ID}
mkdir -p "$MIOPEN_USER_DB_PATH"
SPLIT=tva_train1982_2016_val2017_2018_test2019_2019
EXPANDED=artifacts/inference/$SPLIT/expanded_inputs_2019_437476
OUTPUT=artifacts/inference/$SPLIT/cascade_2019_selected_weeks_${SLURM_JOB_ID}
SOURCE=$OUTPUT/selected_inputs
DATA=daymet/prepared/$SPLIT
RUNS=artifacts/runs/$SPLIT
BOUNDARY=artifacts/tva_shape/tva_power_service_area.geojson
mkdir "$OUTPUT"
STEP=(srun --ntasks=1 --gpus-per-task=1 --cpu-bind=none "$CONDA_PREFIX/bin/python" -u)
"${STEP[@]}" -c 'import torch; assert torch.cuda.is_available(); print("GPU:",torch.cuda.get_device_name(0),"PyTorch:",torch.__version__,"Precision: FP32",flush=True)'
sha256sum "$RUNS/stage1_lux_391896/best.pt" "$RUNS/stage2_precip_full_406381/best.pt" pipeline_04_infer_expanded.py scripts/expanded_tva_static.py > "$OUTPUT/checkpoint_and_code_sha256.txt"
"${STEP[@]}" -m scripts.prepare_tva_selected_weeks --source "$EXPANDED" --output "$SOURCE"
"${STEP[@]}" pipeline_04_infer_expanded.py --data-dir "$DATA/stage1" \
 --expanded-static-dir "$EXPANDED/inference_static/stage1" --checkpoint "$RUNS/stage1_lux_391896/best.pt" \
 --input "tmin=$SOURCE/025deg/tmin/daymet_TVA_tmin_2019_025deg.nc" \
 --input "tmax=$SOURCE/025deg/tmax/daymet_TVA_tmax_2019_025deg.nc" \
 --input "prcp=$SOURCE/025deg/prcp/daymet_TVA_prcp_2019_025deg.nc" \
 --output "$OUTPUT/predicted_005deg.nc" --enforce-temperature-order
"${STEP[@]}" pipeline_04_infer_expanded.py --data-dir "$DATA/stage2" \
 --expanded-static-dir "$EXPANDED/inference_static/stage2" --checkpoint "$RUNS/stage2_precip_full_406381/best.pt" \
 --input "tmin=$OUTPUT/predicted_005deg.nc" --input "tmax=$OUTPUT/predicted_005deg.nc" --input "prcp=$OUTPUT/predicted_005deg.nc" \
 --output "$OUTPUT/predicted_001deg.nc" --enforce-temperature-order
"${STEP[@]}" -m scripts.validate_selected_week_predictions --predictions "$OUTPUT/predicted_001deg.nc" \
 --reference-root "$SOURCE" --boundary "$BOUNDARY"
"${STEP[@]}" -m scripts.plot_selected_week_inference --predictions "$OUTPUT/predicted_001deg.nc" \
 --reference-root "$SOURCE" --output-dir "$OUTPUT/weekly_statistics" --tva-boundary "$BOUNDARY"
sha256sum -c "$OUTPUT/checkpoint_and_code_sha256.txt"
echo "COMPLETE: $OUTPUT"
