#!/bin/bash
#SBATCH -A cli138
#SBATCH -J tva_prepare
#SBATCH -o logs/tva_prepare_riker-%A_%a.out
#SBATCH -e logs/tva_prepare_riker-%A_%a.err
#SBATCH -p batch
#SBATCH --array=1-2
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 02:00:00

set -euo pipefail

BASE_DIR=${MV_BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
STAGE=${MV_STAGE:-${SLURM_ARRAY_TASK_ID:?Set MV_STAGE or submit as an array}}
SOURCE_ROOT=${MV_SOURCE_ROOT:-/lustre/orion/proj-shared/cli138/dr6/Daymet1km/daymet_TVA_latlon}
PYTHON=${REFINE_PYTHON:-/lustre/orion/proj-shared/cli138/7hn/envs/torch_rocm/bin/python}
TRAIN_START=${MV_TRAIN_START:-1982}
TRAIN_END=${MV_TRAIN_END:-2017}
VAL_START=${MV_VAL_START:-2017}
VAL_END=${MV_VAL_END:-2019}
TEST_START=${MV_TEST_START:-2019}
TEST_END=${MV_TEST_END:-2020}
PREPARED_ROOT=${MV_PREPARED_ROOT:-${BASE_DIR}/daymet/prepared/tva_train${TRAIN_START}_$((TRAIN_END - 1))_val${VAL_START}_$((VAL_END - 1))_test${TEST_START}_$((TEST_END - 1))}
case "$STAGE" in
    1) LR=025deg; HR=005deg ;;
    2) LR=005deg; HR=001deg ;;
    *) echo "Invalid stage: $STAGE" >&2; exit 1 ;;
esac
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
cd "$BASE_DIR"
echo "Preparing TVA stage $STAGE on $(hostname) at $(date -Is)"
echo "Year ranges (end exclusive): train [$TRAIN_START,$TRAIN_END), validation [$VAL_START,$VAL_END), test [$TEST_START,$TEST_END)"
srun "$PYTHON" -u pipeline_01_prepare.py \
    --stage "$STAGE" --data-root "$SOURCE_ROOT" \
    --output-dir "${MV_DATA_DIR:-${PREPARED_ROOT}/stage${STAGE}}" \
    --dem-lr "${MV_DEM_LR:-${SOURCE_ROOT}/${LR}/elevation/daymet_TVA_elevation_${LR}.nc}" \
    --dem-hr "${MV_DEM_HR:-${SOURCE_ROOT}/${HR}/elevation/daymet_TVA_elevation_${HR}.nc}" \
    --variables tmin tmax prcp \
    --train-start "$TRAIN_START" --train-end "$TRAIN_END" \
    --val-start "$VAL_START" --val-end "$VAL_END" \
    --test-start "$TEST_START" --test-end "$TEST_END"
echo "Finished TVA stage $STAGE at $(date -Is)"
