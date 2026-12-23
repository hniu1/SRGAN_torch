#!/usr/bin/env bash
#SBATCH -A geo172
#SBATCH -J conus_ptr_s1pred
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH -t 01:00:00
#SBATCH --output=logs/conus_ptr_s1pred-%j.out
#SBATCH --error=logs/conus_ptr_s1pred-%j.err

# Stage 1.5: Export boundary-buffered (cascade_mirror, halo=8) CONUS Stage-1 0.25deg
# predictions for all 40 years (1980-2019) across 4 MI355X GPUs in parallel, then
# register SHA-256 verified provenance into stage2/data/manifest.json.

set -euo pipefail
ENV_REL="scripts/conus_prcp_tmean_runoff/lux_train_env.sh"
if [[ -f "${PWD}/${ENV_REL}" ]]; then
  cd "${PWD}"
elif [[ -f "${SLURM_SUBMIT_DIR}/${ENV_REL}" ]]; then
  cd "${SLURM_SUBMIT_DIR}"
elif [[ -f "${SLURM_SUBMIT_DIR}/refine/${ENV_REL}" ]]; then
  cd "${SLURM_SUBMIT_DIR}/refine"
elif [[ -f "${SLURM_SUBMIT_DIR}/../../${ENV_REL}" ]]; then
  cd "${SLURM_SUBMIT_DIR}/../.."
else
  echo "Cannot locate refine repo root from PWD=${PWD} SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-}" >&2
  exit 1
fi
mkdir -p logs

source "${ENV_REL}"

WORK_DIR="${CONUS_WORK_DIR:-$PWD/artifacts/conus_prcp_tmean_runoff_v1}"
HALO="${CONUS_S1_HALO:-8}"
BATCH_SIZE="${CONUS_S1_EXPORT_BATCH_SIZE:-16}"
NUM_SHARDS=4
LOG_DIR="${WORK_DIR}/predictions/stage1/logs"
mkdir -p "${LOG_DIR}"

EXTRA_ARGS=()
if [[ "${CONUS_OVERWRITE:-0}" = "1" ]]; then
  EXTRA_ARGS+=(--overwrite)
fi

echo "[s1pred] Host: $(hostname)  Start: $(date -Is)"
echo "[s1pred] Work dir: ${WORK_DIR}  Halo: ${HALO}  Batch: ${BATCH_SIZE}  Shards: ${NUM_SHARDS}"

run_shard() {
  local gpu="$1"
  local db="/tmp/miopen_${USER}_${SLURM_JOB_ID:-0}_shard${gpu}"
  mkdir -p "${db}"
  MIOPEN_USER_DB_PATH="${db}" MIOPEN_CUSTOM_CACHE_DIR="${db}" HIP_VISIBLE_DEVICES="${gpu}" \
    "${PYTHON_BIN}" -u scripts/conus_prcp_tmean_runoff/export_stage1_predictions.py \
    --work-dir "${WORK_DIR}" \
    --halo "${HALO}" \
    --batch-size "${BATCH_SIZE}" \
    --shard-index "${gpu}" \
    --num-shards "${NUM_SHARDS}" \
    --amp \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    > "${LOG_DIR}/shard${gpu}-${SLURM_JOB_ID:-0}.log" 2>&1 &
}

run_shard 0; PID0=$!
run_shard 1; PID1=$!
run_shard 2; PID2=$!
run_shard 3; PID3=$!

EC0=0; EC1=0; EC2=0; EC3=0
wait "${PID0}" || EC0=$?
wait "${PID1}" || EC1=$?
wait "${PID2}" || EC2=$?
wait "${PID3}" || EC3=$?

echo "[s1pred] Shard exit codes: 0=${EC0} 1=${EC1} 2=${EC2} 3=${EC3}"
if [[ "${EC0}" -ne 0 || "${EC1}" -ne 0 || "${EC2}" -ne 0 || "${EC3}" -ne 0 ]]; then
  echo "[s1pred] One or more shards failed; inspect ${LOG_DIR}/shard*-${SLURM_JOB_ID:-0}.log" >&2
  exit 1
fi

echo "[s1pred] Verifying SHA-256 provenance and registering into stage2/data/manifest.json"
"${PYTHON_BIN}" -u scripts/conus_prcp_tmean_runoff/export_stage1_predictions.py \
  --work-dir "${WORK_DIR}" \
  --halo "${HALO}" \
  --register-manifest

echo "[s1pred] Completed cleanly at $(date -Is)"
