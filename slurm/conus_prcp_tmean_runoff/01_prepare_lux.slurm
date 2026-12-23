#!/usr/bin/env bash
#SBATCH -A geo172
#SBATCH -J conus_ptr_prep
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH --output=logs/conus_ptr_prep-%j.out
#SBATCH --error=logs/conus_ptr_prep-%j.err

# Stage 0: Prepare aligned 40-year (1980-2019) CONUS 2-stage (prcp, tmean, runoff)
# datasets (1deg -> 0.25deg -> 1/24deg) for REFINE on OLCF Lux.
# Lux batch rule: never pass -c/--cpus-per-task or --mem (16 CPUs & ~377 GB RAM per GPU).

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
WORKERS="${CONUS_PREP_WORKERS:-12}"
EXTRA_ARGS=()
if [[ "${CONUS_OVERWRITE:-0}" = "1" ]]; then
  EXTRA_ARGS+=(--overwrite)
fi

echo "[prep] Host: $(hostname)  Start: $(date -Is)"
echo "[prep] Work dir: ${WORK_DIR}  Workers: ${WORKERS}"

"${PYTHON_BIN}" -u \
  scripts/conus_prcp_tmean_runoff/prepare.py \
  --work-dir "${WORK_DIR}" \
  --workers "${WORKERS}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "[prep] Completed cleanly at $(date -Is)"
