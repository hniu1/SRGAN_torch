#!/usr/bin/env bash
#SBATCH -A geo172
#SBATCH -J conus_ptr_eval
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -t 02:00:00
#SBATCH --output=logs/conus_ptr_eval-%j.out
#SBATCH --error=logs/conus_ptr_eval-%j.err

# Stage 3: Full held-out CONUS evaluation (stage1, stage2_isolated, end-to-end cascade_mirror)
# for (prcp, tmean, runoff) on test split (2018-2019, all 730 days) plus validation summary.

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

echo "[eval] Host: $(hostname)  Start: $(date -Is)"
echo "[eval] Work dir: ${WORK_DIR}  Stage-1 halo: ${HALO}"

echo "[eval] Running full test split (2018-2019, all days)..."
"${PYTHON_BIN}" -u \
  scripts/conus_prcp_tmean_runoff/evaluate_cascade.py \
  --work-dir "${WORK_DIR}" \
  --mode all \
  --split test \
  --stage1-halo "${HALO}" \
  --day-stride 1 \
  --amp

echo "[eval] Running validation split (2016-2017, stride 5)..."
"${PYTHON_BIN}" -u \
  scripts/conus_prcp_tmean_runoff/evaluate_cascade.py \
  --work-dir "${WORK_DIR}" \
  --mode all \
  --split val \
  --stage1-halo "${HALO}" \
  --day-stride 5 \
  --amp

echo "[eval] Evaluation complete -> ${WORK_DIR}/evaluation/ at $(date -Is)"
