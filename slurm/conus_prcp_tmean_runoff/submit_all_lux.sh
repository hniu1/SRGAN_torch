#!/usr/bin/env bash
# Submit the dependency-chained CONUS 2-stage REFINE (prcp, tmean, runoff) pipeline on OLCF Lux:
#   01_prepare_lux.slurm          (1deg/0.25deg staging, alignment, norm, masks, manifests)
#   -> 02_train_stage1_lux.slurm  (1deg -> 0.25deg, 4x, 4x MI355X DDP)
#   -> 03_export_stage1_lux.slurm (40y cascade_mirror 0.25deg export + SHA-256 register)
#   -> 04_train_stage2_lux.slurm  (0.25deg -> 1/24deg ~4km, 6x, 4x MI355X DDP)
#   -> 05_evaluate_cascade_lux.slurm (stage1, stage2_isolated, end-to-end cascade eval)
#
# Usage (from refine repo root or slurm/conus_prcp_tmean_runoff):
#   bash slurm/conus_prcp_tmean_runoff/submit_all_lux.sh
#   CONUS_ACCOUNT=geo172 bash slurm/conus_prcp_tmean_runoff/submit_all_lux.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

ACCOUNT="${CONUS_ACCOUNT:-geo172}"
WORK_DIR="${CONUS_WORK_DIR:-${REPO_ROOT}/artifacts/conus_prcp_tmean_runoff_v1}"
SLURM_DIR="slurm/conus_prcp_tmean_runoff"
export CONUS_WORK_DIR="${WORK_DIR}"

echo "Submitting CONUS 2-stage REFINE (prcp, tmean, runoff) pipeline on OLCF Lux"
echo "  Account:  ${ACCOUNT}"
echo "  Work dir: ${WORK_DIR}"

J_PREP="$(sbatch --parsable -A "${ACCOUNT}" --export=ALL "${SLURM_DIR}/01_prepare_lux.slurm")"
echo "  [1/5] Prepare:          ${J_PREP}"

J_S1="$(sbatch --parsable -A "${ACCOUNT}" --export=ALL --dependency=afterok:${J_PREP} "${SLURM_DIR}/02_train_stage1_lux.slurm")"
echo "  [2/5] Train Stage 1:    ${J_S1}  (afterok:${J_PREP})"

J_PRED="$(sbatch --parsable -A "${ACCOUNT}" --export=ALL --dependency=afterok:${J_S1} "${SLURM_DIR}/03_export_stage1_lux.slurm")"
echo "  [3/5] Export Stage 1:   ${J_PRED}  (afterok:${J_S1})"

J_S2="$(sbatch --parsable -A "${ACCOUNT}" --export=ALL --dependency=afterok:${J_PRED} "${SLURM_DIR}/04_train_stage2_lux.slurm")"
echo "  [4/5] Train Stage 2:    ${J_S2}  (afterok:${J_PRED})"

J_EVAL="$(sbatch --parsable -A "${ACCOUNT}" --export=ALL --dependency=afterok:${J_S2} "${SLURM_DIR}/05_evaluate_cascade_lux.slurm")"
echo "  [5/5] Evaluate Cascade: ${J_EVAL}  (afterok:${J_S2})"

echo ""
echo "Monitor with: squeue -u ${USER}"
