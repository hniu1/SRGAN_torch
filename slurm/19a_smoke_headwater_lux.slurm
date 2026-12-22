#!/usr/bin/env bash
#SBATCH -A geo172
#SBATCH -J hw_refine_smoke
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -t 00:15:00
#SBATCH --output=logs/hw_refine_smoke-%j.out
#SBATCH --error=logs/hw_refine_smoke-%j.err

# Fast 1-GPU OLCF Lux smoke test (~2-4 min):
#   1. Builds (or reuses) leak-free 1980-2018 Daymet 1-deg calendar climatology cache.
#   2. Verifies HEADWATER 32x40 sub-domain vs full-NA 57x129 equivalence over TVA.
#   3. Downscales issue #58 (2020-02-15, Dali's Figure 1 case) across all 32 members
#      to CF-1.8 NetCDF-4 in artifacts/headwater_refine_v1_smoke/.

set -euo pipefail
if [[ -f "${PWD}/scripts/lux_env.sh" ]]; then
  cd "${PWD}"
elif [[ -f "${SLURM_SUBMIT_DIR}/scripts/lux_env.sh" ]]; then
  cd "${SLURM_SUBMIT_DIR}"
elif [[ -f "${SLURM_SUBMIT_DIR}/refine/scripts/lux_env.sh" ]]; then
  cd "${SLURM_SUBMIT_DIR}/refine"
else
  echo "Cannot locate refine repo root from PWD=${PWD} SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-}" >&2
  exit 1
fi
mkdir -p logs

source scripts/lux_env.sh
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

OUT_DIR="${HW_REFINE_OUT_DIR:-$PWD/artifacts/headwater_refine_v1_smoke}"
CLIM_CACHE="${HW_REFINE_CLIM_CACHE:-$PWD/artifacts/headwater_refine_v1/daymet_1deg_doy_clim_1980_2018.npz}"
PRECIP_MODE="${HW_REFINE_PRECIP_MODE:-daymet_anom}"
EXTRA_ARGS=()
if [[ -n "${HW_REFINE_DAYMET_ROOT:-}" ]]; then
  EXTRA_ARGS+=(--daymet-root "${HW_REFINE_DAYMET_ROOT}")
fi

DB="/tmp/miopen_${USER}_${SLURM_JOB_ID}_smoke"
mkdir -p "${DB}" "${OUT_DIR}"

echo "[smoke] Step 1: Build/verify Daymet 1-deg 1980-2018 climatology cache"
"${PYTHON_BIN}" -u scripts/downscale_headwater_option_a.py build-clim \
  --output-dir "${OUT_DIR}" --clim-cache "${CLIM_CACHE}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "[smoke] Step 2: Verify HEADWATER 32x40 sub-domain vs full-NA equivalence over TVA"
MIOPEN_USER_DB_PATH="${DB}" HIP_VISIBLE_DEVICES=0 \
  "${PYTHON_BIN}" -u scripts/downscale_headwater_option_a.py verify-domain \
  --output-dir "${OUT_DIR}" --clim-cache "${CLIM_CACHE}" \
  --arm d15_28_e3sm_ft --issue 2020-02-15 --precip-mode "${PRECIP_MODE}"

echo "[smoke] Step 3: Downscale 2020-02-15 (issue index 58, all 32 members)"
MIOPEN_USER_DB_PATH="${DB}" HIP_VISIBLE_DEVICES=0 \
  "${PYTHON_BIN}" -u scripts/downscale_headwater_option_a.py downscale \
  --output-dir "${OUT_DIR}" --clim-cache "${CLIM_CACHE}" \
  --arm d15_28_e3sm_ft --issues 58 --batch-size 8 \
  --precip-mode "${PRECIP_MODE}" --overwrite

echo "[smoke] Completed cleanly -> ${OUT_DIR}"
