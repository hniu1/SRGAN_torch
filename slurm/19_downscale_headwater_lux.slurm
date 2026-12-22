#!/usr/bin/env bash
#SBATCH -A geo172
#SBATCH -J hw_refine_4packs
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH -t 01:30:00
#SBATCH --output=logs/hw_refine_4packs-%j.out
#SBATCH --error=logs/hw_refine_4packs-%j.err

# Production OLCF Lux 4-GPU single-node launcher for HEADWATER -> REFINE (Option A):
# Downscales all 4 SHA-256 verified Wave-3 W3-E spatial ensemble packs
# (172 weekly issues x 32 calibrated members = 5,504 realizations per pack, 22,016 total)
# to 1/24-deg (~4 km) CF-1.8 NetCDF-4 on the HEADWATER 32x40 Eastern US domain (768x960),
# running 1 pack per AMD MI355X GPU in parallel.
#
# Lux batch rule: do not request custom per-task CPU counts (Lux auto-grants 16 CPUs & ~377 GB RAM per GPU).
# Override Slurm account at submit time if needed: sbatch -A cli138 slurm/19_downscale_headwater_lux.slurm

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

OUT_DIR="${HW_REFINE_OUT_DIR:-$PWD/artifacts/headwater_refine_v1}"
CLIM_CACHE="${HW_REFINE_CLIM_CACHE:-${OUT_DIR}/daymet_1deg_doy_clim_1980_2018.npz}"
PRECIP_MODE="${HW_REFINE_PRECIP_MODE:-daymet_anom}"
INFERENCE_DOMAIN="${HW_REFINE_DOMAIN:-headwater}"
BATCH_SIZE="${HW_REFINE_BATCH_SIZE:-8}"
EXTRA_ARGS=()
if [[ -n "${HW_REFINE_DAYMET_ROOT:-}" ]]; then
  EXTRA_ARGS+=(--daymet-root "${HW_REFINE_DAYMET_ROOT}")
fi
if [[ "${HW_REFINE_OVERWRITE:-0}" = "1" ]]; then
  EXTRA_ARGS+=(--overwrite)
fi

mkdir -p "${OUT_DIR}"

echo "[prod] Output directory: ${OUT_DIR}"
echo "[prod] Step 1: Build/verify leak-free 1980-2018 Daymet 1-deg climatology cache"
"${PYTHON_BIN}" -u scripts/downscale_headwater_option_a.py build-clim \
  --output-dir "${OUT_DIR}" --clim-cache "${CLIM_CACHE}" \
  ${HW_REFINE_DAYMET_ROOT:+--daymet-root "${HW_REFINE_DAYMET_ROOT}"}

echo "[prod] Step 2: Domain equivalence sanity check on GPU 0 (2020-02-15)"
DB_VER="/tmp/miopen_${USER}_${SLURM_JOB_ID}_verify"
mkdir -p "${DB_VER}"
MIOPEN_USER_DB_PATH="${DB_VER}" HIP_VISIBLE_DEVICES=0 \
  "${PYTHON_BIN}" -u scripts/downscale_headwater_option_a.py verify-domain \
  --output-dir "${OUT_DIR}" --clim-cache "${CLIM_CACHE}" \
  --arm d15_28_e3sm_ft --issue 2020-02-15 --precip-mode "${PRECIP_MODE}"

run_arm() {
  local gpu="$1"
  local arm="$2"
  local db="/tmp/miopen_${USER}_${SLURM_JOB_ID}_gpu${gpu}"
  mkdir -p "${db}"
  MIOPEN_USER_DB_PATH="${db}" HIP_VISIBLE_DEVICES="${gpu}" \
    "${PYTHON_BIN}" -u scripts/downscale_headwater_option_a.py downscale \
    --output-dir "${OUT_DIR}" --clim-cache "${CLIM_CACHE}" \
    --arm "${arm}" --precip-mode "${PRECIP_MODE}" \
    --inference-domain "${INFERENCE_DOMAIN}" --batch-size "${BATCH_SIZE}" \
    --no-manifest ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    > "${OUT_DIR}/run_${arm}-${SLURM_JOB_ID}.log" 2>&1 &
}

echo "[prod] Step 3: Launching all 4 packs in parallel across 4 MI355X GPUs..."
run_arm 0 d15_28_e3sm_ft;   PID0=$!
run_arm 1 d15_44_e3sm_ft;   PID1=$!
run_arm 2 d15_28_era5_ctrl; PID2=$!
run_arm 3 d15_44_era5_ctrl; PID3=$!

EC0=0; EC1=0; EC2=0; EC3=0
wait "$PID0" || EC0=$?
wait "$PID1" || EC1=$?
wait "$PID2" || EC2=$?
wait "$PID3" || EC3=$?

echo "[prod] Arm exit codes: d15_28_e3sm_ft=${EC0} d15_44_e3sm_ft=${EC1} d15_28_era5_ctrl=${EC2} d15_44_era5_ctrl=${EC3}"
if [[ "$EC0" -ne 0 || "$EC1" -ne 0 || "$EC2" -ne 0 || "$EC3" -ne 0 ]]; then
  echo "[prod] One or more packs failed; inspect ${OUT_DIR}/run_*-${SLURM_JOB_ID}.log" >&2
  exit 1
fi

echo "[prod] Step 4: Compiling consolidated SHA-256 manifest_v1.json"
"${PYTHON_BIN}" -u scripts/downscale_headwater_option_a.py manifest --output-dir "${OUT_DIR}"
echo "[prod] All 4 packs completed cleanly -> ${OUT_DIR}/manifest_v1.json"
