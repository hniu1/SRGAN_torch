#!/usr/bin/env bash
# OLCF Lux (AMD Instinct MI355X, gfx950, 288 GB HBM3E) training environment for
# CONUS 2-stage REFINE (prcp, tmean, runoff).
#
# Activates the validated torch_lux conda environment (Python 3.12, PyTorch 2.11+rocm7.2
# with gfx950 support, netCDF4 1.7.4, h5py, scipy, matplotlib), disables HDF5 file
# locking for concurrent Lustre NetCDF4 DataLoader workers, and isolates per-job MIOpen
# directories (pipeline_02_train.py further suffixes _rank{LOCAL_RANK} under torchrun).

_lux_host="$(hostname -f 2>/dev/null || hostname)"
_lux_short="$(hostname -s 2>/dev/null || hostname)"
case "${_lux_host}" in
  *.lux.*|lux[0-9]*) ;;
  *)
    case "${_lux_short}" in
      lux[0-9]*) ;;
      *)
        echo "scripts/conus_prcp_tmean_runoff/lux_train_env.sh is for OLCF Lux. This host is ${_lux_host}." >&2
        return 1 2>/dev/null || exit 1
        ;;
    esac
    ;;
esac
unset _lux_host _lux_short

if command -v module >/dev/null 2>&1; then
  module load rocm/7.2.4 >/dev/null 2>&1 || true
  module load miniforge3/26.3.2-3 >/dev/null 2>&1 || true
fi

export REFINE_LUX_ENV="${REFINE_LUX_ENV:-/lustre/orion/proj-shared/geo172/7hn/envs/torch_lux}"
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook 2>/dev/null)" || true
  conda activate "${REFINE_LUX_ENV}" >/dev/null 2>&1 || true
fi
export PYTHON_BIN="${REFINE_LUX_TRAIN_PYTHON:-${REFINE_LUX_ENV}/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "REFINE Lux training Python not found: ${PYTHON_BIN}" >&2
  return 1 2>/dev/null || exit 1
fi
export PATH="${REFINE_LUX_ENV}/bin:${PATH}"

unset LD_PRELOAD
unset NCCL_NET_PLUGIN
unset NCCL_DEBUG

export HDF5_USE_FILE_LOCKING=FALSE
export HSA_NO_SCRATCH_RECLAIM=1
export MIOPEN_DISABLE_CACHE=1
export MIOPEN_DEBUG_AMD_WINOGRAD_MPASS_WORKSPACE_MAX=-1
export MIOPEN_DEBUG_AMD_MP_BD_WINOGRAD_WORKSPACE_MAX=-1
export MIOPEN_DEBUG_CONV_WINOGRAD=0
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export MIOPEN_USER_DB_PATH="/tmp/miopen_${USER}_${SLURM_JOB_ID}_${SLURM_PROCID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
  export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
  mkdir -p "${MIOPEN_USER_DB_PATH}"
fi
