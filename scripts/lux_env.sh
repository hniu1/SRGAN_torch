#!/usr/bin/env bash
# OLCF Lux (AMD Instinct MI355X, gfx950, 288 GB HBM3E) Python/ROCm environment for REFINE.
#
# Uses the shared gfx950 ROCm wheel prefix (carrying its own ROCm userspace) plus
# the shared hw_h5 (h5py) path so NetCDF-4 reading and CF-1.8 NetCDF-4 writing work
# without requiring system ROCm modules or netCDF4-python.
# Override REFINE_LUX_PYTHON if you maintain a custom Lux Python environment.

_lux_host="$(hostname -f 2>/dev/null || hostname)"
_lux_short="$(hostname -s 2>/dev/null || hostname)"
case "${_lux_host}" in
  *.lux.*|lux[0-9]*) ;;
  *)
    case "${_lux_short}" in
      lux[0-9]*) ;;
      *)
        echo "scripts/lux_env.sh is for OLCF Lux. This host is ${_lux_host}." >&2
        return 1 2>/dev/null || exit 1
        ;;
    esac
    ;;
esac
unset _lux_host _lux_short

LUX_DEFAULT_ENV=/lustre/orion/geo172/proj-shared/water4energy/lux-python/torch-gfx950
export PYTHON_BIN="${REFINE_LUX_PYTHON:-${LUX_DEFAULT_ENV}/bin/python}"
export LUX_HW_H5_DIR="${LUX_HW_H5_DIR:-/lustre/orion/geo172/proj-shared/water4energy/lux-python/hw_h5}"

if [[ -x "${PYTHON_BIN}" ]]; then
  _lux_site="$("${PYTHON_BIN}" -c 'import site; print(site.getsitepackages()[0])')"
  _lux_libs=()
  for _lux_dir in \
    "${_lux_site}/_rocm_sdk_core/lib" \
    "${_lux_site}/_rocm_sdk_libraries_gfx950_dcgpu/lib"
  do
    if [[ -d "${_lux_dir}" ]]; then
      _lux_libs+=("${_lux_dir}")
    fi
  done
  if [[ ${#_lux_libs[@]} -gt 0 ]]; then
    _lux_joined="$(IFS=:; echo "${_lux_libs[*]}")"
    export LD_LIBRARY_PATH="${_lux_joined}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi
  unset _lux_site _lux_libs _lux_dir _lux_joined
fi

unset LD_PRELOAD
unset NCCL_NET_PLUGIN
unset NCCL_DEBUG

export HSA_NO_SCRATCH_RECLAIM=1
export MIOPEN_DISABLE_CACHE=1
export MIOPEN_DEBUG_AMD_WINOGRAD_MPASS_WORKSPACE_MAX=-1
export MIOPEN_DEBUG_AMD_MP_BD_WINOGRAD_WORKSPACE_MAX=-1
export MIOPEN_DEBUG_CONV_WINOGRAD=0
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [[ -d "${LUX_HW_H5_DIR}" ]]; then
  export PYTHONPATH="${PWD}:${LUX_HW_H5_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
else
  export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
fi

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export MIOPEN_USER_DB_PATH="/tmp/miopen_${USER}_${SLURM_JOB_ID}_${SLURM_PROCID:-0}"
  mkdir -p "${MIOPEN_USER_DB_PATH}"
fi
