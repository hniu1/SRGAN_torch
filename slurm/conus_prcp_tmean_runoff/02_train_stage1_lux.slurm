#!/usr/bin/env bash
#SBATCH -A geo172
#SBATCH -J conus_ptr_s1
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH -t 24:00:00
#SBATCH --output=logs/conus_ptr_s1-%j.out
#SBATCH --error=logs/conus_ptr_s1-%j.err

# Stage 1: Train CONUS REFINE 4x (1deg 29x58 -> 0.25deg 116x232) jointly for
# (prcp, tmean, runoff) on OLCF Lux (4x AMD MI355X DDP).
# Resumes automatically from last.pt; writes COMPLETE only when training_status.json
# confirms convergence (max_epochs or early_stopping).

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
export SLURM_EXPORT_ENV=ALL

WORK_DIR="${CONUS_WORK_DIR:-$PWD/artifacts/conus_prcp_tmean_runoff_v1}"
DATA_DIR="${WORK_DIR}/stage1/data"
RUN_DIR="${WORK_DIR}/stage1/run"
NGPUS="${CONUS_S1_NGPUS:-4}"
BATCH_SIZE="${CONUS_S1_BATCH_SIZE:-16}"
NUM_WORKERS="${CONUS_S1_NUM_WORKERS:-4}"
EPOCHS="${CONUS_S1_EPOCHS:-100}"
LR="${CONUS_S1_LR:-2e-4}"
MAX_RUN_SECONDS="${CONUS_S1_MAX_RUN_SECONDS:-79200}"
MASTER_PORT="${CONUS_MASTER_PORT:-$((29500 + (${SLURM_JOB_ID:-0} % 1000)))}"

test -f "${DATA_DIR}/manifest.json"
if [[ -f "${RUN_DIR}/COMPLETE" ]]; then
  echo "[stage1] Already complete: ${RUN_DIR}"
  exit 0
fi

RESUME_ARGS=()
if [[ -f "${RUN_DIR}/last.pt" ]]; then
  RESUME_ARGS=(--resume "${RUN_DIR}/last.pt")
fi

echo "[stage1] Host: $(hostname)  Start: $(date -Is)"
echo "[stage1] Data: ${DATA_DIR}  Run: ${RUN_DIR}  GPUs: ${NGPUS}"

"${PYTHON_BIN}" -u -c "
import sys, torch
assert torch.cuda.is_available(), 'GPU required'
assert torch.version.hip is not None, 'ROCm PyTorch required'
props = torch.cuda.get_device_properties(0)
arch = getattr(props, 'gcnArchName', '')
arches = ' '.join(torch.cuda.get_arch_list())
assert 'gfx950' in arch or 'gfx950' in arches, f'Expected gfx950, got arch={arch!r} list={arches!r}'
assert torch.cuda.is_bf16_supported(), 'bfloat16 required for --amp'
assert float((torch.ones(1, device='cuda', dtype=torch.bfloat16) + 1).item()) == 2.0
assert torch.cuda.device_count() >= ${NGPUS}, f'Expected ${NGPUS} GPUs, saw {torch.cuda.device_count()}'
print('Python:', sys.executable, 'PyTorch:', torch.__version__, 'HIP:', torch.version.hip)
print('GPUs:', torch.cuda.device_count(), 'x', props.name, f'({arch})')
"

TRAIN_ARGS=(
  pipeline_02_train.py
  --data-dir "${DATA_DIR}"
  --run-dir "${RUN_DIR}"
  ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}
  --variables prcp tmean runoff
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --patches-per-day 8
  --validation-patches-per-day 8
  --core-size 16
  --halo 4
  --embed-dim 96
  --num-groups 6
  --blocks-per-group 6
  --num-heads 6
  --window-size 8
  --mlp-ratio 2.0
  --drop-path 0.1
  --variable-dropout 0.0
  --learning-rate "${LR}"
  --weight-decay 1e-4
  --warmup-epochs 5
  --gradient-clip 1.0
  --early-stop-patience 20
  --mae-weight 0.1
  --gradient-weight 0.10
  --precipitation-gradient-weight 0.20
  --runoff-gradient-weight 0.20
  --temperature-order-weight 0.0
  --temperature-huber-beta 0.10
  --precipitation-conservation-weight 0.05
  --precipitation-huber-beta 0.25
  --runoff-conservation-weight 0.05
  --runoff-huber-beta 0.25
  --variable-weights prcp=1.0 tmean=2.0 runoff=1.0
  --decoder-norm
  --decoder-output-init-std 0.01
  --max-run-seconds "${MAX_RUN_SECONDS}"
  --amp
  --seed 42
)

if (( NGPUS > 1 )); then
  "${PYTHON_BIN}" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node="${NGPUS}" \
    --master_port="${MASTER_PORT}" \
    "${TRAIN_ARGS[@]}"
else
  "${PYTHON_BIN}" -u "${TRAIN_ARGS[@]}"
fi

"${PYTHON_BIN}" -c "
import json, pathlib, sys
status = json.loads(pathlib.Path('${RUN_DIR}/training_status.json').read_text())
print('[stage1] training_status:', json.dumps(status))
sys.exit(0 if status.get('complete') is True else 2)
"
touch "${RUN_DIR}/COMPLETE"
echo "[stage1] Finished cleanly at $(date -Is)"
