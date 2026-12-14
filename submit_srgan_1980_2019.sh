#!/bin/bash
# Submit chained 2-hour Frontier batch jobs for 1980-2019 terrain-aware SRGAN
# (Stage 1: 1deg->0.25deg, Stage 2: 0.25deg->1/24deg; tmax and tmin).
#
# Usage:
#   bash submit_srgan_1980_2019.sh              # submit all 4 chains
#   bash submit_srgan_1980_2019.sh --dry-run    # validate with sbatch --test-only

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

ACCOUNT="${SRGAN_ACCOUNT:-geo172}"
STAGE1_LINKS="${SRGAN_STAGE1_LINKS:-3}"
STAGE2_LINKS="${SRGAN_STAGE2_LINKS:-6}"
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLURM_SCRIPT="${BASE_DIR}/pipeline_02_train_srgan_long_record.slurm"
LOG_JSONL="${BASE_DIR}/logs/srgan_1980_2019_submissions.jsonl"

mkdir -p "${BASE_DIR}/logs"

submit_chain() {
  local stage="$1"
  local var="$2"
  local n_links="$3"
  local version="srgan_stage${stage}_${var}_1980_2019_hr_elev"
  local job_name="srgan_s${stage}_${var}"

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "=== Dry run: ${version} (stage=${stage}, var=${var}, links=${n_links}) ==="
    sbatch --test-only \
      -A "${ACCOUNT}" \
      -J "${job_name}_1" \
      --export="ALL,SRGAN_STAGE=${stage},SRGAN_VAR=${var},SRGAN_VERSION=${version},SRGAN_BASE_DIR=${BASE_DIR}" \
      "${SLURM_SCRIPT}"
    return
  fi

  local prev_job=""
  local chain_ids=()
  for i in $(seq 1 "${n_links}"); do
    local dep_args=()
    if [[ -n "${prev_job}" ]]; then
      dep_args=(--dependency="afterok:${prev_job}")
    fi
    local out
    out=$(sbatch --parsable \
      -A "${ACCOUNT}" \
      -J "${job_name}_${i}" \
      "${dep_args[@]}" \
      --export="ALL,SRGAN_STAGE=${stage},SRGAN_VAR=${var},SRGAN_VERSION=${version},SRGAN_BASE_DIR=${BASE_DIR}" \
      "${SLURM_SCRIPT}")
    local jid="${out%%;*}"
    chain_ids+=("${jid}")
    printf '{"job_id":"%s","chain_index":%d,"chain_len":%d,"dependency":"%s","stage":%d,"var":"%s","version":"%s","account":"%s"}\n' \
      "${jid}" "${i}" "${n_links}" "${prev_job}" "${stage}" "${var}" "${version}" "${ACCOUNT}" >> "${LOG_JSONL}"
    prev_job="${jid}"
  done
  echo "${version}: ${chain_ids[*]}"
}

submit_chain 1 tmax "${STAGE1_LINKS}"
submit_chain 1 tmin "${STAGE1_LINKS}"
submit_chain 2 tmax "${STAGE2_LINKS}"
submit_chain 2 tmin "${STAGE2_LINKS}"
