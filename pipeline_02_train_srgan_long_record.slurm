#!/bin/bash
#SBATCH -A geo172
#SBATCH -J srgan_40y
#SBATCH -o logs/srgan_40y-%x-%j.out
#SBATCH -e logs/srgan_40y-%x-%j.err
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=7
#SBATCH -t 02:00:00

set -eo pipefail

STAGE="${SRGAN_STAGE:?SRGAN_STAGE must be set to 1 or 2}"
VAR="${SRGAN_VAR:?SRGAN_VAR must be set to tmax or tmin}"
BASE_DIR="${SRGAN_BASE_DIR:-$SLURM_SUBMIT_DIR}"
VERSION="${SRGAN_VERSION:-srgan_stage${STAGE}_${VAR}_1980_2019_hr_elev}"
MAX_RUN_SECONDS="${SRGAN_MAX_RUN_SECONDS:-6000}"

module load PrgEnv-gnu/8.6.0
module load rocm/6.4.1
module load craype-accel-amd-gfx90a
module load miniforge3/23.11.0-0
conda activate /lustre/orion/proj-shared/cli138/7hn/envs/torch_rocm

cd "${BASE_DIR}"

export OMP_NUM_THREADS=7
export MASTER_ADDR=$(scontrol show hostnames "${SLURM_NODELIST}" | head -n 1)
export MASTER_PORT=$((3400 + (SLURM_JOB_ID % 1000)))
export NCCL_SOCKET_IFNAME=hsn0
export GLOO_SOCKET_IFNAME=hsn0
export NCCL_IB_DISABLE=1
export MIOPEN_USER_DB_PATH="/tmp/miopen-srgan40-${USER}-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
export MPLCONFIGDIR="/tmp/mpl-srgan40-${USER}-${SLURM_JOB_ID}"
mkdir -p "${MIOPEN_USER_DB_PATH}" "${MPLCONFIGDIR}" logs

echo "Starting job ${SLURM_JOB_ID} on ${SLURM_NODELIST}: version=${VERSION} stage=${STAGE} var=${VAR}"

srun -N 1 -n 8 --cpus-per-task=7 --gpus-per-task=1 --gpu-bind=closest \
  python3 -u pipeline_02_train_srgan_long_record.py \
    --stage "${STAGE}" \
    --var "${VAR}" \
    --version "${VERSION}" \
    --base-dir "${BASE_DIR}" \
    --train-year-start 1980 \
    --train-year-end 2019 \
    --val-year-start 2020 \
    --val-year-end 2021 \
    --test-year-start 2022 \
    --test-year-end 2023 \
    --batch-size 32 \
    --n-epoch-init 50 \
    --n-epoch 50 \
    --early-stop-patience-init 15 \
    --early-stop-patience-adv 20 \
    --w-gan 1e-4 \
    --w-content 1.0 \
    --w-absolute 0.1 \
    --w-gradient 0.1 \
    --lr-init 5e-5 \
    --lr-generator 2e-5 \
    --lr-discriminator 1e-5 \
    --gradient-clip 1.0 \
    --d-train-threshold 0.6 \
    --max-run-seconds "${MAX_RUN_SECONDS}"
