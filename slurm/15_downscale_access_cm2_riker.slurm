#!/bin/bash
#SBATCH --account=cli138
#SBATCH --partition=gpu
#SBATCH --job-name=access_cm2_refine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=375104M
#SBATCH --time=01:30:00
#SBATCH --output=logs/access_cm2_refine-%j.out
#SBATCH --error=logs/access_cm2_refine-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PYTHON=/lustre/orion/proj-shared/cli138/7hn/envs/refine_riker/bin/python
if [[ "$1" = campaign ]]; then
    srun --gpus-per-task=nvidia_l40s:1 --gpu-bind=single:1 --kill-on-bad-exit=0 bash -c '
        set -euo pipefail
        for ((year = 1980 + SLURM_PROCID; year <= 2019; year += SLURM_NTASKS)); do
            "$1" -u scripts/downscale_access_cm2.py year --year "$year"
        done
    ' bash "$PYTHON"
else
    srun "$PYTHON" -u scripts/downscale_access_cm2.py "$@"
fi
