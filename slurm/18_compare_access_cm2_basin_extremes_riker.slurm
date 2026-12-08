#!/bin/bash
#SBATCH --account=cli138
#SBATCH --partition=batch
#SBATCH --job-name=access_cm2_rx
#SBATCH --nodes=5
#SBATCH --ntasks=20
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=logs/access_cm2_rx-%j.out
#SBATCH --error=logs/access_cm2_rx-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/artifacts/gcm/ACCESS-CM2/ssp585/r1i1p1f1/refine_40y_buffered/paper_prcp_basin_extremes/.matplotlib"
PYTHON=/lustre/orion/proj-shared/cli138/7hn/envs/refine_riker/bin/python
srun --nodes=1 --ntasks=1 "$PYTHON" -u scripts/compare_access_cm2_basin_extremes.py mask
srun "$PYTHON" -u scripts/compare_access_cm2_basin_extremes.py compute
srun --nodes=1 --ntasks=1 "$PYTHON" -u scripts/compare_access_cm2_basin_extremes.py plot
