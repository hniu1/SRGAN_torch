#!/bin/bash
# Source this script on Lux before running REFINE.
module load rocm/7.2.4
module load miniforge3/26.3.2-3
conda activate "${REFINE_ENV:-/lustre/orion/proj-shared/geo172/7hn/envs/torch_lux}"
export PYTHONNOUSERSITE=1
