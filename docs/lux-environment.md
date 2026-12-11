# REFINE environment on Lux

The Lux environment is located at
`/lustre/orion/proj-shared/geo172/7hn/envs/torch_lux`.
It follows the Frontier environment's Conda Python 3.12 plus pip ROCm
PyTorch setup, using PyTorch 2.11.0, torchvision 0.26.0, and torchaudio
2.11.0 built for ROCm 7.2. These replace the ROCm 6.4 packages in
`torch_rocm`, whose compiled GPU targets do not include Lux's MI355X
architecture (`gfx950`). The original environment is unchanged.

From the repository root on Lux:

```bash
source scripts/lux_env.sh
python -c 'import torch; print(torch.__version__, torch.version.hip); print(torch._C._cuda_getArchFlags())'
```

The activation script loads Lux's `rocm/7.2.4` and
`miniforge3/26.3.2-3` modules. GPU availability requires a compute allocation;
`torch.cuda.is_available()` is expected to be false on the login node.

`requirements-lux.txt` records the runtime packages, and
`requirements-lux-lock.txt` records the full installed package snapshot.
The additional analysis packages follow `requirements-lock.txt`, replacing
the PyTorch family and `pytorch-triton-rocm` with the matching ROCm 7.2
packages and `triton-rocm`. PyTorch 2.11 requires `setuptools<82`.

To reproduce the environment at a new prefix:

```bash
module load miniforge3/26.3.2-3
conda create -p /path/to/new/torch_lux --override-channels -c conda-forge \
    python=3.12.12 pip -y
conda activate /path/to/new/torch_lux
python -m pip install -r requirements-lux-lock.txt
```

To check actual GPU training, run the following from the repository root:

```bash
source scripts/lux_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
srun -A geo172 -p batch -N 1 --ntasks=1 --gpus=1 -t 00:05:00 \
    python -u -m scripts.check_lux_training
```

This uses the prepared TVA data to perform one batch of four patches for
training and validation at each stage, with the planned 96-channel,
six-group, six-block model and bfloat16 autocast. It does not save trained
checkpoints. Both models train independently against their reference inputs;
the cascade is used during inference.

Lux automatically allocates CPUs and host memory with each GPU. Omit explicit
CPU and memory requests at allocation time. Use account `geo172` and partition
`batch`. Submit both training stages from the repository root with:

```bash
mkdir -p logs
sbatch slurm/02_train_lux.slurm
```

The Lux launcher requests one GPU per stage as an array (`1-2`), with a
24-hour limit per task. It uses the tested model configuration, batch size 4,
two data-loader workers, up to 100 epochs, and the trainer's default early
stopping patience of 20 epochs. Each `srun` step uses `--cpu-bind=none` so the
trainer and data workers can use the 16 CPUs allocated with its GPU, rather
than inheriting a one-CPU task binding. The stages can train concurrently. Outputs go
to `artifacts/runs/tva_train1982_2016_val2017_2018_test2019_2019/stage${stage}_lux_${array_job_id}`;
logs go to `logs/tva_train_lux-${array_job_id}_${stage}.{out,err}`.
Checkpoints are saved after each completed epoch. If a task reaches its time
limit, resume its `last.pt` with `MV_RESUME` and `MV_RUN_DIR` pointing to that
stage's existing run; use `--array=1` or `--array=2` to submit only that stage.

For a fresh Stage 2 experiment at a lower learning rate, keeping the other
training settings unchanged:

```bash
sbatch --array=2 --job-name=tva_s2_lr5e5 \
    --export=ALL,MV_STAGE=2,MV_LEARNING_RATE=5e-5 slurm/02_train_lux.slurm
```

`MV_LEARNING_RATE` defaults to `2e-4`. Without `MV_RESUME`, each submission
starts from scratch in a new job-specific run directory.

Prepared data remains at
`daymet/prepared/tva_train1982_2016_val2017_2018_test2019_2019/stage{1,2}`.
The source climate data and terrain remain on shared Orion storage.

## Validation

Validated on November 5, 2026:

- PyTorch reports HIP 7.2.26015 and includes `gfx950` in its compiled targets.
- `python -m pip check` reports no broken requirements.
- All 16 existing repository tests pass with this environment.
- All supporting analysis libraries import, and both TVA stages read finite
  patches from every prepared split.
- Lux job `391867`, charged to `geo172`, completed GPU training forward/backward
  and validation batches for both stages on an AMD Instinct MI355X, using
  bfloat16 autocast and the planned model configuration.

The test logs are `logs/lux_environment_tests.log` and
`logs/lux_gpu_smoke.log`. Package snapshots and copies of these logs are also
stored in the environment's `.refine-setup/` directory. This check validates
single-GPU execution; it does not measure full-training throughput or test
distributed training. No production training jobs were launched.

References: [Lux user guide](https://docs.olcf.ornl.gov/systems/lux_user_guide.html),
[official PyTorch ROCm 7.2 wheels](https://download.pytorch.org/whl/rocm7.2/torch/).
