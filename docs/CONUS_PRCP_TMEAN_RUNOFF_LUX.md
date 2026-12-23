# CONUS 2-Stage REFINE (`prcp`, `tmean`, `runoff`) on OLCF Lux

Trains a two-stage terrain-aware REFINE Transformer cascade on the **CONUS** domain from **1° (~100 km) → 0.25° (~25 km, 4×) → 1/24° (~4 km, 6×)** for daily precipitation (`prcp`), daily mean temperature (`tmean`), and VIC4 total runoff (`runoff`).

All prior North America `(tmin, tmax, prcp)` code, checkpoints (`artifacts/long_record_40y_v1/`), and HEADWATER artifacts (`artifacts/headwater_refine_v1/`) remain untouched.

## Data Sources & Nested Grid Alignment

- **Runoff (CONUS):** `/lustre/orion/proj-shared/cli138/dr6/runoff/regridded/DaymetV4_VIC4_runoff_{1deg,025deg,1_24deg}_{1980..2019}.nc` (`runoff`, `mm/day`, `-9e33`/`NaN` outside VIC4 CONUS land mask).
- **Daymet_ERA5 (`prcp`, `tmin`, `tmax` → `tmean = 0.5*(tmin + tmax)`):** `/lustre/orion/cli138/proj-shared/7hn/SRGAN_patch_training/daymet/long_record/data/`
- **VICa DEM:** `/lustre/orion/cli138/proj-shared/7hn/SRGAN_patch_training/daymet/long_record/dem/`
- **Verified nested CONUS slices** (`< 1e-11°` max coordinate diff across all 3 grids):
  - `1°`: `29 × 58` (`lat[8:37], lon[56:114]`) — runoff valid `45.01%`
  - `0.25°` (`4×`): `116 × 232` (`lat[32:148], lon[224:456]`) — runoff valid `49.69%`
  - `1/24° ~4 km` (`6×`): `696 × 1392` (`lat[192:888], lon[1344:2736]`) — runoff valid `51.48%`
- **Chronological splits (40 years, zero leakage):**
  - `train`: `1980–2015` (36 yr, 13,149 days) — normalization fitted strictly on training years
  - `val`: `2016–2017` (2 yr, 731 days)
  - `test`: `2018–2019` (2 yr, 730 days)

## Hydrological & Training Design Choices (Post-Review)

1. **Transforms:** `log1p_standard` for `prcp` and `runoff` (non-negative clamped on read); `standard` for `tmean`.
2. **Per-variable masking & coastal runoff extrapolation:** `prcp` and `tmean` are supervised across 100% of the CONUS bounding box while `runoff` is supervised strictly on valid VIC4 CONUS land (`per_variable_masks: true`). Invalid coarse runoff cells use precomputed nearest-valid-land extrapolation (`nearest_lr_runoff.npy`) on the full LR grid before patch cropping so coastal/border residuals drop by ~48%, while static land masks (`static_lr[-1]`, `lr_mask`, `valid_lr`) remain exact.
3. **Balanced joint multivariable loss (float32 outside AMP autocast):**
   - Stage 1: `--temperature-huber-beta 0.10 --precipitation-huber-beta 0.25 --runoff-huber-beta 0.25 --variable-weights prcp=1.0 tmean=2.0 runoff=1.0 --gradient-weight 0.10 --precipitation-gradient-weight 0.20 --runoff-gradient-weight 0.20`
   - Stage 2: `--temperature-huber-beta 0.05 --precipitation-huber-beta 0.10 --runoff-huber-beta 0.20 --variable-weights prcp=1.0 tmean=2.0 runoff=1.0 --gradient-weight 0.10 --precipitation-gradient-weight 0.25 --runoff-gradient-weight 0.20`
   - Volume conservation (`0.05` weight) on interior valid coarse cells for both `prcp` and `runoff`; `temperature_order` disabled (`0.0`).
   - `--variable-dropout 0.0`, `--decoder-norm`, and small `--decoder-output-init-std` (`0.01` Stage 1 / `0.005` Stage 2) to avoid heavy-tail stall while preserving `tmean` fidelity.
4. **SwinV2 patch & cascade geometry:** `core_size=16, halo=4` (`24×24` LR context = exact `3×3` `window_size=8` grid, zero attention padding). Stage-1 export & cascade evaluation use `cascade_mirror` (`halo=8` at `1°` → `halo=32` at `0.25°`).
5. **Lux ROCm DDP & Lustre I/O hardening:** `#SBATCH --gpus-per-node=4` with direct `torch.distributed.run` (allocating all 4 MI355X GPUs and 64 CPUs cleanly on Lux's socket-bound `gpu:8(S:0-7)` nodes), per-rank `MIOPEN_USER_DB_PATH` isolation in `pipeline_02_train.py`, `HDF5_USE_FILE_LOCKING=FALSE`, `max_open_files=512`, `spawn` workers with per-worker RNG seeding, and SDPA token chunking in `VariableAwareStem`.

## Running on OLCF Lux (`-A geo172`)

Submit the full 5-stage dependency chain from the `refine/` repository root:

```bash
bash slurm/conus_prcp_tmean_runoff/submit_all_lux.sh
```

Individual stages (in `slurm/conus_prcp_tmean_runoff/`):
1. `01_prepare_lux.slurm` — Grid alignment check, uncompressed `1°`/`0.25°` staging (~3.3 GB), 40-year mask/unit verification, training normalization, and manifests.
2. `02_train_stage1_lux.slurm` — 4× MI355X DDP Stage-1 (`1° → 0.25°`) training (`artifacts/conus_prcp_tmean_runoff_v1/stage1/run/`).
3. `03_export_stage1_lux.slurm` — 4-GPU sharded 40-year `cascade_mirror` export + SHA-256 registration into `stage2/data/manifest.json`.
4. `04_train_stage2_lux.slurm` — 4× MI355X DDP Stage-2 (`0.25° → 1/24° ~4 km`) cascade-coupled training from scratch (`artifacts/conus_prcp_tmean_runoff_v1/stage2/run/`).
5. `05_evaluate_cascade_lux.slurm` — Full `test` (2018–2019, 730 days) and `val` summary reporting MAE, RMSE, bias, NSE, KGE, spatial detail corr/std ratio, extreme/snowmelt regime errors, and interior coarse conservation error.
