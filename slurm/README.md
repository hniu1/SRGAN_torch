# `slurm/` Directory Index

All previous Slurm launchers remain untouched. New workflow launchers live in dedicated subdirectories.

| Workflow | Location | Cluster / Account |
| --- | --- | --- |
| **CONUS 2-Stage `(prcp, tmean, runoff)` (New)** | `slurm/conus_prcp_tmean_runoff/` (`01`–`05` + `submit_all_lux.sh`) | OLCF Lux (`-A geo172`, `-p batch`, AMD MI355X `gfx950`) |
| **HEADWATER TVA S2S Downscaling** | `19a_smoke_headwater_lux.slurm`, `19_downscale_headwater_lux.slurm` | OLCF Lux (`-A geo172`) |
| **North America Precip Fine-Tune & ACCESS-CM2** | `13_finetune_*_riker.slurm` – `18_compare_*_riker.slurm` | Riker (`L40S`) |
| **Core 6× Demo & Long-Record Continuation** | `01_prepare.slurm` – `06_plot_spatial_statistics.slurm`, `12_continue_long_record.slurm` | OLCF Frontier |
