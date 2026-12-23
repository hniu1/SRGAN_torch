# `scripts/` Directory Index

All existing workflows are preserved intact. New experiment workflows live in dedicated subdirectories.

| Workflow | Location | Description |
| --- | --- | --- |
| **CONUS 2-Stage `(prcp, tmean, runoff)` (New)** | `scripts/conus_prcp_tmean_runoff/` | Data prep (`prepare.py`), Stage-1 `cascade_mirror` export + SHA-256 manifest registration (`export_stage1_predictions.py`), hydrological cascade evaluation (`evaluate_cascade.py`), and OLCF Lux training env (`lux_train_env.sh`). See [docs/CONUS_PRCP_TMEAN_RUNOFF_LUX.md](../docs/CONUS_PRCP_TMEAN_RUNOFF_LUX.md). |
| **North America 40-yr `(tmin, tmax, prcp)`** | `continue_long_record.py`, `compare_prcp_models.py` | Continuation, precipitation diagnostics, and canonical `long_record_40y_v1` helpers. |
| **ACCESS-CM2 GCM Downscaling** | `downscale_access_cm2.py`, `compare_access_cm2_*.py` | 2-stage buffered GCM downscaling (`Cascade`) and basin/seasonal comparisons. |
| **HEADWATER TVA S2S & Briefings** | `downscale_headwater_option_a.py`, `plot_headwater_refine_4km.py`, `plot_leadership_slides.py`, `build_briefing_deck_and_html.py` | Option-A 4 km TVA downscaling, leadership figures, PPTX, and interactive HTML briefing. |
| **Environments & Demo Utilities** | `frontier_env.sh`, `lux_env.sh`, `check_demo.py`, `package_demo.py`, `restore_demo.py` | Environment activation and demo package helpers. |
