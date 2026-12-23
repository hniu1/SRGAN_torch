# HEADWATER → REFINE 4 km Downscaling Summary & Data Guide (Option A, v1)

**Date:** 2026-12-15  
**Compute Platform:** OLCF Lux (AMD Instinct MI355X `gfx950`, 288 GB HBM3E, Slurm account `geo172`)  
**Repository / Branch:** `refine` (`feat/haoran/headwater-refine-4km-handoff-v1`, 3-channel `(tmin, tmax, prcp)` no-runoff handoff snapshot)  
**Staged Yang / TVA Handoff Package (`geo172`):** `/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1/`  
**Status:** Complete & SHA-256 verified across all 4 HEADWATER Wave-3 (`W3-E`) spatial ensemble packs

---

## 1. Executive Summary — What Was Done

We coupled **HEADWATER** Wave-3 (`W3-E`) 1° sub-seasonal-to-seasonal (S2S) spatial ensemble forecasts to the production 40-year **REFINE** 2-stage Transformer super-resolution cascade (`1° → 0.25° → 1/24°`, ~4 km) over the Eastern US / TVA domain using the **Option A (Daymet Climatology + HEADWATER Anomaly)** protocol:

1. **Why Option A:**
   - The pretrained REFINE Stage 1 & Stage 2 checkpoints jointly ingest and predict 3 daily channels: `(tmin, tmax, prcp)`.
   - HEADWATER outputs 1° multi-week forecast anomalies (`ens_anom`) for `T2m` (defined as the window mean of **00:00 UTC snapshots**, ~7 PM EST / 8 PM EDT in TVA — systematically warmer than 24-hour mean temperature) and cumulative precipitation (`Precip`, mm).
   - Anchoring HEADWATER's temperature anomaly `ens_anom_T` onto a **strictly pre-2019 (1980–2018) Daymet 1° target-window climatology** `(clim_tmin, clim_tmax)` avoids retraining REFINE, eliminates the 00:00 UTC diurnal offset, preserves Daymet's realistic diurnal temperature range (`DTR`), and keeps all inputs on REFINE's exact training distribution:
     - `tmin_1deg = clim_tmin_1deg + ens_anom_T`
     - `tmax_1deg = clim_tmax_1deg + ens_anom_T`
     - `prcp_1deg = max(0, clim_prcp_1deg + ens_anom_P / window_days)` (in `mm/day`; `precip_mode="daymet_anom"`)
   - After passing each ensemble member independently through REFINE Stage 1 (`4×`) and Stage 2 (`6×`, total `24×`) with `cascade_mirror` halos `[8, 32]`, we compute and archive **`tmean = 0.5 * (tmin_4km + tmax_4km)`** (`degC`) and **`prcp`** (`mm/day`).

2. **Strict Member-First Coupling:**
   - Following the HEADWATER–REFINE handoff rules, **every individual ensemble member `m = 0..31`** is downscaled independently to 4 km (never downscaling the 1° ensemble mean).
   - Over the TVA Power Service Area (`11,378` 4 km cells), cosine-latitude-weighted basin averages are integrated inside each 4 km member first, and `[P10, P25, P50, P75, P90]` quantiles are computed across the 32 integrated members.
   - Across the TVA zoom region on `2020-02-15`, single-member 4 km precipitation fields retain **`+32%` sharper spatial gradients** (`0.763` vs `0.576 mm/cell`) than the 32-member 4 km ensemble mean.

3. **Verification & Production Execution on OLCF Lux (`-A geo172`):**
   - **Unit Tests:** `tests/test_headwater_option_a.py` passed **9/9 tests** under Lux `torch-gfx950` + `hw_h5`.
   - **Sub-Domain Equivalence Check (`domain_equivalence_check.json`):** Running REFINE directly on the nested HEADWATER `32×40` Eastern US sub-grid (retaining full-NA normalized coordinates and `cascade_mirror` halos `[8, 32]`) matches full North America `57×129` inference over all `11,378` TVA 4 km cells to **`0.0118 °C` MAE (`tmean`)** and **`0.0158 mm/day` MAE (`prcp`)**, while delivering a ~`6×` speedup.
   - **1-GPU Smoke Job (`483383`):** Completed cleanly in `1.8 min` (`2020-02-15`, 32 members, `122 MiB`).
   - **4-GPU Production Job (`483384`):** Ran all **4 packs in parallel** (1 pack per MI355X GPU) in **`11.5–11.6 min`** wall time (`690–699 s` per arm, exit code `0` for all 4 arms). Total generated: **`4 packs × 172 issues × 32 members = 22,016` 4 km ensemble realizations** plus **`688` Option-A downscaled ERA5 observation maps** for apples-to-apples hindcast verification (`80.8 GiB` total compressed CF-1.8 NetCDF-4).

> **Note on HEADWATER Source Issue Dates:** The 172 weekly issues in all four HEADWATER Wave-3 packs span `2019-01-05` to `2022-11-12` and contain two source archive gaps: `2020-11-14 → 2020-12-19` (4 missing weeks) and `2020-12-26 → 2021-07-03` (26 missing weeks, Jan–Jun 2021). All 172 source issues are preserved 1:1 without interpolation.

---

## 2. Input Data, Model Checkpoints, and Ancillary Files Used

### 2.1 HEADWATER Wave-3 (`W3-E`) 1° Spatial Ensemble Packs
- **Directory:** `/lustre/orion/geo172/proj-shared/water4energy/HEADWATER/runs/wave3_20261206/refine_tva_handoff/`
- **Source Manifest:** `manifest_v1.json` (SHA-256 verified before downscaling)
- **Native Grid & Tensors:** `32 × 40` regular 1° Eastern US / SE-Gulf grid (`lat = [20.5..51.5°N]`, `lon = [255.0..294.0°E]`), `ens_anom (172, 32, 3, 32, 40)` `float16`, `refs (172, 3, 32, 40)`, `obs_anom (172, 3, 32, 40)`, `tva_w_grid (32, 40)`, `issues (172,)`; channels `[0: T2m (K), 1: Precip (mm), 2: TotalRunoff (mm)]`.

| Pack Arm | Source File | Lead Window | Window Length | Source SHA-256 |
| --- | --- | --- | ---: | --- |
| `d15_28_e3sm_ft` | `headwater_32x40_d15_28_e3sm_ft.npz` | Days 15–28 (Weeks 3–4) | 14 days | `355cc6d12cf92dccf780f2b65174577ee5bbdcaab801516a6f01d0d34d7d5955` |
| `d15_44_e3sm_ft` | `headwater_32x40_d15_44_e3sm_ft.npz` | Days 15–44 (Month-Ahead) | 30 days | `68f566f68d3d264a34311ac00f11ba91e3a0ea5a9652debd5f0215815a06d389` |
| `d15_28_era5_ctrl` | `headwater_32x40_d15_28_era5_ctrl.npz` | Days 15–28 (Weeks 3–4) | 14 days | `d018f0ba415ce0479a465e7e5a34beb8fc09e912973cec649e14d3c9b2d92329` |
| `d15_44_era5_ctrl` | `headwater_32x40_d15_44_era5_ctrl.npz` | Days 15–44 (Month-Ahead) | 30 days | `e5a1cd5414cbdc256b3ea78e2656f251aefbe264826675ba7712c88d3c4f9336` |

### 2.2 Daymet_ERA5 1° Daily Climatology (Leak-Free 1980–2018)
- **Source Daily NetCDF Archive (`117` files = 39 strictly pre-2019 years × 3 variables):**
  `/lustre/orion/cli138/proj-shared/7hn/SRGAN_patch_training/daymet/long_record/data/Daymet_ERA5_{tmin,tmax,prcp}_dy_{1980..2018}_1deg.nc`
  (`(365|366, 57, 129)` daily grids over North America; 2019–2022 strictly excluded to prevent hindcast leakage).
- **Precomputed Calendar-Day Cache:**
  `/lustre/orion/proj-shared/cli138/7hn/water4energy/refine/artifacts/headwater_refine_v1/daymet_1deg_doy_clim_1980_2018.npz`
  - Size: `27,969,681` bytes (`26.7 MiB`), shape `clim_cal = (3, 366, 57, 129)` `float32`, indexed by exact `(month, day)`.
  - SHA-256: `fe85dea503629d73a6710113a83a88543dea5ba604ccf8a0c11ccc5b2a22941c`.

### 2.3 REFINE 40-Year Checkpoints, Static Terrain & Grid Reference
- **Base Directory:** `/lustre/orion/proj-shared/cli138/7hn/water4energy/refine/artifacts/long_record_40y_v1/`
- **Training Split Provenance:** Trained on 40 years of daily Daymet_ERA5 (`1980–2019`, `14,610` samples), validated `2020–2021`, tested `2022–2023`; normalization uses `standard` for `tmin`/`tmax` and `log1p_standard` for `prcp`.

| Component | Path (relative to `artifacts/long_record_40y_v1/`) | Resolution / Shape | Size / Params | SHA-256 |
| --- | --- | --- | --- | --- |
| Stage 1 Checkpoint | `stage1/run/best.pt` | `1° (57×129) → 0.25° (228×516)`, `4×` | `56 MiB` (`4,766,283` params) | `5a6f48f3b89867e7c939b1ac0cd7bcc9542fb0eb68552f56b7b3df9bb5ab35c1` |
| Stage 1 Manifest | `stage1/data/manifest.json` | Normalization & static stats | JSON | `dcf27235aeb81d37c421317b4daaead731c80f29c499fc1a7c1eb6221db035a5` |
| Stage 1 Static Inputs | `stage1/data/shared/{elevation,coordinates,valid}_{lr,hr}.npy` | `57×129` & `228×516` | NumPy `.npy` | — |
| Stage 2 Checkpoint | `stage2/run/best.pt` | `0.25° (228×516) → 1/24° (1368×3096)`, `6×` | `61 MiB` (`5,181,483` params) | `983b5e6f1398b839b16222e399cc417acec93a2a054b1ed3f8517b0648840380` |
| Stage 2 Manifest | `stage2/data/manifest.json` | Normalization & static stats | JSON | `bfcc012e3ebeba4159b2ef765ef246224b6b4a0e082185c2b9c4b7c0717c17e7` |
| Stage 2 Static Inputs | `stage2/data/shared/{elevation,coordinates,valid}_{lr,hr}.npy` | `228×516` & `1368×3096` | NumPy `.npy` | — |
| CF-1.8 Grid Reference | `grid_reference_4km.nc` | Nested HEADWATER slice: `lat_1deg[4:36]`, `lon_1deg[76:116]` → `lat[96:864]`, `lon[1824:2784]` (`768×960`) | `129 KiB` | — |

### 2.4 Vector Boundaries
- **TVA Power Service Area:** `/lustre/orion/proj-shared/cli138/7hn/water4energy/refine/assets/boundaries/tva_power_service_area.geojson` (`141 KiB`; rasterized onto the `768×960` 4 km grid → `11,378` interior cells + normalized cosine-latitude weights `tva_w_4km`).
- **State / Province Overlays (plotting only):** `/lustre/orion/proj-shared/cli138/7hn/water4energy/refine/assets/boundaries/ne_50m_admin_1_states_provinces.geojson` (`2.3 MiB`, Natural Earth 1:50m).

---

## 3. Output Storage Paths & Verified File Inventory

### 3.1 Primary Production & Handoff Directory (All 4 Packs — `80.8 GiB` Total)
**Staged Handoff Path (`geo172`, consumed by TVA 52-site `tva_inflow` pipeline):** `/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1/`  
**Original Lux Run Archive (`cli138`):** `/lustre/orion/proj-shared/cli138/7hn/water4energy/refine/artifacts/headwater_refine_v1/`  
**Consolidated Manifest:** `/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1/manifest_v1.json` (tracked copy in [docs/headwater_refine_4km_handoff_v1/manifest_v1.json](headwater_refine_4km_handoff_v1/manifest_v1.json))

| Output NetCDF-4 File | Bytes | Size (GiB) | Wall Time (s) | Verified SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `headwater_refine_4km_d15_28_e3sm_ft.nc` | `21,526,706,063` | `20.05` | `691.27` | `34cd6daff94024d14b0052b9b12e34ed7ae8460dd7fd6b19e9fb99256249e1e4` |
| `headwater_refine_4km_d15_44_e3sm_ft.nc` | `21,482,745,883` | `20.01` | `690.18` | `d1d5cee9a4a6cdf481bab0d613756554220c49314141565649a188d0d5d5af0f` |
| `headwater_refine_4km_d15_28_era5_ctrl.nc` | `21,868,312,942` | `20.37` | `698.54` | `66f1b8ed939f6a5ba3e99fb41c50a9e8753ad96c0dd5b153117f5bbc81138fdc` |
| `headwater_refine_4km_d15_44_era5_ctrl.nc` | `21,850,360,025` | `20.35` | `697.93` | `1596c7c2851e19eab188f14364287cf4957e884914060f8872f44835d9429455` |

Additional metadata & logs stored in the same directory:
- `manifest_v1.json` — consolidated JSON manifest (`schema = "headwater_refine_4km_manifest_v1"`) with SHA-256 checksums, dimensions, and hindcast summaries for all 4 packs.
- `summary_<arm>.json` — per-arm JSON diagnostics (`4` files).
- `domain_equivalence_check.json` — verified sub-domain vs full-NA GPU equivalence metrics.
- `daymet_1deg_doy_clim_1980_2018.npz` — cached leak-free 1980–2018 Daymet 1° calendar-day climatology.
- `run_<arm>-483384.log` — per-GPU execution logs from production Slurm job `483384`.

### 3.2 Supporting Artifacts, Smoke Test, Figures, and Code
- **1-Issue Smoke Pack (`122 MiB`):** `/lustre/orion/proj-shared/cli138/7hn/water4energy/refine/artifacts/headwater_refine_v1_smoke/headwater_refine_4km_d15_28_e3sm_ft.nc` (Slurm job `483383`, issue `2020-02-15`, 32 members).
- **Verified Figures (`.svg` + `.png` + `plot_stats_summary.json`):** `/lustre/orion/proj-shared/cli138/7hn/water4energy/refine/figures/headwater_refine_20261215/`
- **Leadership Briefing Pack (5 Widescreen Slides `.pptx`, 5 `.png`/`.svg`, & Interactive `.html`):** `/lustre/orion/proj-shared/cli138/7hn/water4energy/refine/briefing/headwater_refine_20261215/`
- **Pipeline, Plotting & Slurm Scripts:**
  - `refine/scripts/downscale_headwater_option_a.py` (CLI: `build-clim`, `verify-domain`, `downscale`, `manifest`)
  - `refine/scripts/lux_env.sh` (OLCF Lux `gfx950` ROCm + `hw_h5` environment)
  - `refine/scripts/plot_headwater_refine_4km.py` (reproduces all 4 SVG+PNG figures)
  - `refine/slurm/19a_smoke_headwater_lux.slurm` & `refine/slurm/19_downscale_headwater_lux.slurm`
  - `refine/tests/test_headwater_option_a.py` (9 unit tests)
  - `refine/docs/HEADWATER_REFINE_HANDOFF_LUX_20261214.md` (Lux operator runbook)

---

## 4. Downscaled Output Data Structure (CF-1.8 NetCDF-4 Schema)

Each output `.nc` file is a standard **CF-1.8 NetCDF-4 / HDF5** file (`track_order=True` with HDF5 `DIMENSION_SCALE` and `REFERENCE_LIST` metadata) readable directly by `xarray`, `netCDF4`, and `h5py`.

### 4.1 Dimensions (7)

| Dimension | Length | Description |
| --- | ---: | --- |
| `issue` | `172` | Weekly forecast issue dates `t0` (`2019-01-05` .. `2022-11-12`) |
| `member` | `32` | Calibrated HEADWATER ensemble member index (`0..31`) |
| `lat` | `768` | `1/24°` (~4 km) cell-center latitudes (`20.0208°N` .. `51.9792°N`, south-to-north) |
| `lon` | `960` | `1/24°` (~4 km) cell-center longitudes (`255.0208°E` .. `294.9792°E`, i.e., `104.98°W` .. `65.02°W`) |
| `bnds` | `2` | Lower/upper bound index (`[0, 1]`) for time windows and lat/lon cell edges |
| `quantile` | `5` | Ensemble probability levels `[0.10, 0.25, 0.50, 0.75, 0.90]` |
| `date_strlen` | `10` | Fixed ASCII character length for `YYYY-MM-DD` strings |

### 4.2 Datasets (26 per File)

#### A. Coordinates & Bounds (11 datasets)
| Variable | Shape | Dtype | Units / Values | Description |
| --- | --- | --- | --- | --- |
| `issue` | `(172,)` | `float64` | `days since 1970-01-01 00:00:00` | Forecast issue date (`proleptic_gregorian`) |
| `member` | `(32,)` | `int32` | `0..31` | Ensemble realization index |
| `quantile` | `(5,)` | `float32` | `[0.10, 0.25, 0.50, 0.75, 0.90]` | Quantile probability level |
| `bnds` | `(2,)` | `int32` | `[0, 1]` | Bound dimension coordinate |
| `date_strlen` | `(10,)` | `int32` | `0..9` | String length dimension coordinate |
| `lat` | `(768,)` | `float64` | `degrees_north` | 4 km grid cell centers (`1/24°` spacing) |
| `lon` | `(960,)` | `float64` | `degrees_east` | 4 km grid cell centers (`0..360°E`, `1/24°` spacing) |
| `issue_date` | `(172, 10)` | `S1` | ASCII `YYYY-MM-DD` | Human-readable ISO forecast issue dates |
| `target_window_bnds` | `(172, 2)` | `float64` | `days since 1970-01-01 00:00:00` | Inclusive `[t0 + lead_start, t0 + lead_end]` window bounds |
| `lat_bnds` | `(768, 2)` | `float64` | `degrees_north` | 4 km cell north/south edges |
| `lon_bnds` | `(960, 2)` | `float64` | `degrees_east` | 4 km cell west/east edges |

#### B. Static 4 km Terrain & TVA Basin Geometry (3 datasets)
| Variable | Shape | Dtype | Chunking / Compression | Units | Description |
| --- | --- | --- | --- | --- | --- |
| `elevation_4km` | `(768, 960)` | `float32` | `(256, 320)`, shuffle + zlib L1 | `m` | REFINE `1/24°` DEM surface altitude |
| `tva_mask` | `(768, 960)` | `uint8` | `(256, 320)`, shuffle + zlib L1 | `0 / 1` | TVA Power Service Area mask (`11,378` active cells) |
| `tva_w_4km` | `(768, 960)` | `float32` | `(256, 320)`, shuffle + zlib L1 | `1` (sums to `1.0`) | Normalized cosine-latitude area weights over TVA |

#### C. Primary 4 km Gridded Forecast & Validation Fields (4 datasets)
| Variable | Shape | Dtype | Chunking / Compression | Units | Description |
| --- | --- | --- | --- | --- | --- |
| `tmean` | `(172, 32, 768, 960)` | `float32` | `(1, 1, 256, 320)`, shuffle + zlib L1 | `degC` | Downscaled window-mean 2m air temperature (`0.5 * (tmin_4km + tmax_4km)`) |
| `prcp` | `(172, 32, 768, 960)` | `float32` | `(1, 1, 256, 320)`, shuffle + zlib L1 | **`mm/day`** | Downscaled window-mean precipitation rate — **multiply by `window_days` (`14` or `30`) for cumulative window total in `mm`** |
| `obs_tmean` | `(172, 768, 960)` | `float32` | `(1, 256, 320)`, shuffle + zlib L1 | `degC` | Option-A downscaled ERA5 `obs_anom` temperature (for apples-to-apples verification) |
| `obs_prcp` | `(172, 768, 960)` | `float32` | `(1, 256, 320)`, shuffle + zlib L1 | **`mm/day`** | Option-A downscaled ERA5 `obs_anom` precipitation rate (multiply by `window_days` for `mm`) |

> **Chunk Layout Optimization:** Chunking `(1, 1, 256, 320)` allows fast single-issue / single-member spatial reads or regional TVA sub-box slicing (e.g., reading all 32 members over TVA for one issue takes `< 1 s`) without decompressing the entire 20 GiB cube.

#### D. Pre-Computed Member-First TVA Basin Time Series & Quantiles (8 datasets)
| Variable | Shape | Dtype | Units | Description |
| --- | --- | --- | --- | --- |
| `tva_tmean_members` | `(172, 32)` | `float32` | `degC` | Member-first 4 km TVA area-weighted mean temperature |
| `tva_prcp_rate_members` | `(172, 32)` | `float32` | `mm/day` | Member-first 4 km TVA area-weighted mean precipitation rate |
| `tva_prcp_total_mm_members` | `(172, 32)` | `float32` | `mm` | Member-first 4 km TVA cumulative window precipitation (`rate × window_days`) |
| `tva_hw_runoff_total_mm_members` | `(172, 32)` | `float32` | `mm` | HEADWATER 1° TVA cumulative total runoff (carried alongside for hydrological linkage) |
| `tva_tmean_quantiles` | `(172, 5)` | `float32` | `degC` | TVA 4 km temperature quantiles `[P10, P25, P50, P75, P90]` across the 32 members |
| `tva_prcp_total_mm_quantiles` | `(172, 5)` | `float32` | `mm` | TVA 4 km cumulative precip quantiles `[P10, P25, P50, P75, P90]` across the 32 members |
| `tva_obs_tmean` | `(172,)` | `float32` | `degC` | 4 km TVA area-weighted temperature of Option-A downscaled ERA5 obs |
| `tva_obs_prcp_total_mm` | `(172,)` | `float32` | `mm` | 4 km TVA cumulative precipitation of Option-A downscaled ERA5 obs |

### 4.3 Global Attributes (13)
Every `.nc` file carries: `Conventions="CF-1.8"`, `title`, `source`, `arm`, `horizon`, `lead_start_day`, `lead_end_day`, `window_days`, `precip_mode="daymet_anom"`, `inference_domain="headwater"`, `member_aggregation_rule`, `status="complete"`, and a machine-readable JSON `provenance` string recording every input pack SHA-256, Daymet climatology cache path/years, Stage 1 & Stage 2 checkpoint/manifest SHA-256s, `cascade_halos=[8, 32]`, and script SHA-256.

---

## 5. Validation Metrics & Visual Verification

### 5.1 Four-Pack 4 km TVA Hindcast Summary (172 Weekly Issues, 2019–2022)

Evaluated member-first over all `11,378` 4 km TVA cells against the identically Option-A downscaled ERA5 `obs_anom`:

| Pack Arm | Window | TVA `tmean` 80% `[P10,P90]` Cov | TVA `tmean` Mean MAE | TVA `prcp` 80% `[P10,P90]` Cov | TVA `prcp` Mean MAE | TVA `prcp` Anom `r` | Daymet vs ERA5 Clim Precip (TVA) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `d15_28_e3sm_ft` | 14d (Days 15–28) | **81.98%** | `1.75 °C` | `70.93%` | `24.45 mm` | `+0.104` | `52.78` vs `48.43 mm` |
| `d15_44_e3sm_ft` | 30d (Days 15–44) | **80.81%** | `1.39 °C` | `68.60%` | `38.28 mm` | `+0.139` | `113.20` vs `103.84 mm` |
| `d15_28_era5_ctrl` | 14d (Days 15–28) | `70.35%` | `1.74 °C` | **76.74%** | `24.19 mm` | `+0.070` | `52.78` vs `48.43 mm` |
| `d15_44_era5_ctrl` | 30d (Days 15–44) | `69.19%` | `1.42 °C` | **76.16%** | `38.11 mm` | `+0.191` | `113.20` vs `103.84 mm` |

*Notes:*
- `E3SM-FT` achieves near-exact nominal 80% coverage on 4 km TVA temperature (`82.0%` at d15–28, `80.8%` at d15–44).
- Daymet 1980–2018 TVA precipitation climatology is ~9.0% wetter than ERA5 (`52.78` vs `48.43 mm` per 14 days; `113.20` vs `103.84 mm` per 30 days), reflecting Daymet's gauge-anchored Appalachian orographic precipitation representation.
- Sub-seasonal anomaly correlation at Weeks 3–4 / Month-Ahead is positive across all 4 arms for precipitation (`r = +0.070` to `+0.191`).

### 5.2 Figure 1 — 1° HEADWATER Input vs. 4 km REFINE Downscaled Fields (`2020-02-15`, Days 15–28)
Representative P50 member (`#10`, TVA `tmean = 10.83 °C`, 14-day `prcp = 55.8 mm`). The 24× REFINE cascade transforms coarse `32×40` 1° blocks into physically coherent `768×960` 4 km structure, resolving Blue Ridge / Great Smoky Mountains cooling (`2.3–18.9 °C` across the TVA zoom) and Appalachian orographic precipitation enhancement (peak `126 mm`).

![Figure 1: 1-deg HEADWATER to 4 km REFINE spatial comparison](../figures/headwater_refine_20261215/fig1_1deg_to_4km_spatial_comparison_20200215.png)

### 5.3 Figure 2 — Member-First 4 km Ensemble Scenarios & Spatial Uncertainty Over TVA (`2020-02-15`)
Comparing individually downscaled P10 (`#11`, `40.5 mm`), P50 (`#10`, `55.8 mm`), and P90 (`#12`, `69.9 mm`) members against the 32-member 4 km ensemble mean (`55.5 mm`) demonstrates why member-first downscaling is essential: individual 4 km members retain `+32%` sharper precipitation gradients (`0.76` vs `0.58 mm/cell`) and realistic wet-tail storm placements for TVA reservoir flood stress testing, while yielding calibrated spatial `P90 - P10` uncertainty maps (precip spread up to `91 mm`; temperature spread `3.3–7.1 °C`).

![Figure 2: 4 km ensemble members and spatial uncertainty maps](../figures/headwater_refine_20261215/fig2_ensemble_members_and_spread_20200215.png)

### 5.4 Figure 4 — 4-Pack Calibration Comparison & 4 km Appalachian Terrain Lapse-Rate Verification
Left: 80% `[P10, P90]` empirical coverage across all 4 production packs (`22,016` realizations). Right: Across all `11,378` 4 km TVA cells (`41.1–1362.2 m` elevation), the downscaled 4 km `tmean` exhibits a physically realistic topographic cooling lapse rate of **`-5.08 °C / km`** (`r = -0.432`, consistent with moist-to-standard atmospheric lapse rates ~`-5.0` to `-6.5 °C/km`).

![Figure 4: 4-pack calibration summary and 4 km elevation lapse-rate check](../figures/headwater_refine_20261215/fig4_all_4_packs_calibration_and_orography.png)

---

## 6. Python Loading Recipes

### 6.1 Fast Slicing with `h5py` (Works Natively on OLCF Lux via `source scripts/lux_env.sh`)

```python
import h5py
import numpy as np

nc_path = (
    "/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1/"
    "headwater_refine_4km_d15_28_e3sm_ft.nc"
)

with h5py.File(nc_path, "r") as f:
    window_days = int(f.attrs["window_days"])  # 14 (or 30 for d15_44)
    issues = [b"".join(row).decode("ascii") for row in f["issue_date"][:]]
    t_idx = issues.index("2020-02-15")

    # 1. Pre-computed member-first TVA basin series (instant read)
    tva_tmean_32 = f["tva_tmean_members"][t_idx]            # (32,) degC
    tva_prcp_mm_32 = f["tva_prcp_total_mm_members"][t_idx]  # (32,) mm over window
    tva_prcp_q = f["tva_prcp_total_mm_quantiles"][t_idx]    # [P10, P25, P50, P75, P90] mm

    # 2. Single 4 km member full Eastern US map (768 x 960)
    m_p50 = int(np.argsort(tva_prcp_mm_32)[16])
    tmean_4km = f["tmean"][t_idx, m_p50]                    # (768, 960) degC
    prcp_total_mm_4km = f["prcp"][t_idx, m_p50] * window_days  # (768, 960) cumulative mm
    lat = f["lat"][:]                                       # (768,) degrees_north
    lon = f["lon"][:]                                       # (960,) degrees_east (0..360)
    tva_w = f["tva_w_4km"][:]                               # (768, 960), sums to 1.0
```

### 6.2 Standard Analysis with `xarray` (Workstations / Analysis Environments)

```python
import xarray as xr

ds = xr.open_dataset(
    "/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1/"
    "headwater_refine_4km_d15_44_e3sm_ft.nc",
    chunks={"issue": 1, "member": 1},
)
window_days = int(ds.attrs["window_days"])  # 30
prcp_window_mm = ds["prcp"] * window_days   # Convert mm/day -> cumulative 30-day mm

# Member-first TVA P10 / P50 / P90 range across all 172 issues:
tva_prcp_q = ds["tva_prcp_total_mm_quantiles"]  # dims: (issue, quantile)
```
