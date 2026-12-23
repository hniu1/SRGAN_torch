# HEADWATER → REFINE 4 km Downscaled Handoff Package (v1, Option A)

**Package Path:** `/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1`  
**Date:** 2026-12-15  
**Prepared by:** REFINE Downscaling Team (`@hniu1`)  
**Total Size:** `80.8 GiB` (4 CF-1.8 NetCDF-4 packs + figures + provenance metadata)  
**Integrity Check:** `cd /lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1 && sha256sum -c SHA256SUMS.txt`

---

## 1. Package Contents

```text
headwater_refine_4km_handoff_v1/
├── README.md                                  # This handoff guide, schema & Python recipes
├── manifest_v1.json                           # Machine-readable manifest with SHA-256 digests & metrics
├── SHA256SUMS.txt                             # Standard sha256sum verification file
├── headwater_refine_4km_d15_28_e3sm_ft.nc     # 20.05 GiB — PRIMARY Weeks 3-4 (Days 15-28, E3SM-FT)
├── headwater_refine_4km_d15_44_e3sm_ft.nc     # 20.01 GiB — PRIMARY Month-Ahead (Days 15-44, E3SM-FT)
├── headwater_refine_4km_d15_28_era5_ctrl.nc   # 20.37 GiB — Baseline Weeks 3-4 (Days 15-28, ERA5-Ctrl)
├── headwater_refine_4km_d15_44_era5_ctrl.nc   # 20.35 GiB — Baseline Month-Ahead (Days 15-44, ERA5-Ctrl)
├── figures/                                   # 3 verified technical plots (.png + .svg) + stats JSON
│   ├── fig1_1deg_to_4km_spatial_comparison_20200215.{png,svg}
│   ├── fig2_ensemble_members_and_spread_20200215.{png,svg}
│   ├── fig4_all_4_packs_calibration_and_orography.{png,svg}
│   └── plot_stats_summary.json
├── leadership_briefing/                       # Executive 5-slide .pptx + interactive .html explorer
│   ├── HEADWATER_REFINE_4km_Leadership_Briefing_20261215.pptx
│   ├── HEADWATER_REFINE_4km_Interactive_Explorer.html
│   └── figures/slide{1..5}_*.{png,svg}
└── metadata/                                  # Per-arm diagnostics, domain check & 1-deg Daymet climatology
    ├── summary_d15_28_e3sm_ft.json
    ├── summary_d15_44_e3sm_ft.json
    ├── summary_d15_28_era5_ctrl.json
    ├── summary_d15_44_era5_ctrl.json
    ├── domain_equivalence_check.json
    └── daymet_1deg_doy_clim_1980_2018.npz     # 26.7 MiB — Leak-free 1980-2018 1-deg Daymet baseline
```

---

## 2. Overview of What Was Downscaled

All four SHA-256-verified **HEADWATER Wave-3 (`W3-E`)** 1° spatial diffusion ensembles (`32×40` Eastern US / SE-Gulf grid) were downscaled **member-by-member** (`M = 32` realizations per issue) to **`1/24°` (~4 km, `768×960`)** via the 40-year **REFINE** 2-stage Transformer cascade (`1° → 0.25° [4×] → 1/24° [6×]`, total `24×`, `cascade_mirror` halos `[8, 32]`) on OLCF Lux (AMD MI355X GPUs, Slurm job `483384`):

- **Option A Coupling Method:** HEADWATER 1° anomalies (`ens_anom` for `T2m` and `Precip`) are anchored onto a strictly pre-2019 (`1980–2018`) **Daymet 1°** target-window `(tmin, tmax, prcp)` climatology (`tmin/tmax = clim + ens_anom_T`, `prcp = max(0, clim + ens_anom_P / window_days)`), downscaled jointly through REFINE Stage 1 & Stage 2, and archived as **`tmean = 0.5 * (tmin_4km + tmax_4km)` (`degC`)** and **`prcp` (`mm/day`)**. Anchoring to Daymet avoids retraining REFINE and removes the 00:00 UTC snapshot diurnal offset present in HEADWATER's raw `T2m`.
- **Member-First Rule Preserved:** All `32` ensemble members are downscaled individually (never downscaling the 1° ensemble mean). Over TVA, single-member 4 km precipitation maps retain **`+32%` sharper spatial gradients** (`0.763` vs. `0.576 mm/cell`) than the 32-member 4 km mean, and basin quantiles `[P10, P25, P50, P75, P90]` are computed *after* integrating each member spatially over the `11,378` 4 km TVA cells.
- **Temporal Coverage (Matches HEADWATER Source 1:1):** Each pack contains **`172` weekly Saturday forecast issue dates (`2019-01-05` to `2022-11-12`)**: `52` in 2019, `48` in 2020, `26` in 2021, and `46` in 2022. Two source archive gaps from HEADWATER (`2020-11-14 → 2020-12-19`, 4 missing weeks; and `2020-12-26 → 2021-07-03`, 26 missing weeks / Jan–Jun 2021) are preserved unmodified.
- **Window Averages (Not Daily Time Series):** Each weekly issue `t0` stores 32 4 km maps representing the **14-day mean** (`Days 15–28`, `window_days = 14`) or **30-day mean** (`Days 15–44`, `window_days = 30`) ahead of `t0`. **Multiply `prcp` (`mm/day`) by `window_days` (`14` or `30`) to obtain cumulative window precipitation in `mm`.**

---

## 3. Pack Inventory & 4 km TVA Verification Summary

| File | Role | Lead Window | Size (GiB) | TVA `tmean` 80% Cov (MAE) | TVA `prcp` 80% Cov (MAE) | SHA-256 Prefix |
| --- | --- | --- | ---: | --- | --- | --- |
| **`headwater_refine_4km_d15_28_e3sm_ft.nc`** | **Primary Weeks 3–4** | Days 15–28 (`14d`) | `20.05` | **`82.0%`** (`1.75 °C`) | `70.9%` (`24.5 mm`) | `34cd6daff940...` |
| **`headwater_refine_4km_d15_44_e3sm_ft.nc`** | **Primary Month-Ahead** | Days 15–44 (`30d`) | `20.01` | **`80.8%`** (`1.39 °C`) | `68.6%` (`38.3 mm`) | `d1d5cee9a4a6...` |
| `headwater_refine_4km_d15_28_era5_ctrl.nc` | Baseline Weeks 3–4 | Days 15–28 (`14d`) | `20.37` | `70.3%` (`1.74 °C`) | **`76.7%`** (`24.2 mm`) | `66f1b8ed939f...` |
| `headwater_refine_4km_d15_44_era5_ctrl.nc` | Baseline Month-Ahead | Days 15–44 (`30d`) | `20.35` | `69.2%` (`1.42 °C`) | **`76.2%`** (`38.1 mm`) | `1596c7c2851e...` |

*Key physical checks:*
- **4 km Appalachian Lapse Rate:** `-5.08 °C / km` (`r = -0.432`, elevation `41.1–1,362.2 m` across all `11,378` TVA 4 km cells).
- **Sub-Domain Equivalence:** `32×40` buffered inference matches full North America (`57×129`) over TVA to `0.0118 °C` MAE (`tmean`) and `0.0158 mm/day` MAE (`prcp`) (see `metadata/domain_equivalence_check.json`).

---

## 4. CF-1.8 NetCDF-4 Data Structure (7 Dimensions, 26 Datasets)

Every `.nc` file is CF-1.8 compliant NetCDF-4 / HDF5 (`track_order=True`, standard HDF5 `DIMENSION_SCALE`), readable with `xarray`, `netCDF4`, or `h5py`.

- **Dimensions:** `issue = 172`, `member = 32`, `lat = 768` (`20.0208°N .. 51.9792°N`), `lon = 960` (`255.0208°E .. 294.9792°E`, i.e., `104.98°W .. 65.02°W`), `bnds = 2`, `quantile = 5` (`[0.10, 0.25, 0.50, 0.75, 0.90]`), `date_strlen = 10`.
- **Primary 4 km Gridded Fields** (chunked `(1, 1, 256, 320)` / `(1, 256, 320)`, shuffle + zlib L1, `fill_value = NaN`):
  - `tmean (172, 32, 768, 960)` `float32` — `degC`, window-mean 2m temperature (`0.5 * (tmin + tmax)`)
  - `prcp (172, 32, 768, 960)` `float32` — **`mm/day`**, window-mean precip rate (**multiply by `window_days` for cumulative `mm`**)
  - `obs_tmean (172, 768, 960)` `float32` — `degC`, Option-A downscaled ERA5 `obs_anom` temperature (validation)
  - `obs_prcp (172, 768, 960)` `float32` — **`mm/day`**, Option-A downscaled ERA5 `obs_anom` precip rate (validation)
- **Static 4 km Geometry (`(768, 960)`):** `elevation_4km` (`m`), `tva_mask` (`uint8`, `11,378` TVA cells), `tva_w_4km` (`float32`, cosine-latitude weights summing to `1.0`).
- **Pre-Computed Member-First TVA Series & Quantiles:**
  - `tva_tmean_members (172, 32)` (`degC`), `tva_prcp_rate_members (172, 32)` (`mm/day`), `tva_prcp_total_mm_members (172, 32)` (`mm`), `tva_hw_runoff_total_mm_members (172, 32)` (`mm`, carried from HEADWATER 1° runoff for hydrology linkage)
  - `tva_tmean_quantiles (172, 5)` (`degC`), `tva_prcp_total_mm_quantiles (172, 5)` (`mm`) for `[P10, P25, P50, P75, P90]`
  - `tva_obs_tmean (172,)` (`degC`), `tva_obs_prcp_total_mm (172,)` (`mm`)
- **Coordinates & Bounds (11):** `issue`, `issue_date (172, 10)` (`S1` ASCII `YYYY-MM-DD`), `target_window_bnds (172, 2)`, `member`, `quantile`, `lat`, `lon`, `lat_bnds`, `lon_bnds`, `bnds`, `date_strlen`.
- **Global Attributes (13):** `Conventions="CF-1.8"`, `arm`, `horizon`, `lead_start_day`, `lead_end_day`, `window_days`, `precip_mode`, `inference_domain`, `member_aggregation_rule`, `status="complete"`, `provenance` (JSON with all input pack & model checkpoint SHA-256 digests).

---

## 5. Quick-Start Python Loading Recipes

### Option 1: `xarray` (Standard Python Environments)
```python
import xarray as xr

ds = xr.open_dataset(
    "/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1/"
    "headwater_refine_4km_d15_28_e3sm_ft.nc",
    chunks={"issue": 1, "member": 1},
)
window_days = int(ds.attrs["window_days"])     # 14 (or 30 for d15_44)
prcp_window_mm = ds["prcp"] * window_days      # (172, 32, 768, 960) cumulative mm
tva_prcp_q = ds["tva_prcp_total_mm_quantiles"] # (172, 5) [P10, P25, P50, P75, P90] mm
```

### Option 2: `h5py` (Zero NetCDF-C Dependency, e.g., OLCF Lux `torch-gfx950` + `hw_h5`)
```python
import h5py
import numpy as np

nc_path = (
    "/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1/"
    "headwater_refine_4km_d15_28_e3sm_ft.nc"
)
with h5py.File(nc_path, "r") as f:
    window_days = int(f.attrs["window_days"])
    issues = [b"".join(row).decode("ascii") for row in f["issue_date"][:]]
    t_idx = issues.index("2020-02-15")

    # Instant pre-computed member-first TVA basin series
    tva_prcp_mm_32 = f["tva_prcp_total_mm_members"][t_idx]  # (32,) mm
    m_p50 = int(np.argsort(tva_prcp_mm_32)[16])

    # Single 4 km member full Eastern US map (768 x 960)
    tmean_4km = f["tmean"][t_idx, m_p50]                      # degC
    prcp_mm_4km = f["prcp"][t_idx, m_p50] * window_days       # cumulative mm
    lat, lon, tva_w = f["lat"][:], f["lon"][:], f["tva_w_4km"][:]
```

---

## 6. Verification Figures Included in `figures/`

![Figure 1: 1-deg to 4 km spatial comparison](../../figures/headwater_refine_20261215/fig1_1deg_to_4km_spatial_comparison_20200215.png)
![Figure 2: 4 km ensemble scenarios and spatial uncertainty](../../figures/headwater_refine_20261215/fig2_ensemble_members_and_spread_20200215.png)
![Figure 4: 4-pack calibration and 4 km terrain lapse-rate check](../../figures/headwater_refine_20261215/fig4_all_4_packs_calibration_and_orography.png)

---

## 7. Upstream Input Provenance

- **HEADWATER Source Packs:** `/lustre/orion/geo172/proj-shared/water4energy/HEADWATER/runs/wave3_20261206/refine_tva_handoff/headwater_32x40_{d15_28,d15_44}_{e3sm_ft,era5_ctrl}.npz`
- **Daymet 1° Climatology (1980–2018):** Built from `117` daily NetCDF files (`Daymet_ERA5_{tmin,tmax,prcp}_dy_{1980..2018}_1deg.nc`), cached in `metadata/daymet_1deg_doy_clim_1980_2018.npz` (SHA-256 `fe85dea503629d73a6710113a83a88543dea5ba604ccf8a0c11ccc5b2a22941c`).
- **REFINE 40-Year Checkpoints:**
  - Stage 1 (`4×`, `1° → 0.25°`): `best.pt` SHA-256 `5a6f48f3b89867e7c939b1ac0cd7bcc9542fb0eb68552f56b7b3df9bb5ab35c1`
  - Stage 2 (`6×`, `0.25° → 1/24°`): `best.pt` SHA-256 `983b5e6f1398b839b16222e399cc417acec93a2a054b1ed3f8517b0648840380`
- **TVA Boundary:** `tva_power_service_area.geojson` (`11,378` rasterized 4 km cells inside `768×960`).
