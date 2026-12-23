# HEADWATER → REFINE 4 km Downscaling Pipeline (Option A) on OLCF Lux

**Date:** 14 December 2026  
**Scope:** End-to-end 2-stage buffered REFINE downscaling (`1° → 0.25° → 1/24°`, ~4 km; 3-channel `(tmin, tmax, prcp)`, no runoff channel) of all 4 SHA-256-verified HEADWATER Wave-3 (`W3-E`) spatial ensemble packs (`172` weekly issues × `32` calibrated members = `5,504` realizations per pack; `22,016` total) for downstream TVA 52-site inflow handoff.  
**Staged Handoff Directory (`geo172`):** `/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1/`

---

## 1. Option A Coupling Contract

HEADWATER Wave-3 packs (`/lustre/orion/geo172/proj-shared/water4energy/HEADWATER/runs/wave3_20261206/refine_tva_handoff/`) store 14-day (`d15_28`) and 30-day (`d15_44`) anomalies (`ens_anom`) around ERA5 DOY climatology (`refs`) for `[T2m (00:00 UTC mean, K), Precip (window total, mm), TotalRunoff (mm)]` on a `32×40` `1°` grid (`lat 20.5..51.5°N`, `lon 255.0..294.0°E`).

Because the 40-year production REFINE cascade (`artifacts/long_record_40y_v1/`) expects `[tmin (degC), tmax (degC), prcp (mm/day)]` on the nested Daymet_ERA5 `1°` grid:

1. **Leak-Free Daymet `1°` Climatology (`1980–2018`):** Built once across `1980–2018` (strictly preceding HEADWATER's `2019–2022` test hindcasts), indexed by exact calendar `(month, day)` (no leap-year drift), and cached in `daymet_1deg_doy_clim_1980_2018.npz`.
2. **Sub-Degree Bilinear Regridding:** HEADWATER `(lat 20.5..51.5, lon 255.0..294.0)` is bilinearly regridded onto REFINE's nested `1°` sub-grid `lat_1deg[4:36]` (`20.4792..51.4792°N`) × `lon_1deg[76:116]` (`255.4792..294.4792°E`), correcting the `0.48°` longitude center offset.
3. **Option A Input Synthesis (Individual Members `m = 0..31` — Never Ensemble Mean):**
   - For each issue date `t0`, average Daymet `1°` climatology over the exact forecast window `[t0+15 .. t0+28]` or `[t0+15 .. t0+44]`:
     - `tmin_in = tmin_daymet_clim(window) + ens_anom_T`
     - `tmax_in = tmax_daymet_clim(window) + ens_anom_T`
     - `prcp_in = max(0, prcp_daymet_clim(window) + ens_anom_P / window_days)` *(default `--precip-mode daymet_anom`; also supports `daymet_ratio` and `headwater_direct`)*
   - Season embedding uses the **target window midpoint date** (`t0 + 21d` or `t0 + 29d`).
4. **Buffered 2-Stage Inference (`cascade_mirror`):** Runs `stage1/run/best.pt` (`4×`, `halo=8`) → `stage2/run/best.pt` (`6×`, `halo=32` → crop `192`), preserving exact NA-normalized static coordinates on the `32×40 → 768×960` domain, enforces `tmin <= tmax` & `prcp >= 0`, and computes `tmean = 0.5 * (tmin_4km + tmax_4km)`.
5. **Member-First TVA Aggregation:** Rasterizes `assets/boundaries/tva_power_service_area.geojson` onto the `768×960` `4 km` grid, integrates each member spatially **first** using cosine-latitude weights (`tva_w_4km`), and then computes `[P10, P25, P50, P75, P90]` quantiles across the 32 members.

---

## 2. Running on OLCF Lux

From `/lustre/orion/proj-shared/cli138/7hn/water4energy/refine`:

### Step 1 — Run Unit Tests on Login Node
```bash
source scripts/lux_env.sh
"${PYTHON_BIN}" -m unittest tests/test_headwater_option_a.py -v
```

### Step 2 — Preflight Slurm Directives (`--test-only`)
```bash
sbatch --test-only slurm/19a_smoke_headwater_lux.slurm
sbatch --test-only slurm/19_downscale_headwater_lux.slurm
```
*(If your Lux allocation uses `cli138` instead of `geo172`, pass `-A cli138` to `sbatch`.)*

### Step 3 — Fast 1-GPU Smoke Test (~2–4 min)
Builds the `1980–2018` Daymet climatology cache, verifies `32×40` sub-domain vs. full-NA (`57×129`) equivalence over TVA, and downscales Dali's `2020-02-15` case across all 32 members:
```bash
sbatch slurm/19a_smoke_headwater_lux.slurm
```

### Step 4 — Full Production Run (All 4 Packs × 172 Issues × 32 Members on 4 MI355X GPUs)
Runs one pack per GPU in parallel (`~10–15 min` expected walltime; `01:30:00` limit) and writes CF-1.8 NetCDF-4 packs + SHA-256 `manifest_v1.json` into `artifacts/headwater_refine_v1/` (override destination via `HW_REFINE_OUT_DIR`):
```bash
sbatch slurm/19_downscale_headwater_lux.slurm
```

*(Optional: to write directly into the shared `geo172` handoff directory, run `HW_REFINE_OUT_DIR=/lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1 sbatch slurm/19_downscale_headwater_lux.slurm`.)*

---

## 3. Downstream CF-1.8 NetCDF-4 Output Schema

Each output file `headwater_refine_4km_<arm>.nc` (`~12–16 GB` zlib-compressed; `~50–65 GB` total across all 4 packs) contains:

| Variable | Dimensions | Units | Description |
|---|---|---|---|
| `tmean` | `(issue=172, member=32, lat=768, lon=960)` | `degC` | Downscaled 4 km window-mean 2m air temperature (`0.5*(tmin+tmax)`) |
| `prcp` | `(issue=172, member=32, lat=768, lon=960)` | `mm/day` | Downscaled 4 km mean precipitation rate (`× window_days` = cumulative `mm`) |
| `obs_tmean`, `obs_prcp` | `(issue=172, lat=768, lon=960)` | `degC`, `mm/day` | Option-A downscaled ERA5 `obs_anom` for 4 km hindcast validation |
| `tva_mask`, `tva_w_4km`, `elevation_4km` | `(lat=768, lon=960)` | `1`, `1`, `m` | TVA Power Service Area mask, normalized cosine-lat weights, and 4 km DEM |
| `tva_tmean_members`, `tva_prcp_total_mm_members` | `(issue=172, member=32)` | `degC`, `mm` | Member-first 4 km TVA basin series |
| `tva_hw_runoff_total_mm_members` | `(issue=172, member=32)` | `mm` | Carried-over HEADWATER `1°` TVA cumulative runoff per member |
| `tva_tmean_quantiles`, `tva_prcp_total_mm_quantiles` | `(issue=172, quantile=5)` | `degC`, `mm` | Member-first TVA `[P10, P25, P50, P75, P90]` ranges |
| `issue`, `issue_date`, `target_window_bnds`, `lat`, `lon`, `lat_bnds`, `lon_bnds` | 1D / 2D | CF-1.8 | Forecast initialization times, target window bounds, and exact 1/24° cell coordinates |
