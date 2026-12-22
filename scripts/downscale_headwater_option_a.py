#!/usr/bin/env python3
"""Downscale HEADWATER 1-deg 32-member spatial ensemble packs to 1/24-deg (~4 km) via REFINE (Option A).

Option A (Daymet 1-deg Climatology + HEADWATER Anomaly Anchoring):
  HEADWATER's Wave-3 spatial packs store 14-day (d15_28) and 30-day (d15_44) window
  forecasts of [T2m (00:00 UTC mean, K), Precip (window total, mm), TotalRunoff (mm)]
  as anomalies (`ens_anom`) around ERA5 DOY climatology (`refs`).

  Because the production 40-year REFINE cascade (1 deg -> 0.25 deg -> 1/24 deg) expects
  3 daily channels [tmin (degC), tmax (degC), prcp (mm/day)] on the Daymet_ERA5 domain:
    1. Build (and cache) a leak-free 1980-2018 Daymet_ERA5 1-deg calendar-day climatology
       (strictly preceding HEADWATER's 2019-2022 hindcast issues).
    2. Bilinearly regrid HEADWATER's (32, 40) anomalies (lat 20.5..51.5, lon 255.0..294.0)
       onto REFINE's nested 1-deg Eastern US sub-grid (lat_1deg[4:36], lon_1deg[76:116]),
       eliminating the 0.48-deg longitude center offset.
    3. For each weekly issue date t0 and each individual calibrated member m = 0..31
       (NEVER the ensemble mean alone), anchor HEADWATER's anomaly onto the exact
       target-window Daymet 1-deg climatology:
           tmin_in = tmin_daymet_clim(window) + ens_anom_T
           tmax_in = tmax_daymet_clim(window) + ens_anom_T
           prcp_in = max(0, prcp_daymet_clim(window) + ens_anom_P / window_days)
       (alternative --precip-mode options: daymet_ratio, headwater_direct).
    4. Run the buffered 2-stage REFINE cascade (cascade_mirror: stage1 halo=8, stage2 halo=32)
       on GPU, enforce tmin <= tmax and prcp >= 0, and compute:
           tmean_4km = 0.5 * (tmin_4km + tmax_4km)  [degC]
           prcp_4km  = prcp_4km                     [mm/day]
    5. Save CF-1.8 NetCDF-4 on the HEADWATER 32x40 domain (768x960 at 1/24 deg ~4 km)
       including rasterized TVA Power Service Area mask/area weights, downscaled ERA5
       validation fields (`obs_tmean`, `obs_prcp`), and member-first TVA basin quantiles.

Designed for OLCF Lux (AMD MI355X, torch-gfx950 + hw_h5) as well as Frontier/Riker:
automatically uses `netCDF4` when installed and falls back cleanly to CF-1.8
NetCDF-4-compliant `h5py` (`track_order=True` + HDF5 dimension scales).
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HANDOFF_DIR = Path(
    "/lustre/orion/geo172/proj-shared/water4energy/HEADWATER/runs/wave3_20261206/refine_tva_handoff"
)
DEFAULT_TRAINING_DIR = ROOT / "artifacts/long_record_40y_v1"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts/headwater_refine_v1"
DEFAULT_TVA_GEOJSON = ROOT / "assets/boundaries/tva_power_service_area.geojson"
FALLBACK_DAYMET_ROOT = Path("/lustre/orion/cli138/proj-shared/dr6/NA-Downscaling/data")

NAMES = ("tmin", "tmax", "prcp")
ALL_ARMS = (
    "d15_28_e3sm_ft",
    "d15_44_e3sm_ft",
    "d15_28_era5_ctrl",
    "d15_44_era5_ctrl",
)
HORIZON_WINDOWS: dict[str, tuple[int, int]] = {
    "d15_28": (15, 28),
    "d15_44": (15, 44),
}

# Exact HEADWATER 32x40 (lat 20.5..51.5, lon 255..294) sub-domain inside REFINE NA (57x129).
# Both 32 and 40 are exact multiples of SwinV2's 8x8 attention window.
HW_ROW_START, HW_ROW_STOP = 4, 36    # lat_1deg[4:36]  = 20.4792 .. 51.4792 N (32 cells)
HW_COL_START, HW_COL_STOP = 76, 116  # lon_1deg[76:116] = 255.4792 .. 294.4792 E (40 cells)
STAGE1_SCALE = 4
STAGE2_SCALE = 6
TOTAL_SCALE = STAGE1_SCALE * STAGE2_SCALE  # 24
CASCADE_HALOS = (8, 32)  # validated cascade_mirror halos on Stage-1 and Stage-2 input grids
QUANTILES = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=np.float32)

# Canonical 366-day calendar table (reference leap year 2000: Jan 1 .. Dec 31 including Feb 29).
_REF_YEAR = 2000
_MD_TO_CALIDX: dict[tuple[int, int], int] = {}
_CALIDX_TO_MD: list[tuple[int, int]] = []
for _i in range(366):
    _d = date(_REF_YEAR, 1, 1) + timedelta(days=_i)
    _MD_TO_CALIDX[(_d.month, _d.day)] = _i
    _CALIDX_TO_MD.append((_d.month, _d.day))


# ---------------------------------------------------------------------------
# General helpers & calendar math (pure NumPy / stdlib — testable without GPU)
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def arm_to_horizon(arm: str) -> str:
    for h in HORIZON_WINDOWS:
        if arm.startswith(h):
            return h
    raise ValueError(f"Cannot infer lead horizon from arm {arm!r}; expected prefix in {tuple(HORIZON_WINDOWS)}")


def calendar_index(d: date) -> int:
    """Return 0..365 calendar-day index (Feb 29 = 59; Mar 1 = 60 in ALL years)."""
    return _MD_TO_CALIDX[(d.month, d.day)]


def target_window_dates(issue_iso: str, lead_start: int, lead_end: int) -> list[date]:
    t0 = date.fromisoformat(str(issue_iso))
    return [t0 + timedelta(days=offset) for offset in range(lead_start, lead_end + 1)]


def window_climatology(clim_cal: np.ndarray, dates: Sequence[date]) -> np.ndarray:
    """Average (3, 366, H, W) calendar-day climatology over a sequence of target dates."""
    idx = np.array([calendar_index(d) for d in dates], dtype=np.int64)
    return clim_cal[:, idx].mean(axis=1, dtype=np.float64).astype(np.float32)


def regrid_bilinear_2d(
    values: np.ndarray,
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
) -> np.ndarray:
    """Separable 2D bilinear interpolation on ascending regular/monotonic lat/lon grids.

    Supports arbitrary leading dimensions: (..., H_src, W_src) -> (..., H_dst, W_dst).
    Target coordinates slightly outside [src_min, src_max] are clamped to the source edge.
    """
    src_lat = np.asarray(src_lat, dtype=np.float64)
    src_lon = np.asarray(src_lon, dtype=np.float64)
    dst_lat = np.asarray(dst_lat, dtype=np.float64)
    dst_lon = np.asarray(dst_lon, dtype=np.float64)
    if not (np.all(np.diff(src_lat) > 0) and np.all(np.diff(src_lon) > 0)):
        raise ValueError("src_lat and src_lon must be strictly ascending")

    def _axis_weights(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        clipped = np.clip(dst, src[0], src[-1])
        hi = np.searchsorted(src, clipped, side="right")
        hi = np.clip(hi, 1, len(src) - 1)
        lo = hi - 1
        denom = np.maximum(src[hi] - src[lo], 1e-12)
        w_hi = (clipped - src[lo]) / denom
        return lo, hi, w_hi.astype(np.float32)

    lat_lo, lat_hi, wy = _axis_weights(src_lat, dst_lat)
    lon_lo, lon_hi, wx = _axis_weights(src_lon, dst_lon)

    arr = np.asarray(values, dtype=np.float32)
    # Interpolate along latitude (-2), then longitude (-1)
    y_interp = (
        arr[..., lat_lo, :] * (1.0 - wy)[:, None]
        + arr[..., lat_hi, :] * wy[:, None]
    )
    xy_interp = (
        y_interp[..., :, lon_lo] * (1.0 - wx)[None, :]
        + y_interp[..., :, lon_hi] * wx[None, :]
    )
    return xy_interp.astype(np.float32, copy=False)


def synthesize_option_a_inputs(
    daymet_clim_w: np.ndarray,
    anom_t: np.ndarray,
    anom_p: np.ndarray,
    refs_p: np.ndarray,
    window_days: int,
    precip_mode: str = "daymet_anom",
) -> np.ndarray:
    """Build Option A physical 1-deg REFINE inputs [tmin, tmax, prcp] in [degC, degC, mm/day].

    Parameters
    ----------
    daymet_clim_w : (3, H, W) float32
        Daymet 1-deg climatology averaged over the target window [tmin, tmax, prcp].
    anom_t : (..., H, W) float32
        HEADWATER temperature anomaly (K == degC) already regridded onto REFINE 1-deg.
    anom_p : (..., H, W) float32
        HEADWATER cumulative window precipitation anomaly (mm) regridded onto REFINE 1-deg.
    refs_p : (H, W) float32
        HEADWATER ERA5 climatological cumulative window precipitation (mm) regridded.
    window_days : int
        14 for d15_28, 30 for d15_44.
    precip_mode : {"daymet_anom", "daymet_ratio", "headwater_direct"}
    """
    anom_t = np.asarray(anom_t, dtype=np.float32)
    anom_p = np.asarray(anom_p, dtype=np.float32)
    refs_p = np.asarray(refs_p, dtype=np.float32)
    lead_shape = anom_t.shape[:-2]
    h, w = anom_t.shape[-2:]
    clim = np.asarray(daymet_clim_w, dtype=np.float32)
    if clim.shape != (3, h, w):
        raise ValueError(f"Expected daymet_clim_w shape {(3, h, w)}, got {clim.shape}")

    expand_slices = (None,) * len(lead_shape) + (slice(None), slice(None))
    tmin_in = clim[0][expand_slices] + anom_t
    tmax_in = clim[1][expand_slices] + anom_t
    # Guard against any rare inversion
    crossed = tmin_in > tmax_in
    if np.any(crossed):
        mid = 0.5 * (tmin_in[crossed] + tmax_in[crossed])
        tmin_in[crossed] = mid
        tmax_in[crossed] = mid

    inv_days = np.float32(1.0 / float(window_days))
    if precip_mode == "daymet_anom":
        prcp_in = np.maximum(0.0, clim[2][expand_slices] + anom_p * inv_days)
    elif precip_mode == "daymet_ratio":
        phys_p = np.maximum(0.0, refs_p[expand_slices] + anom_p)
        safe_ref = np.maximum(refs_p[expand_slices], np.float32(1.0))
        ratio = np.clip(phys_p / safe_ref, np.float32(0.0), np.float32(10.0))
        ratio_val = clim[2][expand_slices] * ratio
        add_val = np.maximum(0.0, clim[2][expand_slices] + anom_p * inv_days)
        prcp_in = np.where(refs_p[expand_slices] >= np.float32(1.0), ratio_val, add_val)
    elif precip_mode == "headwater_direct":
        prcp_in = np.maximum(0.0, (refs_p[expand_slices] + anom_p) * inv_days)
    else:
        raise ValueError(f"Unsupported precip_mode {precip_mode!r}")

    out = np.stack([tmin_in, tmax_in, prcp_in], axis=-3).astype(np.float32, copy=False)
    return out


def mirror_batch(array: np.ndarray, halo: int) -> np.ndarray:
    """Symmetric reflection padding over last two spatial axes (matches downscale_access_cm2.py)."""
    if halo <= 0:
        return array
    pad = [(0, 0)] * (array.ndim - 2) + [(halo, halo), (halo, halo)]
    return np.pad(array, pad, mode="symmetric")


def _point_in_ring(px: np.ndarray, py: np.ndarray, ring: Sequence[Sequence[float]], lon_360: bool) -> np.ndarray:
    """Vectorized ray-casting point-in-ring test in pure NumPy."""
    coords = np.asarray(ring, dtype=np.float64)
    rx = coords[:, 0] % 360.0 if lon_360 else coords[:, 0]
    ry = coords[:, 1]
    inside = np.zeros(px.shape, dtype=bool)
    n = len(rx)
    j = n - 1
    for i in range(n):
        yi, yj = ry[i], ry[j]
        xi, xj = rx[i], rx[j]
        cond = (yi > py) != (yj > py)
        if np.any(cond):
            x_int = (xj - xi) * (py - yi) / (yj - yi + 1e-30) + xi
            inside ^= cond & (px < x_int)
        j = i
    return inside


def rasterize_geojson_mask(geojson_path: Path, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Rasterize a GeoJSON Polygon/MultiPolygon onto a 2D (lat, lon) grid using pure NumPy."""
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    lon_360 = bool(lon.max() > 180.0)
    mask = np.zeros((len(lat), len(lon)), dtype=bool)

    features = data["features"] if data.get("type") == "FeatureCollection" else [data]
    polygons: list[list[Sequence[Sequence[float]]]] = []
    for feat in features:
        geom = feat.get("geometry", feat)
        gtype = geom["type"]
        if gtype == "Polygon":
            polygons.append(geom["coordinates"])
        elif gtype == "MultiPolygon":
            polygons.extend(geom["coordinates"])

    for poly in polygons:
        outer = np.asarray(poly[0], dtype=np.float64)
        ox = outer[:, 0] % 360.0 if lon_360 else outer[:, 0]
        oy = outer[:, 1]
        r_idx = np.where((lat >= oy.min()) & (lat <= oy.max()))[0]
        c_idx = np.where((lon >= ox.min()) & (lon <= ox.max()))[0]
        if len(r_idx) == 0 or len(c_idx) == 0:
            continue
        gx, gy = np.meshgrid(lon[c_idx], lat[r_idx])
        sub = _point_in_ring(gx, gy, poly[0], lon_360)
        for hole in poly[1:]:
            sub &= ~_point_in_ring(gx, gy, hole, lon_360)
        mask[np.ix_(r_idx, c_idx)] |= sub
    return mask


def cosine_area_weights(mask: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Compute normalized cosine-latitude area weights over a boolean 2D mask."""
    mask = np.asarray(mask, dtype=bool)
    cos_lat = np.cos(np.deg2rad(np.asarray(lat, dtype=np.float64)))[:, None]
    w = np.where(mask, cos_lat, 0.0)
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("Mask has zero active cells; cannot normalize area weights")
    return (w / total).astype(np.float32)


def member_first_basin_stats(
    fields: np.ndarray,
    weights: np.ndarray,
    quantiles: np.ndarray = QUANTILES,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly member-first spatial integration followed by cross-member quantiles.

    Parameters
    ----------
    fields : (..., M, H, W) float array
    weights : (H, W) float array summing to 1.0

    Returns
    -------
    member_series : (..., M) float32
    quantile_series : (..., len(quantiles)) float32
    """
    w = np.asarray(weights, dtype=np.float64)
    member_series = np.tensordot(np.asarray(fields, dtype=np.float64), w, axes=([-2, -1], [0, 1]))
    q = np.quantile(member_series, quantiles, axis=-1)
    q = np.moveaxis(q, 0, -1)
    return member_series.astype(np.float32), q.astype(np.float32)


# ---------------------------------------------------------------------------
# Dual NetCDF-4 I/O (prefers netCDF4; seamlessly falls back to h5py on Lux)
# ---------------------------------------------------------------------------

def _decode_attr(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore")
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return _decode_attr(val.item())
    return str(val)


def _clean_cf_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Strip HDF5/NetCDF-4 internal metadata attributes before writing CF-1.8 attributes."""
    internal = {"CLASS", "NAME", "REFERENCE_LIST", "DIMENSION_LIST"}
    return {
        str(k): v
        for k, v in attrs.items()
        if str(k) not in internal and not str(k).startswith("_")
    }


def read_nc_variable(path: Path, var_name: str) -> tuple[np.ndarray, dict[str, str]]:
    """Read a variable and its CF attributes via netCDF4 (preferred), h5py, or HEADWATER NetCDFReader."""
    try:
        from netCDF4 import Dataset  # type: ignore

        with Dataset(path, "r") as ds:
            v = ds.variables[var_name]
            attrs = _clean_cf_attrs({k: _decode_attr(v.getncattr(k)) for k in v.ncattrs()})
            arr = np.ma.filled(np.ma.asarray(v[:]), np.nan)
        return np.asarray(arr), attrs
    except ImportError:
        with Path(path).open("rb") as fp:
            magic = fp.read(4)
        if magic[:3] == b"CDF":
            import sys
            hw_dir = ROOT.parent / "HEADWATER"
            if hw_dir.is_dir() and str(hw_dir) not in sys.path:
                sys.path.insert(0, str(hw_dir))
            from headwater.nc_reader import NetCDFReader  # type: ignore

            with NetCDFReader(path) as reader:
                arr = np.asarray(reader.read(var_name), dtype=np.float64)
                meta = reader.vars.get(var_name, {}).get("attrs", {})
                for sentinel_key in ("_FillValue", "missing_value"):
                    if sentinel_key in meta:
                        s_val = float(np.asarray(meta[sentinel_key]).reshape(-1)[0])
                        if not math.isnan(s_val):
                            arr[arr == s_val] = np.nan
                if "scale_factor" in meta:
                    arr *= float(np.asarray(meta["scale_factor"]).reshape(-1)[0])
                if "add_offset" in meta:
                    arr += float(np.asarray(meta["add_offset"]).reshape(-1)[0])
                attrs = _clean_cf_attrs({k: _decode_attr(v) for k, v in meta.items()})
            return arr, attrs

        import h5py  # type: ignore

        with h5py.File(path, "r") as f:
            ds = f[var_name]
            raw = ds[()]
            attrs = _clean_cf_attrs({str(k): _decode_attr(v) for k, v in ds.attrs.items()})
            fill = ds.attrs.get("_FillValue", None)
            missing = ds.attrs.get("missing_value", None)
            scale = ds.attrs.get("scale_factor", None)
            offset = ds.attrs.get("add_offset", None)

        arr = np.asarray(raw)
        if np.issubdtype(arr.dtype, np.floating) or fill is not None or missing is not None:
            arr = arr.astype(np.float64, copy=True)
            for sentinel in (fill, missing):
                if sentinel is not None:
                    s_val = float(np.asarray(sentinel).reshape(-1)[0])
                    if not math.isnan(s_val):
                        arr[arr == s_val] = np.nan
            if scale is not None:
                arr *= float(np.asarray(scale).reshape(-1)[0])
            if offset is not None:
                arr += float(np.asarray(offset).reshape(-1)[0])
        return arr, attrs


def load_reference_grid(grid_path: Path) -> dict[str, Any]:
    """Load REFINE 1-deg and 1/24-deg coordinates & bounds from grid_reference_4km.nc."""
    out: dict[str, Any] = {}
    for key in ("lat_1deg", "lon_1deg", "lat", "lon", "lat_bnds", "lon_bnds"):
        arr, attrs = read_nc_variable(grid_path, key)
        out[key] = np.asarray(arr, dtype=np.float64)
        out[f"{key}_attrs"] = attrs
    return out


def resolve_daymet_root(explicit: Path | None, training_dir: Path) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    manifest_path = training_dir / "stage1/data/manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        src = manifest.get("source", {}).get("data_root")
        if src:
            candidates.append(Path(src))
    candidates.append(FALLBACK_DAYMET_ROOT)
    for cand in candidates:
        if (cand / "Daymet_ERA5_tmin_dy_1980_1deg.nc").is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find Daymet_ERA5_tmin_dy_1980_1deg.nc in any candidate directory: {searched}. "
        "Pass --daymet-root explicitly."
    )


def build_daymet_1deg_climatology(
    daymet_root: Path,
    cache_path: Path,
    start_year: int = 1980,
    end_year: int = 2018,
    overwrite: bool = False,
) -> Path:
    """Compute leak-free 366-day calendar climatology (3, 366, 57, 129) on REFINE 1-deg grid."""
    if cache_path.is_file() and not overwrite:
        print(f"[clim] Reusing existing Daymet 1-deg climatology cache: {cache_path}", flush=True)
        return cache_path

    t0 = time.time()
    sums = np.zeros((3, 366, 57, 129), dtype=np.float64)
    counts = np.zeros((3, 366, 57, 129), dtype=np.int32)
    years = list(range(start_year, end_year + 1))

    for yr in years:
        n_days = 366 if (yr % 4 == 0 and (yr % 100 != 0 or yr % 400 == 0)) else 365
        cal_idx = np.array(
            [calendar_index(date(yr, 1, 1) + timedelta(days=d)) for d in range(n_days)],
            dtype=np.int64,
        )
        for ch, var in enumerate(NAMES):
            nc_path = daymet_root / f"Daymet_ERA5_{var}_dy_{yr}_1deg.nc"
            if not nc_path.is_file():
                raise FileNotFoundError(f"Missing Daymet 1-deg source file: {nc_path}")
            arr, attrs = read_nc_variable(nc_path, f"{var}_dy")
            arr = np.asarray(arr, dtype=np.float32)
            if arr.shape != (n_days, 57, 129):
                raise ValueError(f"Unexpected shape {arr.shape} in {nc_path}; expected {(n_days, 57, 129)}")
            units_compact = attrs.get("units", "").strip().lower().replace("°", "deg").replace(" ", "")
            if var in ("tmin", "tmax") and units_compact in {"k", "degk", "kelvin"}:
                arr = arr - np.float32(273.15)
            elif var == "prcp":
                arr = np.maximum(arr, np.float32(0.0))
            finite = np.isfinite(arr)
            safe = np.where(finite, arr, np.float32(0.0))
            sums[ch, cal_idx] += safe
            counts[ch, cal_idx] += finite.astype(np.int32)
        if yr == start_year or yr % 10 == 0 or yr == end_year:
            print(f"[clim] Processed Daymet 1-deg year {yr} ({yr - start_year + 1}/{len(years)})", flush=True)

    if np.any(counts == 0):
        raise RuntimeError(f"Zero finite samples found for {(counts == 0).sum()} calendar cells in Daymet climatology")
    clim = (sums / counts).astype(np.float32)
    # Guarantee physical ordering in climatology
    crossed = clim[0] > clim[1]
    if np.any(crossed):
        mid = 0.5 * (clim[0][crossed] + clim[1][crossed])
        clim[0][crossed] = mid
        clim[1][crossed] = mid
    clim[2] = np.maximum(clim[2], np.float32(0.0))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.stem + ".partial.npz")
    np.savez_compressed(
        tmp,
        clim_cal=clim,
        years=np.array(years, dtype=np.int32),
        variables=np.array(NAMES),
        daymet_root=np.array(str(daymet_root)),
    )
    tmp.replace(cache_path)
    print(f"[clim] Saved {cache_path} shape={clim.shape} in {time.time() - t0:.1f}s", flush=True)
    return cache_path


class CFNetCDF4Writer:
    """Streaming CF-1.8 NetCDF-4 writer supporting both `netCDF4` and `h5py` backends."""

    def __init__(self, path: Path, global_attrs: Mapping[str, Any]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._backend = "netCDF4"
        self._dim_scales: dict[str, Any] = {}
        try:
            from netCDF4 import Dataset  # type: ignore

            self._ds = Dataset(self.path, "w", format="NETCDF4")
            self._ds.setncatts({k: str(v) if isinstance(v, Path) else v for k, v in global_attrs.items()})
        except ImportError:
            import h5py  # type: ignore

            self._backend = "h5py"
            self._ds = h5py.File(self.path, "w", track_order=True)
            for k, v in global_attrs.items():
                self._ds.attrs[str(k)] = str(v) if isinstance(v, Path) else v

    @property
    def backend(self) -> str:
        return self._backend

    def add_dimension(self, name: str, size: int) -> None:
        if self._backend == "netCDF4":
            self._ds.createDimension(name, int(size))
        else:
            self._dim_scales[name] = int(size)

    def create_variable(
        self,
        name: str,
        dtype: Any,
        dims: Sequence[str],
        attrs: Mapping[str, Any] | None = None,
        data: np.ndarray | None = None,
        chunks: Sequence[int] | None = None,
        compress: bool = False,
        fill_value: Any = None,
    ) -> Any:
        np_dtype = np.dtype(dtype)
        if self._backend == "netCDF4":
            kwargs: dict[str, Any] = {}
            if compress:
                kwargs["zlib"] = True
                kwargs["complevel"] = 1
                kwargs["shuffle"] = True
            if chunks is not None:
                kwargs["chunksizes"] = tuple(int(c) for c in chunks)
            if fill_value is not None:
                kwargs["fill_value"] = fill_value
            var = self._ds.createVariable(name, np_dtype, tuple(dims), **kwargs)
            if attrs:
                var.setncatts(_clean_cf_attrs(attrs))
            if data is not None:
                var[:] = data
            return var

        # h5py CF-1.8 NetCDF-4 compliant path
        shape = tuple(
            int(self._dim_scales[d].shape[0]) if hasattr(self._dim_scales[d], "shape") else int(self._dim_scales[d])
            for d in dims
        )
        kwargs = {"track_order": True}
        if chunks is not None:
            kwargs["chunks"] = tuple(min(int(c), s) for c, s in zip(chunks, shape))
        if compress:
            kwargs["compression"] = "gzip"
            kwargs["compression_opts"] = 1
            kwargs["shuffle"] = True
        if fill_value is not None:
            kwargs["fillvalue"] = fill_value

        is_coord_scale = len(dims) == 1 and dims[0] == name
        if is_coord_scale and name in self._ds:
            # Dimension scale was already auto-created by an earlier variable; update in place if compatible
            dset = self._ds[name]
            if data is not None:
                dset[...] = np.asarray(data, dtype=dset.dtype)
        else:
            dset = self._ds.create_dataset(name, shape=shape, dtype=np_dtype, **kwargs)
            if data is not None:
                dset[...] = data
        if attrs:
            for k, v in _clean_cf_attrs(attrs).items():
                dset.attrs[str(k)] = v
        # If this is a 1D coordinate variable matching its dimension name, promote to DIMENSION_SCALE
        if is_coord_scale:
            if not isinstance(self._dim_scales.get(name), type(dset)):
                dset.make_scale(name)
                self._dim_scales[name] = dset
        else:
            for axis, dim_name in enumerate(dims):
                scale = self._dim_scales[dim_name]
                if isinstance(scale, int):
                    # Create a hidden pure-dimension scale dataset per NetCDF-4 spec
                    scale_ds = self._ds.create_dataset(
                        dim_name, data=np.arange(scale, dtype=np.int32), track_order=True
                    )
                    scale_ds.make_scale(dim_name)
                    self._dim_scales[dim_name] = scale_ds
                    scale = scale_ds
                dset.dims[axis].attach_scale(scale)
        return dset

    def set_attr(self, key: str, value: Any) -> None:
        if self._backend == "netCDF4":
            self._ds.setncattr(key, value)
        else:
            self._ds.attrs[str(key)] = value

    def sync(self) -> None:
        if self._backend == "netCDF4":
            self._ds.sync()
        else:
            self._ds.flush()

    def close(self) -> None:
        self._ds.close()

    def __enter__(self) -> "CFNetCDF4Writer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# REFINE 2-Stage Buffered Cascade Runner (supports batched GPU execution)
# ---------------------------------------------------------------------------

class HeadwaterRefineCascade:
    """Two-stage buffered REFINE cascade (1 deg -> 0.25 deg -> 1/24 deg) for HEADWATER."""

    def __init__(
        self,
        training_dir: Path,
        inference_domain: str = "headwater",
        device: str | None = None,
    ) -> None:
        import torch
        from refine_downscaling.model import REFINE, REFINEConfig
        from refine_downscaling.transforms import specs_from_manifest

        if inference_domain not in ("headwater", "full_na"):
            raise ValueError(f"Unsupported inference_domain {inference_domain!r}")
        self.inference_domain = inference_domain
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_autocast = self.device.type == "cuda"
        self.stages: list[tuple[Any, Mapping[str, Any], torch.Tensor, torch.Tensor, int, int]] = []
        self.checkpoint_sha256: dict[str, str] = {}
        self.manifest_sha256: dict[str, str] = {}

        stage_specs = (
            ("stage1", STAGE1_SCALE, CASCADE_HALOS[0], 1),
            ("stage2", STAGE2_SCALE, CASCADE_HALOS[1], STAGE1_SCALE),
        )
        for stage_name, scale, halo, lr_mult in stage_specs:
            base = training_dir / stage_name
            ckpt_path = base / "run/best.pt"
            manifest_path = base / "data/manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            config = REFINEConfig.from_dict(ckpt["model_config"])
            if (
                config.scale_factor != scale
                or tuple(config.variable_names) != NAMES
                or tuple(config.outputs) != NAMES
            ):
                raise ValueError(f"Unexpected REFINE config in {ckpt_path}")
            model = REFINE(config).to(self.device).eval()
            model.load_state_dict(ckpt["model"])

            shared = base / "data/shared"
            norm = manifest["static"]
            elev_mean = float(norm["elevation_mean"])
            elev_std = float(norm["elevation_std"])

            def _load_static(grid_kind: str, mult: int) -> torch.Tensor:
                elev = (np.load(shared / f"elevation_{grid_kind}.npy") - elev_mean) / elev_std
                coords = np.load(shared / f"coordinates_{grid_kind}.npy")
                valid = np.load(shared / f"valid_{grid_kind}.npy")
                full = np.concatenate([elev[None], coords, valid[None]], axis=0).astype(np.float32)
                if inference_domain == "headwater":
                    rs = slice(HW_ROW_START * mult, HW_ROW_STOP * mult)
                    cs = slice(HW_COL_START * mult, HW_COL_STOP * mult)
                    full = full[:, rs, cs]
                return torch.from_numpy(
                    mirror_batch(full, halo if grid_kind == "lr" else halo * scale).copy()
                )[None].to(self.device)

            static_lr = _load_static("lr", lr_mult)
            static_hr = _load_static("hr", lr_mult * scale)
            self.stages.append((model, specs_from_manifest(manifest), static_lr, static_hr, scale, halo))
            self.checkpoint_sha256[stage_name] = sha256_file(ckpt_path)
            self.manifest_sha256[stage_name] = sha256_file(manifest_path)

    def predict_batch(self, physical_batch: np.ndarray, season_day: date, batch_size: int = 8) -> np.ndarray:
        """Downscale a batch of physical 1-deg fields (N, 3, H_lr, W_lr) -> (N, 3, H_hr, W_hr).

        Returns [tmin (degC), tmax (degC), prcp (mm/day)] with tmin <= tmax and prcp >= 0,
        cropped to the HEADWATER 32x40 (768x960 at 1/24 deg) output domain.
        """
        import torch
        from refine_downscaling.transforms import forward_numpy, inverse_numpy

        phase = 2.0 * math.pi * (season_day.timetuple().tm_yday - 1) / 365.25
        season_1 = torch.tensor(
            [[math.sin(phase), math.cos(phase)]], dtype=torch.float32, device=self.device
        )
        n_total = physical_batch.shape[0]
        outputs: list[np.ndarray] = []

        for start in range(0, n_total, batch_size):
            stop = min(n_total, start + batch_size)
            cur = mirror_batch(physical_batch[start:stop], CASCADE_HALOS[0])
            b = cur.shape[0]
            season_b = season_1.expand(b, -1)

            for stage_idx, (model, specs, static_lr, static_hr, scale, halo) in enumerate(self.stages):
                scaled = np.empty_like(cur, dtype=np.float32)
                for ch, name in enumerate(NAMES):
                    scaled[:, ch] = forward_numpy(cur[:, ch], specs[name])
                inp = torch.from_numpy(scaled).to(self.device, non_blocking=True)
                s_lr = static_lr.expand(b, -1, -1, -1)
                s_hr = static_hr.expand(b, -1, -1, -1)
                with torch.inference_mode():
                    if self.use_autocast:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out_t = model(inp, s_lr, s_hr, season_b)
                    else:
                        out_t = model(inp, s_lr, s_hr, season_b)
                if stage_idx == 1 and halo > 0:
                    crop = halo * scale
                    out_t = out_t[..., crop:-crop, crop:-crop]
                out_np = out_t.float().cpu().numpy()
                del inp, out_t
                cur = np.empty_like(out_np, dtype=np.float32)
                for ch, name in enumerate(NAMES):
                    cur[:, ch] = inverse_numpy(out_np[:, ch], specs[name])

            if self.inference_domain == "full_na":
                rs = slice(HW_ROW_START * TOTAL_SCALE, HW_ROW_STOP * TOTAL_SCALE)
                cs = slice(HW_COL_START * TOTAL_SCALE, HW_COL_STOP * TOTAL_SCALE)
                cur = cur[:, :, rs, cs]

            if not np.isfinite(cur).all():
                raise ValueError(f"Non-finite REFINE output encountered for season_day={season_day}")
            invalid = cur[:, 0] > cur[:, 1]
            if np.any(invalid):
                mid = 0.5 * (cur[:, 0][invalid] + cur[:, 1][invalid])
                cur[:, 0][invalid] = mid
                cur[:, 1][invalid] = mid
            cur[:, 2] = np.maximum(cur[:, 2], np.float32(0.0))
            outputs.append(cur)

        return np.concatenate(outputs, axis=0)


# ---------------------------------------------------------------------------
# End-to-end pack downscaling & manifest verification
# ---------------------------------------------------------------------------

def verify_source_pack(handoff_dir: Path, arm: str) -> tuple[Path, str]:
    pack_path = handoff_dir / f"headwater_32x40_{arm}.npz"
    if not pack_path.is_file():
        raise FileNotFoundError(f"HEADWATER pack not found: {pack_path}")
    actual_sha = sha256_file(pack_path)
    manifest_path = handoff_dir / "manifest_v1.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest.get("packs", []):
            if entry.get("arm") == arm:
                expected = entry.get("sha256")
                if expected and expected != actual_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for {pack_path}: expected {expected}, got {actual_sha}"
                    )
                break
    return pack_path, actual_sha


def _pack_1deg_input(
    clim_full: np.ndarray,
    anom_t_hw: np.ndarray,
    anom_p_hw: np.ndarray,
    refs_p_hw: np.ndarray,
    window_days: int,
    precip_mode: str,
    inference_domain: str,
) -> np.ndarray:
    """Build (N, 3, H_lr, W_lr) 1-deg input on either HEADWATER (32,40) or full NA (57,129)."""
    clim_hw = clim_full[:, HW_ROW_START:HW_ROW_STOP, HW_COL_START:HW_COL_STOP]
    hw_in = synthesize_option_a_inputs(clim_hw, anom_t_hw, anom_p_hw, refs_p_hw, window_days, precip_mode)
    if inference_domain == "headwater":
        return hw_in
    # Full NA mode: fill exterior with Daymet 1-deg climatology (zero anomaly outside HEADWATER box)
    n = hw_in.shape[0]
    full = np.broadcast_to(clim_full[None], (n, 3, 57, 129)).copy()
    full[:, :, HW_ROW_START:HW_ROW_STOP, HW_COL_START:HW_COL_STOP] = hw_in
    return full


def downscale_pack(
    arm: str,
    handoff_dir: Path,
    training_dir: Path,
    clim_path: Path,
    output_dir: Path,
    tva_geojson: Path,
    precip_mode: str = "daymet_anom",
    inference_domain: str = "headwater",
    batch_size: int = 8,
    issue_indices: Sequence[int] | None = None,
    member_indices: Sequence[int] | None = None,
    save_tmin_tmax: bool = False,
    include_obs: bool = True,
    overwrite: bool = False,
    device: str | None = None,
) -> Path:
    t_start = time.time()
    horizon = arm_to_horizon(arm)
    lead_start, lead_end = HORIZON_WINDOWS[horizon]
    window_days = lead_end - lead_start + 1

    pack_path, pack_sha = verify_source_pack(handoff_dir, arm)
    out_name = f"headwater_refine_4km_{arm}.nc"
    out_path = output_dir / out_name
    if out_path.is_file() and not overwrite:
        print(f"[{arm}] Output already exists (use --overwrite to rebuild): {out_path}", flush=True)
        return out_path

    grid = load_reference_grid(training_dir / "grid_reference_4km.nc")
    lat_1deg_hw = grid["lat_1deg"][HW_ROW_START:HW_ROW_STOP]
    lon_1deg_hw = grid["lon_1deg"][HW_COL_START:HW_COL_STOP]
    hr_rs = slice(HW_ROW_START * TOTAL_SCALE, HW_ROW_STOP * TOTAL_SCALE)
    hr_cs = slice(HW_COL_START * TOTAL_SCALE, HW_COL_STOP * TOTAL_SCALE)
    lat_4km = grid["lat"][hr_rs]
    lon_4km = grid["lon"][hr_cs]
    lat_bnds_4km = grid["lat_bnds"][hr_rs]
    lon_bnds_4km = grid["lon_bnds"][hr_cs]
    elev_4km = np.load(training_dir / "stage2/data/shared/elevation_hr.npy")[hr_rs, hr_cs].astype(np.float32)

    tva_mask_4km = rasterize_geojson_mask(tva_geojson, lat_4km, lon_4km)
    tva_w_4km = cosine_area_weights(tva_mask_4km, lat_4km)
    print(
        f"[{arm}] TVA 4 km mask rasterized: {int(tva_mask_4km.sum())} cells "
        f"inside ({len(lat_4km)}x{len(lon_4km)}) grid",
        flush=True,
    )

    with np.load(clim_path) as cnpz:
        clim_cal = np.asarray(cnpz["clim_cal"], dtype=np.float32)
        clim_years = cnpz["years"].tolist()

    with np.load(pack_path) as pnpz:
        ens_anom_all = np.asarray(pnpz["ens_anom"], dtype=np.float32)  # (172, 32, 3, 32, 40)
        obs_anom_all = np.asarray(pnpz["obs_anom"], dtype=np.float32)  # (172, 3, 32, 40)
        refs_all = np.asarray(pnpz["refs"], dtype=np.float32)          # (172, 3, 32, 40)
        issues_all = [str(x) for x in pnpz["issues"].tolist()]
        hw_lat = np.asarray(pnpz["lat"], dtype=np.float64)
        hw_lon = np.asarray(pnpz["lon"], dtype=np.float64)
        tva_w_1deg = np.asarray(pnpz["tva_w_grid"], dtype=np.float32)

    sel_issues = list(range(len(issues_all))) if issue_indices is None else [int(i) for i in issue_indices]
    sel_members = list(range(ens_anom_all.shape[1])) if member_indices is None else [int(m) for m in member_indices]
    n_issues = len(sel_issues)
    n_members = len(sel_members)
    n_lat, n_lon = len(lat_4km), len(lon_4km)

    cascade = HeadwaterRefineCascade(training_dir, inference_domain=inference_domain, device=device)
    print(
        f"[{arm}] Loaded REFINE 2-stage cascade on {cascade.device} "
        f"(domain={inference_domain}, precip_mode={precip_mode}, batch_size={batch_size}, "
        f"issues={n_issues}, members={n_members})",
        flush=True,
    )

    epoch = date(1970, 1, 1)
    sel_issue_strs = [issues_all[i] for i in sel_issues]
    issue_days = np.array([(date.fromisoformat(s) - epoch).days for s in sel_issue_strs], dtype=np.float64)
    target_bnds = np.zeros((n_issues, 2), dtype=np.float64)
    for k, s in enumerate(sel_issue_strs):
        t0_d = date.fromisoformat(s)
        target_bnds[k, 0] = (t0_d + timedelta(days=lead_start) - epoch).days
        target_bnds[k, 1] = (t0_d + timedelta(days=lead_end) - epoch).days
    issue_chars = np.frombuffer(
        "".join(s.ljust(10)[:10] for s in sel_issue_strs).encode("ascii"),
        dtype="S1",
    ).reshape(n_issues, 10)

    provenance = json.dumps(
        {
            "pipeline": "headwater_refine_option_a_v1",
            "arm": arm,
            "horizon": horizon,
            "lead_window_days": [lead_start, lead_end],
            "window_days": window_days,
            "option_a_temperature": "tmin/tmax = Daymet_1deg_window_clim + HEADWATER_T2m_anom -> tmean = 0.5*(tmin_4km+tmax_4km)",
            "precip_mode": precip_mode,
            "inference_domain": inference_domain,
            "cascade_strategy": "cascade_mirror",
            "cascade_halos": list(CASCADE_HALOS),
            "source_pack": str(pack_path),
            "source_pack_sha256": pack_sha,
            "daymet_clim_cache": str(clim_path),
            "daymet_clim_years": [min(clim_years), max(clim_years)],
            "refine_checkpoint_sha256": cascade.checkpoint_sha256,
            "refine_manifest_sha256": cascade.manifest_sha256,
            "script_sha256": sha256_file(Path(__file__)),
        },
        sort_keys=True,
    )

    global_attrs = {
        "Conventions": "CF-1.8",
        "title": f"HEADWATER {arm} downscaled to 1/24-deg (~4 km) via 2-stage REFINE (Option A)",
        "source": "HEADWATER Wave-3 W3-E spatial ensemble + REFINE 40-year 2-stage Transformer cascade",
        "arm": arm,
        "horizon": horizon,
        "lead_start_day": int(lead_start),
        "lead_end_day": int(lead_end),
        "window_days": int(window_days),
        "precip_mode": precip_mode,
        "inference_domain": inference_domain,
        "member_aggregation_rule": "Member-first: individual members downscaled and spatially integrated before quantiles",
        "provenance": provenance,
        "status": "in_progress",
    }

    tva_tmean_m = np.zeros((n_issues, n_members), dtype=np.float32)
    tva_prcp_rate_m = np.zeros((n_issues, n_members), dtype=np.float32)
    tva_prcp_tot_m = np.zeros((n_issues, n_members), dtype=np.float32)
    tva_hw_ro_m = np.zeros((n_issues, n_members), dtype=np.float32)
    tva_obs_tmean = np.full((n_issues,), np.nan, dtype=np.float32)
    tva_obs_prcp_tot = np.full((n_issues,), np.nan, dtype=np.float32)
    tva_clim_tmean_daymet = np.zeros((n_issues,), dtype=np.float32)
    tva_clim_prcp_daymet_tot = np.zeros((n_issues,), dtype=np.float32)
    tva_clim_prcp_era5_tot = np.zeros((n_issues,), dtype=np.float32)

    tmp_path = out_path.with_suffix(".nc.partial")
    if tmp_path.exists():
        tmp_path.unlink()

    with CFNetCDF4Writer(tmp_path, global_attrs) as nc:
        print(f"[{arm}] Writing CF-1.8 NetCDF-4 via {nc.backend} backend -> {out_path}", flush=True)
        nc.add_dimension("issue", n_issues)
        nc.add_dimension("member", n_members)
        nc.add_dimension("lat", n_lat)
        nc.add_dimension("lon", n_lon)
        nc.add_dimension("bnds", 2)
        nc.add_dimension("quantile", len(QUANTILES))
        nc.add_dimension("date_strlen", 10)

        # Create all 1D dimension-scale coordinates FIRST before any multi-dimensional variables.
        nc.create_variable(
            "issue", "f8", ("issue",),
            attrs={
                "standard_name": "forecast_reference_time",
                "long_name": "Forecast issue date (t0)",
                "units": "days since 1970-01-01 00:00:00",
                "calendar": "proleptic_gregorian",
            },
            data=issue_days,
        )
        nc.create_variable(
            "member", "i4", ("member",),
            attrs={"standard_name": "realization", "long_name": "HEADWATER ensemble member index"},
            data=np.array(sel_members, dtype=np.int32),
        )
        nc.create_variable(
            "quantile", "f4", ("quantile",),
            attrs={"long_name": "Ensemble quantile probability level"},
            data=QUANTILES,
        )
        nc.create_variable("bnds", "i4", ("bnds",), data=np.array([0, 1], dtype=np.int32))
        nc.create_variable("date_strlen", "i4", ("date_strlen",), data=np.arange(10, dtype=np.int32))
        nc.create_variable("lat", "f8", ("lat",), attrs=grid["lat_attrs"], data=lat_4km)
        nc.create_variable("lon", "f8", ("lon",), attrs=grid["lon_attrs"], data=lon_4km)

        nc.create_variable(
            "issue_date", "S1", ("issue", "date_strlen"),
            attrs={"long_name": "Forecast issue date ISO string (YYYY-MM-DD)"},
            data=issue_chars,
        )
        nc.create_variable(
            "target_window_bnds", "f8", ("issue", "bnds"),
            attrs={
                "long_name": "Inclusive start and end dates of forecast target window",
                "units": "days since 1970-01-01 00:00:00",
                "calendar": "proleptic_gregorian",
            },
            data=target_bnds,
        )
        nc.create_variable("lat_bnds", "f8", ("lat", "bnds"), attrs=grid["lat_bnds_attrs"], data=lat_bnds_4km)
        nc.create_variable("lon_bnds", "f8", ("lon", "bnds"), attrs=grid["lon_bnds_attrs"], data=lon_bnds_4km)

        nc.create_variable(
            "elevation_4km", "f4", ("lat", "lon"),
            attrs={"standard_name": "surface_altitude", "units": "m", "long_name": "REFINE 1/24-deg terrain elevation"},
            data=elev_4km, chunks=(256, 320), compress=True,
        )
        nc.create_variable(
            "tva_mask", "u1", ("lat", "lon"),
            attrs={"long_name": "TVA Power Service Area mask (1=inside, 0=outside)"},
            data=tva_mask_4km.astype(np.uint8), chunks=(256, 320), compress=True,
        )
        nc.create_variable(
            "tva_w_4km", "f4", ("lat", "lon"),
            attrs={"long_name": "Normalized cosine-latitude area weights over TVA Power Service Area (sums to 1.0)"},
            data=tva_w_4km, chunks=(256, 320), compress=True,
        )

        chunk4 = (1, 1, 256, 320)
        var_tmean = nc.create_variable(
            "tmean", "f4", ("issue", "member", "lat", "lon"),
            attrs={
                "standard_name": "air_temperature",
                "long_name": f"Downscaled {window_days}-day mean 2m air temperature (0.5*(tmin+tmax), Option A)",
                "units": "degC",
                "cell_methods": "time: mean",
                "window_days": int(window_days),
            },
            chunks=chunk4, compress=True, fill_value=np.float32(np.nan),
        )
        var_prcp = nc.create_variable(
            "prcp", "f4", ("issue", "member", "lat", "lon"),
            attrs={
                "standard_name": "lwe_precipitation_rate",
                "long_name": f"Downscaled {window_days}-day mean precipitation rate (multiply by window_days={window_days} for window total mm)",
                "units": "mm/day",
                "cell_methods": "time: mean",
                "window_days": int(window_days),
            },
            chunks=chunk4, compress=True, fill_value=np.float32(np.nan),
        )
        var_tmin = var_tmax = None
        if save_tmin_tmax:
            var_tmin = nc.create_variable(
                "tmin", "f4", ("issue", "member", "lat", "lon"),
                attrs={"standard_name": "air_temperature", "long_name": "Option-A downscaled synthetic tmin", "units": "degC"},
                chunks=chunk4, compress=True, fill_value=np.float32(np.nan),
            )
            var_tmax = nc.create_variable(
                "tmax", "f4", ("issue", "member", "lat", "lon"),
                attrs={"standard_name": "air_temperature", "long_name": "Option-A downscaled synthetic tmax", "units": "degC"},
                chunks=chunk4, compress=True, fill_value=np.float32(np.nan),
            )

        var_obs_tmean = var_obs_prcp = None
        if include_obs:
            chunk3 = (1, 256, 320)
            var_obs_tmean = nc.create_variable(
                "obs_tmean", "f4", ("issue", "lat", "lon"),
                attrs={
                    "standard_name": "air_temperature",
                    "long_name": "Downscaled ERA5 hindcast obs_anom via identical Option-A pipeline (for validation)",
                    "units": "degC",
                    "window_days": int(window_days),
                },
                chunks=chunk3, compress=True, fill_value=np.float32(np.nan),
            )
            var_obs_prcp = nc.create_variable(
                "obs_prcp", "f4", ("issue", "lat", "lon"),
                attrs={
                    "standard_name": "lwe_precipitation_rate",
                    "long_name": "Downscaled ERA5 hindcast obs_anom precip rate via identical Option-A pipeline",
                    "units": "mm/day",
                    "window_days": int(window_days),
                },
                chunks=chunk3, compress=True, fill_value=np.float32(np.nan),
            )

        # Precompute 1-deg TVA weights on REFINE subgrid for climatology diagnostics
        tva_w_1deg_regrid = regrid_bilinear_2d(tva_w_1deg, hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
        tva_w_1deg_regrid = np.maximum(tva_w_1deg_regrid, 0.0)
        tva_w_1deg_regrid /= max(float(tva_w_1deg_regrid.sum()), 1e-12)

        for out_i, src_i in enumerate(sel_issues):
            iso = issues_all[src_i]
            win_dates = target_window_dates(iso, lead_start, lead_end)
            mid_day = win_dates[len(win_dates) // 2]
            clim_w_full = window_climatology(clim_cal, win_dates)  # (3, 57, 129)
            clim_w_hw = clim_w_full[:, HW_ROW_START:HW_ROW_STOP, HW_COL_START:HW_COL_STOP]

            # Regrid HEADWATER member anomalies & refs onto REFINE nested 1-deg sub-grid
            ens_i = ens_anom_all[src_i, sel_members]  # (M, 3, 32, 40)
            refs_i = refs_all[src_i]                  # (3, 32, 40)
            anom_t_rg = regrid_bilinear_2d(ens_i[:, 0], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
            anom_p_rg = regrid_bilinear_2d(ens_i[:, 1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
            refs_p_rg = regrid_bilinear_2d(refs_i[1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)

            inp_members = _pack_1deg_input(
                clim_w_full, anom_t_rg, anom_p_rg, refs_p_rg, window_days, precip_mode, inference_domain
            )
            pred = cascade.predict_batch(inp_members, mid_day, batch_size=batch_size)  # (M, 3, 768, 960)
            tmean_4km = 0.5 * (pred[:, 0] + pred[:, 1])
            prcp_4km = pred[:, 2]

            var_tmean[out_i] = tmean_4km
            var_prcp[out_i] = prcp_4km
            if save_tmin_tmax and var_tmin is not None and var_tmax is not None:
                var_tmin[out_i] = pred[:, 0]
                var_tmax[out_i] = pred[:, 1]

            # Strict member-first TVA 4 km integration
            tva_tmean_m[out_i] = np.tensordot(tmean_4km.astype(np.float64), tva_w_4km, axes=([-2, -1], [0, 1]))
            tva_prcp_rate_m[out_i] = np.tensordot(prcp_4km.astype(np.float64), tva_w_4km, axes=([-2, -1], [0, 1]))
            tva_prcp_tot_m[out_i] = tva_prcp_rate_m[out_i] * float(window_days)

            # Carry over HEADWATER 1-deg TVA runoff member series (for downstream hydrology linkage)
            ro_phys = np.maximum(0.0, refs_i[2][None] + ens_i[:, 2])
            tva_hw_ro_m[out_i] = np.tensordot(ro_phys.astype(np.float64), tva_w_1deg, axes=([-2, -1], [0, 1]))

            # Climatology diagnostics over TVA
            tva_clim_tmean_daymet[out_i] = float(
                np.sum(0.5 * (clim_w_hw[0] + clim_w_hw[1]) * tva_w_1deg_regrid)
            )
            tva_clim_prcp_daymet_tot[out_i] = float(np.sum(clim_w_hw[2] * tva_w_1deg_regrid)) * window_days
            tva_clim_prcp_era5_tot[out_i] = float(np.sum(np.maximum(0.0, refs_i[1]) * tva_w_1deg))

            if include_obs and var_obs_tmean is not None and var_obs_prcp is not None:
                obs_i = obs_anom_all[src_i]
                obs_t_rg = regrid_bilinear_2d(obs_i[0:1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
                obs_p_rg = regrid_bilinear_2d(obs_i[1:2], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
                inp_obs = _pack_1deg_input(
                    clim_w_full, obs_t_rg, obs_p_rg, refs_p_rg, window_days, precip_mode, inference_domain
                )
                pred_obs = cascade.predict_batch(inp_obs, mid_day, batch_size=1)[0]
                obs_tm_4km = 0.5 * (pred_obs[0] + pred_obs[1])
                obs_pr_4km = pred_obs[2]
                var_obs_tmean[out_i] = obs_tm_4km
                var_obs_prcp[out_i] = obs_pr_4km
                tva_obs_tmean[out_i] = float(np.sum(obs_tm_4km.astype(np.float64) * tva_w_4km))
                tva_obs_prcp_tot[out_i] = float(np.sum(obs_pr_4km.astype(np.float64) * tva_w_4km)) * window_days

            if (out_i + 1) % 10 == 0 or out_i == 0 or out_i == n_issues - 1:
                nc.sync()
                elapsed = time.time() - t_start
                rate = (out_i + 1) / max(elapsed, 1e-6)
                eta_min = (n_issues - out_i - 1) / max(rate, 1e-6) / 60.0
                print(
                    f"[{arm}] Issue {out_i + 1:3d}/{n_issues} ({iso}) | "
                    f"TVA tmean P50={np.median(tva_tmean_m[out_i]):5.2f} C, "
                    f"prcp_tot P50={np.median(tva_prcp_tot_m[out_i]):6.1f} mm | "
                    f"elapsed={elapsed/60:.1f}m, ETA={eta_min:.1f}m",
                    flush=True,
                )

        # Compute member-first TVA quantiles across members
        tva_tmean_q = np.moveaxis(np.quantile(tva_tmean_m, QUANTILES, axis=1), 0, -1).astype(np.float32)
        tva_prcp_tot_q = np.moveaxis(np.quantile(tva_prcp_tot_m, QUANTILES, axis=1), 0, -1).astype(np.float32)

        nc.create_variable(
            "tva_tmean_members", "f4", ("issue", "member"),
            attrs={"long_name": "Member-first 4 km TVA area-weighted mean temperature", "units": "degC"},
            data=tva_tmean_m,
        )
        nc.create_variable(
            "tva_prcp_rate_members", "f4", ("issue", "member"),
            attrs={"long_name": "Member-first 4 km TVA area-weighted mean precipitation rate", "units": "mm/day"},
            data=tva_prcp_rate_m,
        )
        nc.create_variable(
            "tva_prcp_total_mm_members", "f4", ("issue", "member"),
            attrs={"long_name": f"Member-first 4 km TVA cumulative {window_days}-day precipitation", "units": "mm"},
            data=tva_prcp_tot_m,
        )
        nc.create_variable(
            "tva_hw_runoff_total_mm_members", "f4", ("issue", "member"),
            attrs={"long_name": f"HEADWATER 1-deg TVA cumulative {window_days}-day total runoff (carried for hydrology)", "units": "mm"},
            data=tva_hw_ro_m,
        )
        nc.create_variable(
            "tva_tmean_quantiles", "f4", ("issue", "quantile"),
            attrs={"long_name": "Member-first 4 km TVA temperature quantiles [P10,P25,P50,P75,P90]", "units": "degC"},
            data=tva_tmean_q,
        )
        nc.create_variable(
            "tva_prcp_total_mm_quantiles", "f4", ("issue", "quantile"),
            attrs={"long_name": f"Member-first 4 km TVA {window_days}-day precip quantiles [P10,P25,P50,P75,P90]", "units": "mm"},
            data=tva_prcp_tot_q,
        )
        if include_obs:
            nc.create_variable(
                "tva_obs_tmean", "f4", ("issue",),
                attrs={"long_name": "4 km TVA mean temperature of Option-A downscaled ERA5 obs", "units": "degC"},
                data=tva_obs_tmean,
            )
            nc.create_variable(
                "tva_obs_prcp_total_mm", "f4", ("issue",),
                attrs={"long_name": f"4 km TVA {window_days}-day precip of Option-A downscaled ERA5 obs", "units": "mm"},
                data=tva_obs_prcp_tot,
            )

        nc.set_attr("status", "complete")
        nc.sync()

    tmp_path.replace(out_path)
    out_sha = sha256_file(out_path)
    wall_sec = round(time.time() - t_start, 2)

    # Diagnostic summary JSON
    summary: dict[str, Any] = {
        "schema": "headwater_refine_4km_summary_v1",
        "arm": arm,
        "horizon": horizon,
        "window_days": window_days,
        "precip_mode": precip_mode,
        "inference_domain": inference_domain,
        "output_nc": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": out_sha,
        "source_pack": str(pack_path),
        "source_pack_sha256": pack_sha,
        "n_issues": n_issues,
        "n_members": n_members,
        "grid_4km_shape": [n_lat, n_lon],
        "tva_4km_cells": int(tva_mask_4km.sum()),
        "wall_time_sec": wall_sec,
        "tva_clim_comparison": {
            "daymet_mean_tmean_degC": round(float(tva_clim_tmean_daymet.mean()), 3),
            "daymet_mean_prcp_window_mm": round(float(tva_clim_prcp_daymet_tot.mean()), 3),
            "era5_mean_prcp_window_mm": round(float(tva_clim_prcp_era5_tot.mean()), 3),
        },
    }
    if include_obs and n_issues >= 2:
        cov_t = float(np.mean((tva_obs_tmean >= tva_tmean_q[:, 0]) & (tva_obs_tmean <= tva_tmean_q[:, 4]))) * 100.0
        cov_p = float(np.mean((tva_obs_prcp_tot >= tva_prcp_tot_q[:, 0]) & (tva_obs_prcp_tot <= tva_prcp_tot_q[:, 4]))) * 100.0

        def _corr(a: np.ndarray, b: np.ndarray) -> float:
            da = a - a.mean()
            db = b - b.mean()
            denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
            return float(np.sum(da * db) / denom) if denom > 1e-12 else 0.0

        t_anom_r = _corr(tva_tmean_m.mean(axis=1) - tva_clim_tmean_daymet, tva_obs_tmean - tva_clim_tmean_daymet)
        p_anom_r = _corr(tva_prcp_tot_m.mean(axis=1) - tva_clim_prcp_daymet_tot, tva_obs_prcp_tot - tva_clim_prcp_daymet_tot)
        summary["tva_4km_hindcast_check"] = {
            "tmean_p10_p90_coverage_pct": round(cov_t, 2),
            "prcp_p10_p90_coverage_pct": round(cov_p, 2),
            "tmean_anom_r": round(t_anom_r, 4),
            "prcp_anom_r": round(p_anom_r, 4),
            "tmean_ens_mean_mae_degC": round(float(np.mean(np.abs(tva_tmean_m.mean(axis=1) - tva_obs_tmean))), 3),
            "prcp_ens_mean_mae_mm": round(float(np.mean(np.abs(tva_prcp_tot_m.mean(axis=1) - tva_obs_prcp_tot))), 3),
        }

    write_json_atomic(output_dir / f"summary_{arm}.json", summary)
    print(f"[{arm}] Complete in {wall_sec/60:.1f} min -> {out_path} ({out_path.stat().st_size / (1<<30):.2f} GiB)", flush=True)
    return out_path


def verify_domain_equivalence(
    handoff_dir: Path,
    training_dir: Path,
    clim_path: Path,
    output_dir: Path,
    tva_geojson: Path,
    arm: str = "d15_28_e3sm_ft",
    issue_iso: str = "2020-02-15",
    precip_mode: str = "daymet_anom",
    device: str | None = None,
) -> dict[str, Any]:
    """Compare fast HEADWATER 32x40 sub-domain inference vs full NA 57x129 inference over TVA."""
    horizon = arm_to_horizon(arm)
    lead_start, lead_end = HORIZON_WINDOWS[horizon]
    window_days = lead_end - lead_start + 1
    pack_path, _ = verify_source_pack(handoff_dir, arm)
    grid = load_reference_grid(training_dir / "grid_reference_4km.nc")
    lat_1deg_hw = grid["lat_1deg"][HW_ROW_START:HW_ROW_STOP]
    lon_1deg_hw = grid["lon_1deg"][HW_COL_START:HW_COL_STOP]
    hr_rs = slice(HW_ROW_START * TOTAL_SCALE, HW_ROW_STOP * TOTAL_SCALE)
    hr_cs = slice(HW_COL_START * TOTAL_SCALE, HW_COL_STOP * TOTAL_SCALE)
    lat_4km = grid["lat"][hr_rs]
    lon_4km = grid["lon"][hr_cs]
    tva_mask = rasterize_geojson_mask(tva_geojson, lat_4km, lon_4km)

    with np.load(clim_path) as cnpz:
        clim_cal = np.asarray(cnpz["clim_cal"], dtype=np.float32)
    with np.load(pack_path) as pnpz:
        issues = [str(x) for x in pnpz["issues"].tolist()]
        idx = issues.index(issue_iso)
        ens_i = np.asarray(pnpz["ens_anom"][idx, :2], dtype=np.float32)
        refs_i = np.asarray(pnpz["refs"][idx], dtype=np.float32)
        hw_lat = np.asarray(pnpz["lat"], dtype=np.float64)
        hw_lon = np.asarray(pnpz["lon"], dtype=np.float64)

    win_dates = target_window_dates(issue_iso, lead_start, lead_end)
    mid_day = win_dates[len(win_dates) // 2]
    clim_w_full = window_climatology(clim_cal, win_dates)
    anom_t_rg = regrid_bilinear_2d(ens_i[:, 0], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
    anom_p_rg = regrid_bilinear_2d(ens_i[:, 1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
    refs_p_rg = regrid_bilinear_2d(refs_i[1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)

    inp_hw = _pack_1deg_input(clim_w_full, anom_t_rg, anom_p_rg, refs_p_rg, window_days, precip_mode, "headwater")
    inp_na = _pack_1deg_input(clim_w_full, anom_t_rg, anom_p_rg, refs_p_rg, window_days, precip_mode, "full_na")

    c_hw = HeadwaterRefineCascade(training_dir, inference_domain="headwater", device=device)
    p_hw = c_hw.predict_batch(inp_hw, mid_day, batch_size=2)
    del c_hw
    c_na = HeadwaterRefineCascade(training_dir, inference_domain="full_na", device=device)
    p_na = c_na.predict_batch(inp_na, mid_day, batch_size=2)
    del c_na

    tmean_diff = np.abs(0.5 * (p_hw[:, 0] + p_hw[:, 1]) - 0.5 * (p_na[:, 0] + p_na[:, 1]))
    prcp_diff = np.abs(p_hw[:, 2] - p_na[:, 2])

    report = {
        "arm": arm,
        "issue": issue_iso,
        "members_tested": [0, 1],
        "tva_tmean_max_abs_diff_degC": round(float(tmean_diff[:, tva_mask].max()), 6),
        "tva_tmean_mean_abs_diff_degC": round(float(tmean_diff[:, tva_mask].mean()), 6),
        "tva_prcp_max_abs_diff_mm_day": round(float(prcp_diff[:, tva_mask].max()), 6),
        "tva_prcp_mean_abs_diff_mm_day": round(float(prcp_diff[:, tva_mask].mean()), 6),
        "full_domain_tmean_mean_abs_diff_degC": round(float(tmean_diff.mean()), 6),
        "full_domain_prcp_mean_abs_diff_mm_day": round(float(prcp_diff.mean()), 6),
    }
    write_json_atomic(output_dir / "domain_equivalence_check.json", report)
    print("[verify-domain]", json.dumps(report, indent=2), flush=True)
    return report


def write_consolidated_manifest(output_dir: Path, arms: Sequence[str] = ALL_ARMS) -> Path:
    packs = []
    for arm in arms:
        summary_path = output_dir / f"summary_{arm}.json"
        if summary_path.is_file():
            packs.append(json.loads(summary_path.read_text(encoding="utf-8")))
    manifest = {
        "schema": "headwater_refine_4km_manifest_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_packs": len(packs),
        "packs": packs,
    }
    out = output_dir / "manifest_v1.json"
    write_json_atomic(out, manifest)
    print(f"[manifest] Wrote {out} with {len(packs)} pack(s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    out: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if "-" in token:
            a, b = token.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(token))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF_DIR)
        sp.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING_DIR)
        sp.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
        sp.add_argument("--daymet-root", type=Path, default=None)
        sp.add_argument("--clim-cache", type=Path, default=None)
        sp.add_argument("--tva-geojson", type=Path, default=DEFAULT_TVA_GEOJSON)

    sp_clim = sub.add_parser("build-clim", help="Build and cache 1980-2018 Daymet 1-deg calendar climatology")
    _add_common(sp_clim)
    sp_clim.add_argument("--start-year", type=int, default=1980)
    sp_clim.add_argument("--end-year", type=int, default=2018)
    sp_clim.add_argument("--overwrite", action="store_true")

    sp_ver = sub.add_parser("verify-domain", help="Verify HEADWATER 32x40 sub-domain vs full-NA inference over TVA")
    _add_common(sp_ver)
    sp_ver.add_argument("--arm", choices=ALL_ARMS, default="d15_28_e3sm_ft")
    sp_ver.add_argument("--issue", default="2020-02-15")
    sp_ver.add_argument("--precip-mode", choices=("daymet_anom", "daymet_ratio", "headwater_direct"), default="daymet_anom")
    sp_ver.add_argument("--device", default=None)

    sp_ds = sub.add_parser("downscale", help="Downscale one or all HEADWATER packs to 4 km CF-1.8 NetCDF-4")
    _add_common(sp_ds)
    sp_ds.add_argument("--arm", choices=ALL_ARMS, default=None, help="Single arm to downscale")
    sp_ds.add_argument("--all-arms", action="store_true", help="Downscale all 4 packs sequentially")
    sp_ds.add_argument("--precip-mode", choices=("daymet_anom", "daymet_ratio", "headwater_direct"), default="daymet_anom")
    sp_ds.add_argument("--inference-domain", choices=("headwater", "full_na"), default="headwater")
    sp_ds.add_argument("--batch-size", type=int, default=8)
    sp_ds.add_argument("--issues", default=None, help="Optional subset of issue indices, e.g. '58' or '0-3,58'")
    sp_ds.add_argument("--members", default=None, help="Optional subset of member indices, e.g. '0-31'")
    sp_ds.add_argument("--save-tmin-tmax", action="store_true", help="Also write synthetic Option-A tmin and tmax 4D fields")
    sp_ds.add_argument("--no-obs", action="store_true", help="Skip downscaling ERA5 obs_anom validation fields")
    sp_ds.add_argument("--no-manifest", action="store_true", help="Skip updating consolidated manifest_v1.json (for parallel GPU workers)")
    sp_ds.add_argument("--overwrite", action="store_true")
    sp_ds.add_argument("--device", default=None)

    sp_man = sub.add_parser("manifest", help="Compile consolidated SHA-256 manifest_v1.json from per-pack summaries")
    _add_common(sp_man)

    return p


def main() -> None:
    args = build_parser().parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    clim_cache: Path = args.clim_cache or (output_dir / "daymet_1deg_doy_clim_1980_2018.npz")

    if args.cmd == "build-clim":
        daymet_root = resolve_daymet_root(args.daymet_root, args.training_dir)
        build_daymet_1deg_climatology(
            daymet_root, clim_cache, start_year=args.start_year, end_year=args.end_year, overwrite=args.overwrite
        )
        return

    if args.cmd == "manifest":
        write_consolidated_manifest(output_dir)
        return

    if not clim_cache.is_file():
        daymet_root = resolve_daymet_root(args.daymet_root, args.training_dir)
        build_daymet_1deg_climatology(daymet_root, clim_cache)

    if args.cmd == "verify-domain":
        verify_domain_equivalence(
            args.handoff_dir, args.training_dir, clim_cache, output_dir, args.tva_geojson,
            arm=args.arm, issue_iso=args.issue, precip_mode=args.precip_mode, device=args.device,
        )
        return

    if args.cmd == "downscale":
        if not args.arm and not args.all_arms:
            raise SystemExit("Specify either --arm <name> or --all-arms")
        arms = list(ALL_ARMS) if args.all_arms else [args.arm]
        issue_idx = _parse_int_list(args.issues)
        member_idx = _parse_int_list(args.members)
        for arm in arms:
            downscale_pack(
                arm=arm,
                handoff_dir=args.handoff_dir,
                training_dir=args.training_dir,
                clim_path=clim_cache,
                output_dir=output_dir,
                tva_geojson=args.tva_geojson,
                precip_mode=args.precip_mode,
                inference_domain=args.inference_domain,
                batch_size=args.batch_size,
                issue_indices=issue_idx,
                member_indices=member_idx,
                save_tmin_tmax=args.save_tmin_tmax,
                include_obs=not args.no_obs,
                overwrite=args.overwrite,
                device=args.device,
            )
        if not args.no_manifest:
            write_consolidated_manifest(output_dir)


if __name__ == "__main__":
    main()
