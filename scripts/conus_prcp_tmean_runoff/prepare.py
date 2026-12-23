#!/usr/bin/env python3
"""Prepare aligned 2-stage CONUS (prcp, tmean, runoff) REFINE datasets (1deg -> 0.25deg -> 1/24deg).

Data sources (verified machine-precision alignment < 1e-11 deg):
  - Runoff (CONUS): /lustre/orion/proj-shared/cli138/dr6/runoff/regridded/
      DaymetV4_VIC4_runoff_{1deg,025deg,1_24deg}_{1980..2019}.nc  (var: runoff, mm/day)
  - Daymet_ERA5 (North America, exact nested CONUS slices):
      /lustre/orion/cli138/proj-shared/7hn/SRGAN_patch_training/daymet/long_record/data/
      Daymet_ERA5_{prcp,tmin,tmax}_dy_{1980..2019}_{1deg,0p25deg,trim}.nc
      tmean is computed cleanly as 0.5 * (tmin + tmax) after per-source missing filtering.
  - VICa DEM (North America, exact nested CONUS slices):
      /lustre/orion/cli138/proj-shared/7hn/SRGAN_patch_training/daymet/long_record/dem/
      VICa_DEM_{1deg,0p25deg,trim}_fill0.nc

Design:
  1. Stages uncompressed CONUS 1deg & 0.25deg NetCDFs for prcp and tmean (~3.3 GB total) so
     Stage-1 training avoids gzip row-chunk decompression overhead, while Stage-2 4 km truth
     is lazily indexed directly from the uncompressed source NetCDFs via exact y/x slices
     (zero 170 GB disk duplication).
  2. Verifies runoff mask stationarity across all 40 years (every day on 1deg & 0.25deg;
     start/mid/end days of every year on 4 km) and validates 4 km source units.
  3. Fits leak-free normalization transforms strictly on training years (default 1980-2015)
     at 0.25deg CONUS: log1p_standard for prcp and runoff, standard for tmean.
  4. Precomputes nearest-valid-land index maps for coarse runoff (1deg and 0.25deg) to
     eliminate coastal/border cliff artifacts in REFINE's bilinear residual skip connection
     while keeping static land masks strictly exact.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from netCDF4 import Dataset
from scipy.ndimage import distance_transform_edt

from refine_downscaling.prepare import (
    MISSING_ABS_THRESHOLD,
    _canonical_units,
    normalized_grid_coordinates,
    read_dem,
)
from refine_downscaling.transforms import TransformSpec, default_transform_kind


DEFAULT_DAYMET_ROOT = Path(
    "/lustre/orion/cli138/proj-shared/7hn/SRGAN_patch_training/daymet/long_record/data"
)
DEFAULT_DEM_ROOT = Path(
    "/lustre/orion/cli138/proj-shared/7hn/SRGAN_patch_training/daymet/long_record/dem"
)
DEFAULT_RUNOFF_ROOT = Path("/lustre/orion/proj-shared/cli138/dr6/runoff/regridded")
DEFAULT_WORK_DIR = Path("artifacts/conus_prcp_tmean_runoff_v1")

VARIABLES = ("prcp", "tmean", "runoff")

# Exact integer slices of the North America Daymet_ERA5 / VICa_DEM grids matching
# the CONUS DaymetV4_VIC4_runoff grids to < 1e-11 deg at all 3 nested resolutions.
CONUS_SLICES = {
    "1deg": {"y": (8, 37), "x": (56, 114), "shape": (29, 58), "runoff_suffix": "1deg", "daymet_suffix": "1deg"},
    "0p25deg": {"y": (32, 148), "x": (224, 456), "shape": (116, 232), "runoff_suffix": "025deg", "daymet_suffix": "0p25deg"},
    "trim": {"y": (192, 888), "x": (1344, 2736), "shape": (696, 1392), "runoff_suffix": "1_24deg", "daymet_suffix": "trim"},
}


def year_range(start: int, end: int) -> list[int]:
    if end <= start:
        raise ValueError(f"year end ({end}) must exceed start ({start})")
    return list(range(start, end))


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def _normalize_lon_180(lon: np.ndarray) -> np.ndarray:
    lon = np.asarray(lon, dtype=np.float64)
    return ((lon + 180.0) % 360.0) - 180.0


def verify_grid_alignment(
    daymet_root: Path, runoff_root: Path, dem_root: Path, reference_year: int
) -> dict[str, dict[str, np.ndarray]]:
    """Verify machine-precision coordinate alignment across runoff, Daymet_ERA5, and DEM."""
    coords: dict[str, dict[str, np.ndarray]] = {}
    dem_files = {
        "1deg": dem_root / "VICa_DEM_1deg_fill0.nc",
        "0p25deg": dem_root / "VICa_DEM_0p25deg_fill0.nc",
        "trim": dem_root / "VICa_DEM_trim_fill0.nc",
    }
    for grid_key, spec in CONUS_SLICES.items():
        y0, y1 = spec["y"]
        x0, x1 = spec["x"]
        rpath = runoff_root / f"DaymetV4_VIC4_runoff_{spec['runoff_suffix']}_{reference_year}.nc"
        dpath = daymet_root / f"Daymet_ERA5_prcp_dy_{reference_year}_{spec['daymet_suffix']}.nc"
        mpath = dem_files[grid_key]
        with Dataset(rpath) as rnc, Dataset(dpath) as dnc, Dataset(mpath) as mnc:
            rlat = np.asarray(rnc.variables["lat"][:], dtype=np.float64)
            rlon = _normalize_lon_180(rnc.variables["lon"][:])
            dlat = np.asarray(dnc.variables["lat"][y0:y1], dtype=np.float64)
            dlon = _normalize_lon_180(dnc.variables["lon"][x0:x1])
            mlat = np.asarray(mnc.variables["lat"][y0:y1], dtype=np.float64)
            mlon = _normalize_lon_180(mnc.variables["lon"][x0:x1])
        if (len(rlat), len(rlon)) != spec["shape"]:
            raise ValueError(f"Runoff {grid_key} shape {(len(rlat), len(rlon))} != {spec['shape']}")
        lat_diff_d = float(np.max(np.abs(rlat - dlat)))
        lon_diff_d = float(np.max(np.abs(rlon - dlon)))
        lat_diff_m = float(np.max(np.abs(rlat - mlat)))
        lon_diff_m = float(np.max(np.abs(rlon - mlon)))
        if max(lat_diff_d, lon_diff_d, lat_diff_m, lon_diff_m) > 1e-5:
            raise ValueError(
                f"Coordinate mismatch on {grid_key}: "
                f"daymet=({lat_diff_d:.2e}, {lon_diff_d:.2e}), "
                f"dem=({lat_diff_m:.2e}, {lon_diff_m:.2e})"
            )
        coords[grid_key] = {"lat": rlat, "lon": rlon}
        print(
            f"[align] {grid_key:7s} {spec['shape']}: max diff vs Daymet "
            f"(lat={lat_diff_d:.2e}, lon={lon_diff_d:.2e}), "
            f"vs DEM (lat={lat_diff_m:.2e}, lon={lon_diff_m:.2e})",
            flush=True,
        )
    return coords


def _stage_coarse_year(args: tuple[int, str, str, bool]) -> tuple[int, int]:
    """Create uncompressed CONUS 1deg and 0.25deg prcp & tmean NetCDFs for one year."""
    year, daymet_root_str, out_dir_str, overwrite = args
    daymet_root = Path(daymet_root_str)
    out_dir = Path(out_dir_str)
    day_count: int | None = None

    for grid_key in ("1deg", "0p25deg"):
        spec = CONUS_SLICES[grid_key]
        y0, y1 = spec["y"]
        x0, x1 = spec["x"]
        dsuf = spec["daymet_suffix"]
        prcp_out = out_dir / f"CONUS_prcp_dy_{year}_{grid_key}.nc"
        tmean_out = out_dir / f"CONUS_tmean_dy_{year}_{grid_key}.nc"
        if not overwrite and prcp_out.exists() and tmean_out.exists():
            with Dataset(prcp_out) as pnc, Dataset(tmean_out) as tnc:
                if (
                    pnc.variables["prcp_dy"].shape[-2:] == spec["shape"]
                    and tnc.variables["tmean_dy"].shape[-2:] == spec["shape"]
                ):
                    day_count = int(pnc.variables["prcp_dy"].shape[0])
                    continue

        with (
            Dataset(daymet_root / f"Daymet_ERA5_prcp_dy_{year}_{dsuf}.nc") as psrc,
            Dataset(daymet_root / f"Daymet_ERA5_tmin_dy_{year}_{dsuf}.nc") as tmin_src,
            Dataset(daymet_root / f"Daymet_ERA5_tmax_dy_{year}_{dsuf}.nc") as tmax_src,
        ):
            p_field = psrc.variables["prcp_dy"]
            tmin_field = tmin_src.variables["tmin_dy"]
            tmax_field = tmax_src.variables["tmax_dy"]
            _, p_conv = _canonical_units("prcp", str(getattr(p_field, "units", "")))
            _, tmin_conv = _canonical_units("tmin", str(getattr(tmin_field, "units", "")))
            _, tmax_conv = _canonical_units("tmax", str(getattr(tmax_field, "units", "")))

            prcp = np.asarray(np.ma.filled(p_field[:, y0:y1, x0:x1], np.nan), dtype=np.float32)
            tmin = np.asarray(np.ma.filled(tmin_field[:, y0:y1, x0:x1], np.nan), dtype=np.float32)
            tmax = np.asarray(np.ma.filled(tmax_field[:, y0:y1, x0:x1], np.nan), dtype=np.float32)

            p_valid = np.isfinite(prcp) & (np.abs(prcp) < MISSING_ABS_THRESHOLD)
            if p_conv == "kgm2s_to_mmday":
                prcp[p_valid] *= np.float32(86400.0)
            prcp[p_valid & (prcp < 0.0)] = 0.0
            prcp[~p_valid] = np.nan

            # Filter missing sentinels on each source BEFORE averaging tmin and tmax.
            tmin_valid = np.isfinite(tmin) & (np.abs(tmin) < MISSING_ABS_THRESHOLD)
            tmax_valid = np.isfinite(tmax) & (np.abs(tmax) < MISSING_ABS_THRESHOLD)
            tmin[~tmin_valid] = np.nan
            tmax[~tmax_valid] = np.nan
            if tmin_conv == "kelvin_to_celsius":
                tmin[tmin_valid] -= np.float32(273.15)
            if tmax_conv == "kelvin_to_celsius":
                tmax[tmax_valid] -= np.float32(273.15)
            tmean = (0.5 * (tmin + tmax)).astype(np.float32)
            t_valid = tmin_valid & tmax_valid & np.isfinite(tmean)
            tmean[~t_valid] = np.nan

            lat = np.asarray(psrc.variables["lat"][y0:y1], dtype=np.float64)
            lon = _normalize_lon_180(psrc.variables["lon"][x0:x1])
            time_vals = np.asarray(psrc.variables["time"][:], dtype=np.float64)
            time_units = str(getattr(psrc.variables["time"], "units", f"days since {year}-01-01"))
            calendar = str(getattr(psrc.variables["time"], "calendar", "standard"))
            days = int(prcp.shape[0])
            if tmean.shape != prcp.shape:
                raise ValueError(f"Shape mismatch staging {year}/{grid_key}: {prcp.shape} vs {tmean.shape}")
            day_count = days

        for out_path, nc_name, data, units, long_name in (
            (prcp_out, "prcp_dy", prcp, "mm/day", "daily total precipitation"),
            (tmean_out, "tmean_dy", tmean, "degC", "daily mean temperature (0.5 * (tmin + tmax))"),
        ):
            tmp_path = out_path.with_suffix(".nc.tmp")
            with Dataset(tmp_path, "w", format="NETCDF4") as dst:
                dst.createDimension("time", days)
                dst.createDimension("lat", len(lat))
                dst.createDimension("lon", len(lon))
                tvar = dst.createVariable("time", "f8", ("time",))
                tvar[:] = time_vals
                tvar.units = time_units
                tvar.calendar = calendar
                latv = dst.createVariable("lat", "f8", ("lat",))
                latv[:] = lat
                latv.units = "degrees_north"
                lonv = dst.createVariable("lon", "f8", ("lon",))
                lonv[:] = lon
                lonv.units = "degrees_east"
                var = dst.createVariable(
                    nc_name,
                    "f4",
                    ("time", "lat", "lon"),
                    chunksizes=(1, len(lat), len(lon)),
                    fill_value=np.float32(np.nan),
                )
                var[:] = data
                var.units = units
                var.long_name = long_name
                dst.source_daymet_root = str(daymet_root)
                dst.conus_y_slice = json.dumps([y0, y1])
                dst.conus_x_slice = json.dumps([x0, x1])
            os.replace(tmp_path, out_path)

    assert day_count is not None
    return year, day_count


def verify_all_years_and_masks(
    all_years: Sequence[int],
    daymet_root: Path,
    runoff_root: Path,
    coarse_dir: Path,
) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """Validate all 40 years across all 3 grids, 4km units, and runoff mask stationarity."""
    year_lengths: dict[str, int] = {}
    runoff_masks: dict[str, np.ndarray] = {}

    for year in all_years:
        expected_days = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
        for grid_key, spec in CONUS_SLICES.items():
            rpath = runoff_root / f"DaymetV4_VIC4_runoff_{spec['runoff_suffix']}_{year}.nc"
            with Dataset(rpath) as rnc:
                rfield = rnc.variables["runoff"]
                if rfield.shape != (expected_days, *spec["shape"]):
                    raise ValueError(f"Unexpected runoff shape in {rpath}: {rfield.shape}")
                _, rconv = _canonical_units("runoff", str(getattr(rfield, "units", "")))
                if rconv != "none":
                    raise ValueError(f"Unexpected runoff unit conversion in {rpath}: {rconv}")
                if grid_key in ("1deg", "0p25deg"):
                    # Exhaustively verify every single day across all 40 years on coarse grids.
                    full = np.asarray(np.ma.filled(rfield[:], np.nan), dtype=np.float32)
                    full_valid = np.isfinite(full) & (np.abs(full) < MISSING_ABS_THRESHOLD)
                    ref = runoff_masks.setdefault(grid_key, full_valid[0].copy())
                    if not np.all(full_valid == ref[None]):
                        bad_days = np.flatnonzero(~np.all(full_valid == ref[None], axis=(1, 2)))
                        raise ValueError(
                            f"Runoff mask is not static on {grid_key} in {year} "
                            f"(e.g. day {int(bad_days[0])})"
                        )
                else:
                    # Check start, mid-year, and end-of-year of every year on 4 km grid.
                    for day_idx in (0, expected_days // 2, expected_days - 1):
                        sample = np.asarray(np.ma.filled(rfield[day_idx], np.nan), dtype=np.float32)
                        mask = np.isfinite(sample) & (np.abs(sample) < MISSING_ABS_THRESHOLD)
                        ref = runoff_masks.setdefault(grid_key, mask.copy())
                        if not np.array_equal(mask, ref):
                            raise ValueError(
                                f"Runoff mask is not static on {grid_key} at {year}/day {day_idx}"
                            )

        for grid_key in ("1deg", "0p25deg"):
            for var in ("prcp", "tmean"):
                cpath = coarse_dir / f"CONUS_{var}_dy_{year}_{grid_key}.nc"
                with Dataset(cpath) as cnc:
                    shape = cnc.variables[f"{var}_dy"].shape
                    if shape != (expected_days, *CONUS_SLICES[grid_key]["shape"]):
                        raise ValueError(f"Staged coarse shape mismatch in {cpath}: {shape}")

        for var in ("prcp", "tmin", "tmax"):
            dpath = daymet_root / f"Daymet_ERA5_{var}_dy_{year}_trim.nc"
            with Dataset(dpath) as dnc:
                dfield = dnc.variables[f"{var}_dy"]
                shape = dfield.shape
                if shape[0] != expected_days or shape[1] < 888 or shape[2] < 2736:
                    raise ValueError(f"Daymet 4 km shape mismatch in {dpath}: {shape}")
                _, dconv = _canonical_units(var, str(getattr(dfield, "units", "")))
                if dconv != "none":
                    raise ValueError(
                        f"Unexpected unit conversion ({dconv}) in 4 km source {dpath}; "
                        f"units={getattr(dfield, 'units', '')!r}"
                    )

        year_lengths[str(year)] = expected_days

    for grid_key, mask in runoff_masks.items():
        print(
            f"[mask] runoff {grid_key:7s}: verified static valid={int(mask.sum())}/{mask.size} "
            f"({100.0 * mask.mean():.2f}%)",
            flush=True,
        )
    return year_lengths, runoff_masks


def fit_training_normalization(
    train_years: Sequence[int], coarse_dir: Path, runoff_root: Path
) -> dict:
    """Compute exact double-precision training-only TransformSpecs on the 0.25deg CONUS grid."""
    sums = {var: 0.0 for var in VARIABLES}
    sum_sq = {var: 0.0 for var in VARIABLES}
    counts = {var: 0 for var in VARIABLES}
    neg_clamped = {var: 0 for var in VARIABLES}

    for year in train_years:
        paths = {
            "prcp": (coarse_dir / f"CONUS_prcp_dy_{year}_0p25deg.nc", "prcp_dy"),
            "tmean": (coarse_dir / f"CONUS_tmean_dy_{year}_0p25deg.nc", "tmean_dy"),
            "runoff": (runoff_root / f"DaymetV4_VIC4_runoff_025deg_{year}.nc", "runoff"),
        }
        for var, (path, key) in paths.items():
            kind = default_transform_kind(var)
            with Dataset(path) as nc:
                arr = np.asarray(np.ma.filled(nc.variables[key][:], np.nan), dtype=np.float64)
            valid = np.isfinite(arr) & (np.abs(arr) < MISSING_ABS_THRESHOLD)
            vals = arr[valid]
            if kind == "log1p_standard":
                neg = vals < 0.0
                if neg.any():
                    neg_clamped[var] += int(neg.sum())
                    vals = np.maximum(vals, 0.0)
                vals = np.log1p(vals)
            sums[var] += float(vals.sum(dtype=np.float64))
            sum_sq[var] += float(np.square(vals, dtype=np.float64).sum(dtype=np.float64))
            counts[var] += int(vals.size)

    transforms: dict[str, dict] = {}
    for var in VARIABLES:
        n = counts[var]
        if n == 0:
            raise RuntimeError(f"No valid training samples found for {var}")
        mean = sums[var] / n
        variance = max(sum_sq[var] / n - mean * mean, 1e-12)
        std = float(np.sqrt(variance))
        spec = TransformSpec(name=var, kind=default_transform_kind(var), mean=mean, std=std)
        transforms[var] = spec.to_dict()
        print(
            f"[norm] {var:6s} ({spec.kind:14s}): mean={mean:.6f} std={std:.6f} "
            f"n={n:,} neg_clamped={neg_clamped[var]}",
            flush=True,
        )

    return {
        "variables": list(VARIABLES),
        "transforms": transforms,
        "provenance": {
            "years": [int(y) for y in train_years],
            "grid": "0p25deg",
            "domain": "CONUS (116x232)",
            "method": "all finite daily training values; prcp and runoff log1p_standard; tmean standard",
            "sample_counts": counts,
            "negative_clamped_counts": neg_clamped,
        },
    }


def write_grid_reference(
    output_path: Path,
    coords: Mapping[str, Mapping[str, np.ndarray]],
    runoff_masks: Mapping[str, np.ndarray],
) -> None:
    tmp = output_path.with_suffix(".nc.tmp")
    with Dataset(tmp, "w", format="NETCDF4") as nc:
        for grid_key, lat_name, lon_name, mask_name in (
            ("trim", "lat", "lon", "runoff_mask_4km"),
            ("0p25deg", "lat_025deg", "lon_025deg", "runoff_mask_025deg"),
            ("1deg", "lat_1deg", "lon_1deg", "runoff_mask_1deg"),
        ):
            lat = coords[grid_key]["lat"]
            lon = coords[grid_key]["lon"]
            nc.createDimension(lat_name, len(lat))
            nc.createDimension(lon_name, len(lon))
            vlat = nc.createVariable(lat_name, "f8", (lat_name,))
            vlat[:] = lat
            vlat.standard_name = "latitude"
            vlat.units = "degrees_north"
            vlon = nc.createVariable(lon_name, "f8", (lon_name,))
            vlon[:] = lon
            vlon.standard_name = "longitude"
            vlon.units = "degrees_east"
            vmask = nc.createVariable(mask_name, "i1", (lat_name, lon_name), zlib=True, complevel=2)
            vmask[:] = runoff_masks[grid_key].astype(np.int8)
            vmask.long_name = f"Static CONUS VIC4 runoff valid land mask on {grid_key}"
        nc.Conventions = "CF-1.8"
        nc.title = "CONUS 2-stage REFINE (prcp, tmean, runoff) nested grid coordinates and runoff masks"
    os.replace(tmp, output_path)


def _compute_nearest_indices(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        raise ValueError("Cannot compute nearest-valid indices for an empty mask")
    _, (iy, ix) = distance_transform_edt(~mask, return_indices=True)
    return np.stack([iy.astype(np.int32), ix.astype(np.int32)], axis=0)


def _write_stage_bundle(
    stage: int,
    stage_data_dir: Path,
    lr_key: str,
    hr_key: str,
    scale_factor: int,
    lr_res_deg: float,
    hr_res_deg: float,
    split_years: Mapping[str, Sequence[int]],
    year_lengths: Mapping[str, int],
    normalization: Mapping[str, object],
    normalization_path: Path,
    dem_root: Path,
    daymet_root: Path,
    runoff_root: Path,
    coarse_dir: Path,
    runoff_masks: Mapping[str, np.ndarray],
) -> dict:
    lr_spec = CONUS_SLICES[lr_key]
    hr_spec = CONUS_SLICES[hr_key]
    dem_names = {
        "1deg": "VICa_DEM_1deg_fill0.nc",
        "0p25deg": "VICa_DEM_0p25deg_fill0.nc",
        "trim": "VICa_DEM_trim_fill0.nc",
    }
    dem_lr_full = read_dem(dem_root / dem_names[lr_key])
    dem_hr_full = read_dem(dem_root / dem_names[hr_key])
    elevation_lr = dem_lr_full[lr_spec["y"][0]:lr_spec["y"][1], lr_spec["x"][0]:lr_spec["x"][1]]
    elevation_hr = dem_hr_full[hr_spec["y"][0]:hr_spec["y"][1], hr_spec["x"][0]:hr_spec["x"][1]]
    if elevation_lr.shape != lr_spec["shape"] or elevation_hr.shape != hr_spec["shape"]:
        raise ValueError(
            f"Stage {stage} DEM slice mismatch: {elevation_lr.shape}, {elevation_hr.shape}"
        )
    finite_hr = elevation_hr[np.isfinite(elevation_hr)]
    elevation_mean = float(finite_hr.mean(dtype=np.float64))
    elevation_std = max(float(finite_hr.std(dtype=np.float64)), 1e-6)

    shared = stage_data_dir / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    np.save(shared / "elevation_lr.npy", np.nan_to_num(elevation_lr, nan=elevation_mean).astype(np.float32))
    np.save(shared / "elevation_hr.npy", np.nan_to_num(elevation_hr, nan=elevation_mean).astype(np.float32))
    np.save(shared / "coordinates_lr.npy", normalized_grid_coordinates(*lr_spec["shape"]))
    np.save(shared / "coordinates_hr.npy", normalized_grid_coordinates(*hr_spec["shape"]))
    # Domain validity = finite DEM (100% of CONUS bounding box); per-variable masks
    # handle runoff's CONUS-land mask cleanly while preserving ocean/border prcp & tmean.
    np.save(shared / "valid_lr.npy", np.isfinite(elevation_lr).astype(np.float32))
    np.save(shared / "valid_hr.npy", np.isfinite(elevation_hr).astype(np.float32))
    np.save(shared / "runoff_valid_lr.npy", runoff_masks[lr_key].astype(np.float32))
    np.save(shared / "runoff_valid_hr.npy", runoff_masks[hr_key].astype(np.float32))
    np.save(shared / "nearest_lr_runoff.npy", _compute_nearest_indices(runoff_masks[lr_key]))

    split_records = {}
    for split in ("train", "val", "test"):
        years = [int(y) for y in split_years[split]]
        samples = sum(int(year_lengths[str(y)]) for y in years)
        split_records[split] = {"years": years, "samples": samples}
        time_arr = np.empty((samples, 2), dtype=np.int16)
        offset = 0
        for year in years:
            days = int(year_lengths[str(year)])
            time_arr[offset:offset + days, 0] = year
            time_arr[offset:offset + days, 1] = np.arange(1, days + 1, dtype=np.int16)
            offset += days
        np.save(shared / f"time_{split}.npy", time_arr)

    rel_coarse = os.path.relpath(coarse_dir, stage_data_dir)
    if stage == 1:
        source_variables = {
            "prcp": {
                "lr": {"path_template": f"{rel_coarse}/CONUS_prcp_dy_{{year}}_1deg.nc", "nc_variable": "prcp_dy"},
                "hr": {"path_template": f"{rel_coarse}/CONUS_prcp_dy_{{year}}_0p25deg.nc", "nc_variable": "prcp_dy"},
            },
            "tmean": {
                "lr": {"path_template": f"{rel_coarse}/CONUS_tmean_dy_{{year}}_1deg.nc", "nc_variable": "tmean_dy"},
                "hr": {"path_template": f"{rel_coarse}/CONUS_tmean_dy_{{year}}_0p25deg.nc", "nc_variable": "tmean_dy"},
            },
            "runoff": {
                "lr": {"path_template": str(runoff_root / "DaymetV4_VIC4_runoff_1deg_{year}.nc"), "nc_variable": "runoff"},
                "hr": {"path_template": str(runoff_root / "DaymetV4_VIC4_runoff_025deg_{year}.nc"), "nc_variable": "runoff"},
            },
        }
    else:
        y0, y1 = CONUS_SLICES["trim"]["y"]
        x0, x1 = CONUS_SLICES["trim"]["x"]
        source_variables = {
            "prcp": {
                "lr": {"path_template": f"{rel_coarse}/CONUS_prcp_dy_{{year}}_0p25deg.nc", "nc_variable": "prcp_dy"},
                "hr": {
                    "path_template": str(daymet_root / "Daymet_ERA5_prcp_dy_{year}_trim.nc"),
                    "nc_variable": "prcp_dy",
                    "y_slice": [y0, y1],
                    "x_slice": [x0, x1],
                },
            },
            "tmean": {
                "lr": {"path_template": f"{rel_coarse}/CONUS_tmean_dy_{{year}}_0p25deg.nc", "nc_variable": "tmean_dy"},
                "hr": {
                    "op": "mean",
                    "sources": [
                        {
                            "path_template": str(daymet_root / "Daymet_ERA5_tmin_dy_{year}_trim.nc"),
                            "nc_variable": "tmin_dy",
                            "y_slice": [y0, y1],
                            "x_slice": [x0, x1],
                        },
                        {
                            "path_template": str(daymet_root / "Daymet_ERA5_tmax_dy_{year}_trim.nc"),
                            "nc_variable": "tmax_dy",
                            "y_slice": [y0, y1],
                            "x_slice": [x0, x1],
                        },
                    ],
                },
            },
            "runoff": {
                "lr": {"path_template": str(runoff_root / "DaymetV4_VIC4_runoff_025deg_{year}.nc"), "nc_variable": "runoff"},
                "hr": {"path_template": str(runoff_root / "DaymetV4_VIC4_runoff_1_24deg_{year}.nc"), "nc_variable": "runoff"},
            },
        }

    variable_metadata = {
        "prcp": {
            "source_units": "mm/dy",
            "units": "mm/day",
            "unit_conversion": "none",
            "long_name": "daily total precipitation",
        },
        "tmean": {
            "source_units": "C",
            "units": "degC",
            "unit_conversion": "none",
            "long_name": "daily mean temperature (0.5 * (tmin + tmax))",
        },
        "runoff": {
            "source_units": "mm/day",
            "units": "mm/day",
            "unit_conversion": "none",
            "long_name": "total runoff (baseflow + surface runoff)",
        },
    }

    manifest = {
        "format_version": 3,
        "storage_layout": "netcdf_patch_index",
        "stage": stage,
        "domain": "CONUS",
        "variables": list(VARIABLES),
        "scale_factor": scale_factor,
        "lr_resolution_degrees": lr_res_deg,
        "hr_resolution_degrees": hr_res_deg,
        "lr_shape": list(lr_spec["shape"]),
        "hr_shape": list(hr_spec["shape"]),
        "splits": split_records,
        "year_lengths": dict(year_lengths),
        "transforms": normalization["transforms"],
        "normalization_provenance": normalization["provenance"],
        "variable_metadata": variable_metadata,
        "static": {"elevation_mean": elevation_mean, "elevation_std": elevation_std},
        "source": {
            "data_root": rel_coarse,
            "dem_root": str(dem_root),
            "daymet_root": str(daymet_root),
            "runoff_root": str(runoff_root),
            "normalization_manifest": os.path.relpath(normalization_path, stage_data_dir),
            "lr_suffix": lr_key,
            "hr_suffix": hr_key,
            "variables": source_variables,
        },
        "data_quality": {
            "per_variable_masks": True,
            "lr_invalid_fill": "nearest",
            "policy": (
                "Per-variable loss masks keep prcp/tmean supervised across full CONUS box "
                "and runoff strictly on valid VIC4 CONUS land; invalid coarse runoff cells "
                "use nearest-valid-land extrapolation for smooth coastal/border residuals "
                "while static masks retain exact land validity."
            ),
            "negative_fluxes": "prcp and runoff clamped to >= 0 on read",
        },
    }
    _atomic_write_json(stage_data_dir / "manifest.json", manifest)
    print(f"[manifest] Wrote Stage-{stage} manifest: {stage_data_dir / 'manifest.json'}", flush=True)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--daymet-root", type=Path, default=DEFAULT_DAYMET_ROOT)
    parser.add_argument("--dem-root", type=Path, default=DEFAULT_DEM_ROOT)
    parser.add_argument("--runoff-root", type=Path, default=DEFAULT_RUNOFF_ROOT)
    parser.add_argument("--train-start", type=int, default=1980)
    parser.add_argument("--train-end", type=int, default=2016)
    parser.add_argument("--val-start", type=int, default=2016)
    parser.add_argument("--val-end", type=int, default=2018)
    parser.add_argument("--test-start", type=int, default=2018)
    parser.add_argument("--test-end", type=int, default=2020)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    work_dir = args.work_dir.resolve()
    daymet_root = args.daymet_root.resolve()
    dem_root = args.dem_root.resolve()
    runoff_root = args.runoff_root.resolve()

    splits = {
        "train": year_range(args.train_start, args.train_end),
        "val": year_range(args.val_start, args.val_end),
        "test": year_range(args.test_start, args.test_end),
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(splits[a]) & set(splits[b]):
            raise ValueError(f"Chronological splits overlap: {a} and {b}")
    all_years = sorted({y for ys in splits.values() for y in ys})

    print(
        f"[prepare] CONUS (prcp, tmean, runoff) 2-stage prep -> {work_dir}\n"
        f"          train={splits['train'][0]}..{splits['train'][-1]} ({len(splits['train'])}y) "
        f"val={splits['val'][0]}..{splits['val'][-1]} ({len(splits['val'])}y) "
        f"test={splits['test'][0]}..{splits['test'][-1]} ({len(splits['test'])}y)",
        flush=True,
    )

    coords = verify_grid_alignment(daymet_root, runoff_root, dem_root, all_years[0])

    coarse_dir = work_dir / "source_conus_coarse"
    coarse_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(y, str(daymet_root), str(coarse_dir), args.overwrite) for y in all_years]
    if args.workers > 1:
        # Use spawn after parent HDF5/NetCDF4 reads to avoid post-init fork deadlocks.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            for year, days in pool.map(_stage_coarse_year, tasks):
                if year % 10 == 0 or year == all_years[-1]:
                    print(f"[stage] Staged CONUS 1deg & 0.25deg prcp/tmean through {year} ({days}d)", flush=True)
    else:
        for task in tasks:
            year, days = _stage_coarse_year(task)
            if year % 10 == 0 or year == all_years[-1]:
                print(f"[stage] Staged CONUS 1deg & 0.25deg prcp/tmean through {year} ({days}d)", flush=True)

    year_lengths, runoff_masks = verify_all_years_and_masks(
        all_years, daymet_root, runoff_root, coarse_dir
    )

    normalization = fit_training_normalization(splits["train"], coarse_dir, runoff_root)
    norm_path = work_dir / "normalization.json"
    _atomic_write_json(norm_path, normalization)

    write_grid_reference(work_dir / "grid_reference_conus_4km.nc", coords, runoff_masks)

    _write_stage_bundle(
        stage=1,
        stage_data_dir=work_dir / "stage1/data",
        lr_key="1deg",
        hr_key="0p25deg",
        scale_factor=4,
        lr_res_deg=1.0,
        hr_res_deg=0.25,
        split_years=splits,
        year_lengths=year_lengths,
        normalization=normalization,
        normalization_path=norm_path,
        dem_root=dem_root,
        daymet_root=daymet_root,
        runoff_root=runoff_root,
        coarse_dir=coarse_dir,
        runoff_masks=runoff_masks,
    )
    _write_stage_bundle(
        stage=2,
        stage_data_dir=work_dir / "stage2/data",
        lr_key="0p25deg",
        hr_key="trim",
        scale_factor=6,
        lr_res_deg=0.25,
        hr_res_deg=1.0 / 24.0,
        split_years=splits,
        year_lengths=year_lengths,
        normalization=normalization,
        normalization_path=norm_path,
        dem_root=dem_root,
        daymet_root=daymet_root,
        runoff_root=runoff_root,
        coarse_dir=coarse_dir,
        runoff_masks=runoff_masks,
    )
    print("[prepare] CONUS Stage-1 and Stage-2 data preparation complete.", flush=True)


if __name__ == "__main__":
    main()
