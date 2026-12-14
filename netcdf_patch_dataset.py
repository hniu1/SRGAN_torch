"""Streaming NetCDF paired LR/HR patch dataset for 1980-2023 North America SRGAN.

Supports both Stage 1 (1deg -> 0p25deg, 4x) and Stage 2 (0p25deg -> trim, 6x)
directly from yearly Daymet/ERA5 NetCDF files without duplicating hundreds of
gigabytes of uncompressed .npy caches.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.distributed as dist
from netCDF4 import Dataset as NetCDFDataset
from torch.utils.data import Dataset

from dataread_mem import StreamingMinMaxScaler


STAGE_SPECS = {
    1: {
        "lr_suffix": "1deg",
        "hr_suffix": "0p25deg",
        "scale_factor": 4,
        "default_lr_patch_size": 16,
        "default_patches_per_day": 32,
        "default_val_patches_per_day": 32,
        "default_max_cached_lr_days": 16000,
        "default_max_cached_hr_days": 16000,
    },
    2: {
        "lr_suffix": "0p25deg",
        "hr_suffix": "trim",
        "scale_factor": 6,
        "default_lr_patch_size": 16,
        "default_patches_per_day": 8,
        "default_val_patches_per_day": 16,
        "default_max_cached_lr_days": 16000,
        "default_max_cached_hr_days": 0,
    },
}


def daymet_nc_path(data_root: Path, var: str, year: int, suffix: str) -> Path:
    return Path(data_root) / f"Daymet_ERA5_{var}_dy_{year}_{suffix}.nc"


def dem_nc_path(dem_root: Path, suffix: str) -> Path:
    return Path(dem_root) / f"VICa_DEM_{suffix}_fill0.nc"


def _clean_values(arr, var: str) -> np.ndarray:
    values = np.asarray(np.ma.filled(arr, 0.0), dtype=np.float32)
    np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if var in ("pr", "prcp"):
        values = np.maximum(values, 0.0)
    return values


def load_scaled_elevations(dem_root: Path, lr_suffix: str, hr_suffix: str, scale_factor: int):
    """Load 2D LR and HR DEMs and scale both using LR elevation min/max.

    Scaling both grids with the LR elevation range matches
    ``pipeline_01b_prepare_hr_elevation.py`` so that
    ``elev_hr_scaled - upscaled(elev_lr_scaled)`` equals the scaled sub-grid
    elevation anomaly.
    """
    with NetCDFDataset(dem_nc_path(dem_root, lr_suffix)) as nc:
        elev_lr = np.squeeze(np.asarray(nc.variables["DEM"][:], dtype=np.float32))
    with NetCDFDataset(dem_nc_path(dem_root, hr_suffix)) as nc:
        elev_hr = np.squeeze(np.asarray(nc.variables["DEM"][:], dtype=np.float32))

    if elev_lr.ndim != 2 or elev_hr.ndim != 2:
        raise ValueError(f"Expected 2D DEMs after squeeze, got {elev_lr.shape} and {elev_hr.shape}")
    expected_hr = (elev_lr.shape[0] * scale_factor, elev_lr.shape[1] * scale_factor)
    if elev_hr.shape != expected_hr:
        raise ValueError(f"HR DEM shape {elev_hr.shape} != expected {expected_hr}")

    lr_min = float(np.min(elev_lr))
    lr_max = float(np.max(elev_lr))
    scale = max(lr_max - lr_min, 1e-12)
    elev_lr_scaled = ((elev_lr - lr_min) / scale).astype(np.float32)
    elev_hr_scaled = ((elev_hr - lr_min) / scale).astype(np.float32)
    return elev_lr_scaled, elev_hr_scaled, {"lr_min": lr_min, "lr_max": lr_max}


def scan_year_metadata(
    data_root: Path,
    var: str,
    years: Sequence[int],
    lr_suffix: str,
    hr_suffix: str,
    scale_factor: int,
):
    """Inspect NetCDF headers once to build year lengths and verify geometry."""
    var_key = f"{var}_dy"
    year_lengths: dict[int, int] = {}
    lr_shape = None
    hr_shape = None
    for year in years:
        lr_path = daymet_nc_path(data_root, var, year, lr_suffix)
        hr_path = daymet_nc_path(data_root, var, year, hr_suffix)
        if not lr_path.exists():
            raise FileNotFoundError(f"Missing LR NetCDF file: {lr_path}")
        if not hr_path.exists():
            raise FileNotFoundError(f"Missing HR NetCDF file: {hr_path}")
        with NetCDFDataset(lr_path) as nc_lr:
            v_lr = nc_lr.variables[var_key]
            t_lr, h_lr, w_lr = (int(v_lr.shape[0]), int(v_lr.shape[1]), int(v_lr.shape[2]))
        with NetCDFDataset(hr_path) as nc_hr:
            v_hr = nc_hr.variables[var_key]
            t_hr, h_hr, w_hr = (int(v_hr.shape[0]), int(v_hr.shape[1]), int(v_hr.shape[2]))
        if t_lr != t_hr:
            raise ValueError(f"Day count mismatch in {year}: LR={t_lr} vs HR={t_hr}")
        if (h_hr, w_hr) != (h_lr * scale_factor, w_lr * scale_factor):
            raise ValueError(
                f"Grid mismatch in {year}: LR={(h_lr, w_lr)}, HR={(h_hr, w_hr)}, scale={scale_factor}"
            )
        if lr_shape is None:
            lr_shape = (h_lr, w_lr)
            hr_shape = (h_hr, w_hr)
        elif (h_lr, w_lr) != lr_shape or (h_hr, w_hr) != hr_shape:
            raise ValueError(f"Inconsistent shapes in year {year}")
        year_lengths[int(year)] = t_lr
    return year_lengths, lr_shape, hr_shape


def fit_minmax_scaler_distributed(
    data_root: Path,
    var: str,
    train_years: Sequence[int],
    lr_suffix: str,
    hr_suffix: str,
    device: torch.device,
    chunk_days: int = 64,
) -> StreamingMinMaxScaler:
    """Compute exact global MinMaxScaler over training years (LR + HR) across DDP ranks."""
    is_distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_distributed else 0
    world_size = dist.get_world_size() if is_distributed else 1

    var_key = f"{var}_dy"
    local_min = float("inf")
    local_max = float("-inf")
    my_years = list(train_years)[rank::world_size]

    for year in my_years:
        for suffix in (lr_suffix, hr_suffix):
            path = daymet_nc_path(data_root, var, year, suffix)
            with NetCDFDataset(path) as nc:
                v = nc.variables[var_key]
                n_days = int(v.shape[0])
                for start in range(0, n_days, chunk_days):
                    stop = min(start + chunk_days, n_days)
                    block = _clean_values(v[start:stop], var)
                    bmin = float(np.min(block))
                    bmax = float(np.max(block))
                    if bmin < local_min:
                        local_min = bmin
                    if bmax > local_max:
                        local_max = bmax

    if is_distributed:
        t_min = torch.tensor([local_min], dtype=torch.float64, device=device)
        t_max = torch.tensor([local_max], dtype=torch.float64, device=device)
        dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
        dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
        global_min = float(t_min.item())
        global_max = float(t_max.item())
    else:
        global_min = local_min
        global_max = local_max

    if not np.isfinite(global_min) or not np.isfinite(global_max):
        raise RuntimeError(f"Non-finite scaler bounds: min={global_min}, max={global_max}")

    scaler = StreamingMinMaxScaler()
    scaler.data_min_ = global_min
    scaler.data_max_ = global_max
    scaler.finalize()
    return scaler


def build_validation_origins(max_row: int, max_col: int, count: int) -> list[tuple[int, int]]:
    """Generate geographically balanced deterministic (row, col) origins across the domain."""
    if count <= 1:
        return [(max_row // 2, max_col // 2)]
    aspect = (max_row + 1) / max(max_col + 1, 1)
    n_rows = max(1, int(round(math.sqrt(count * aspect))))
    n_cols = max(1, int(math.ceil(count / n_rows)))
    while n_rows * n_cols < count:
        n_cols += 1
    rows = [int(round(v)) for v in np.linspace(0, max_row, n_rows)]
    cols = [int(round(v)) for v in np.linspace(0, max_col, n_cols)]
    grid = [(r, c) for r in rows for c in cols]
    if len(grid) == count:
        return grid
    indices = [int(round(i * (len(grid) - 1) / (count - 1))) for i in range(count)]
    return [grid[i] for i in indices]


class NetCDFPatchDaymetDataset(Dataset):
    """Lazy NetCDF paired LR/HR patch dataset with LRU file and day caching.

    Returns ``(x, y, elev_hr)`` where:
      - ``x``: ``(2, lr_patch, lr_patch)`` containing scaled LR variable + scaled LR DEM
      - ``y``: ``(1, hr_patch, hr_patch)`` containing scaled HR target variable
      - ``elev_hr``: ``(1, hr_patch, hr_patch)`` containing scaled HR DEM
    """

    def __init__(
        self,
        data_root: Path,
        var: str,
        years: Sequence[int],
        year_lengths: dict[int, int],
        lr_shape: tuple[int, int],
        hr_shape: tuple[int, int],
        lr_suffix: str,
        hr_suffix: str,
        scaler: StreamingMinMaxScaler,
        elev_lr_scaled: np.ndarray,
        elev_hr_scaled: np.ndarray,
        lr_patch_size: int = 16,
        scale_factor: int = 4,
        patches_per_day: int = 32,
        random_patches: bool = True,
        max_open_files: int = 96,
        max_cached_lr_days: int = 4096,
        max_cached_hr_days: int = 0,
    ):
        self.data_root = Path(data_root)
        self.var = str(var)
        self.var_key = f"{self.var}_dy"
        self.years = [int(y) for y in years]
        self.lr_shape = (int(lr_shape[0]), int(lr_shape[1]))
        self.hr_shape = (int(hr_shape[0]), int(hr_shape[1]))
        self.lr_suffix = str(lr_suffix)
        self.hr_suffix = str(hr_suffix)
        self.scaler = scaler
        self.elev_lr = np.asarray(elev_lr_scaled, dtype=np.float32)
        self.elev_hr = np.asarray(elev_hr_scaled, dtype=np.float32)
        self.lr_patch_size = int(lr_patch_size)
        self.scale_factor = int(scale_factor)
        self.hr_patch_size = self.lr_patch_size * self.scale_factor
        self.patches_per_day = int(patches_per_day)
        self.random_patches = bool(random_patches)
        self.max_open_files = int(max_open_files)
        self.max_cached_lr_days = int(max_cached_lr_days)
        self.max_cached_hr_days = int(max_cached_hr_days)

        lr_h, lr_w = self.lr_shape
        hr_h, hr_w = self.hr_shape
        if self.lr_patch_size <= 0 or self.scale_factor <= 0 or self.patches_per_day <= 0:
            raise ValueError("Patch size, scale factor, and patches_per_day must be positive")
        if self.lr_patch_size > lr_h or self.lr_patch_size > lr_w:
            raise ValueError(f"LR patch {self.lr_patch_size} exceeds LR grid {self.lr_shape}")
        if self.hr_patch_size > hr_h or self.hr_patch_size > hr_w:
            raise ValueError(f"HR patch {self.hr_patch_size} exceeds HR grid {self.hr_shape}")
        if self.elev_lr.shape != self.lr_shape or self.elev_hr.shape != self.hr_shape:
            raise ValueError(
                f"DEM shapes {self.elev_lr.shape}/{self.elev_hr.shape} != "
                f"data shapes {self.lr_shape}/{self.hr_shape}"
            )

        self.max_row = min(lr_h - self.lr_patch_size, (hr_h - self.hr_patch_size) // self.scale_factor)
        self.max_col = min(lr_w - self.lr_patch_size, (hr_w - self.hr_patch_size) // self.scale_factor)

        self.samples: list[tuple[int, int]] = []
        for year in self.years:
            n_days = int(year_lengths[year])
            for day_idx in range(n_days):
                self.samples.append((year, day_idx))

        self._val_origins = build_validation_origins(self.max_row, self.max_col, self.patches_per_day)
        self._handles: OrderedDict[str, NetCDFDataset] = OrderedDict()
        self._lr_day_cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._hr_day_cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

    @property
    def lr_patch_shape(self) -> tuple[int, int]:
        return (self.lr_patch_size, self.lr_patch_size)

    @property
    def hr_patch_shape(self) -> tuple[int, int]:
        return (self.hr_patch_size, self.hr_patch_size)

    def __len__(self) -> int:
        return len(self.samples) * self.patches_per_day

    def _open_nc(self, path: Path) -> NetCDFDataset:
        key = str(path)
        if key in self._handles:
            self._handles.move_to_end(key)
            return self._handles[key]
        ds = NetCDFDataset(path)
        self._handles[key] = ds
        while len(self._handles) > self.max_open_files:
            _, old = self._handles.popitem(last=False)
            old.close()
        return ds

    def _read_lr_crop(self, year: int, day_idx: int, row: int, col: int) -> np.ndarray:
        size = self.lr_patch_size
        if self.max_cached_lr_days > 0:
            key = (year, day_idx)
            if key in self._lr_day_cache:
                self._lr_day_cache.move_to_end(key)
                day_arr = self._lr_day_cache[key]
            else:
                ds = self._open_nc(daymet_nc_path(self.data_root, self.var, year, self.lr_suffix))
                day_arr = _clean_values(ds.variables[self.var_key][day_idx], self.var)
                self._lr_day_cache[key] = day_arr
                while len(self._lr_day_cache) > self.max_cached_lr_days:
                    self._lr_day_cache.popitem(last=False)
            return day_arr[row:row + size, col:col + size]

        ds = self._open_nc(daymet_nc_path(self.data_root, self.var, year, self.lr_suffix))
        raw = ds.variables[self.var_key][day_idx, row:row + size, col:col + size]
        return _clean_values(raw, self.var)

    def _read_hr_crop(self, year: int, day_idx: int, hr_row: int, hr_col: int) -> np.ndarray:
        size = self.hr_patch_size
        if self.max_cached_hr_days > 0:
            key = (year, day_idx)
            if key in self._hr_day_cache:
                self._hr_day_cache.move_to_end(key)
                day_arr = self._hr_day_cache[key]
            else:
                ds = self._open_nc(daymet_nc_path(self.data_root, self.var, year, self.hr_suffix))
                day_arr = _clean_values(ds.variables[self.var_key][day_idx], self.var)
                self._hr_day_cache[key] = day_arr
                while len(self._hr_day_cache) > self.max_cached_hr_days:
                    self._hr_day_cache.popitem(last=False)
            return day_arr[hr_row:hr_row + size, hr_col:hr_col + size]

        ds = self._open_nc(daymet_nc_path(self.data_root, self.var, year, self.hr_suffix))
        raw = ds.variables[self.var_key][day_idx, hr_row:hr_row + size, hr_col:hr_col + size]
        return _clean_values(raw, self.var)

    def _scale_2d(self, arr: np.ndarray) -> np.ndarray:
        # Fast scalar transform equivalent to StreamingMinMaxScaler.transform
        return ((arr - np.float32(self.scaler.data_min_)) / np.float32(self.scaler.scale_)).astype(
            np.float32, copy=False
        )

    def _crop_origin(self, patch_index: int) -> tuple[int, int]:
        if self.random_patches:
            return (
                int(np.random.randint(0, self.max_row + 1)),
                int(np.random.randint(0, self.max_col + 1)),
            )
        return self._val_origins[patch_index]

    def __getitem__(self, index: int):
        sample_index = index // self.patches_per_day
        patch_index = index % self.patches_per_day
        year, day_idx = self.samples[sample_index]

        lr_row, lr_col = self._crop_origin(patch_index)
        hr_row = lr_row * self.scale_factor
        hr_col = lr_col * self.scale_factor

        lr_crop = self._scale_2d(self._read_lr_crop(year, day_idx, lr_row, lr_col))
        hr_crop = self._scale_2d(self._read_hr_crop(year, day_idx, hr_row, hr_col))

        elev_lr_crop = self.elev_lr[lr_row:lr_row + self.lr_patch_size, lr_col:lr_col + self.lr_patch_size]
        elev_hr_crop = self.elev_hr[hr_row:hr_row + self.hr_patch_size, hr_col:hr_col + self.hr_patch_size]

        x = np.stack((lr_crop, elev_lr_crop), axis=0).astype(np.float32, copy=False)
        y = np.ascontiguousarray(hr_crop[None, :, :], dtype=np.float32)
        elev_hr = np.ascontiguousarray(elev_hr_crop[None, :, :], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(elev_hr)

    def close(self) -> None:
        for ds in self._handles.values():
            try:
                ds.close()
            except Exception:
                pass
        self._handles.clear()
        self._lr_day_cache.clear()
        self._hr_day_cache.clear()

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_handles"] = OrderedDict()
        state["_lr_day_cache"] = OrderedDict()
        state["_hr_day_cache"] = OrderedDict()
        return state

    def __del__(self):
        self.close()
