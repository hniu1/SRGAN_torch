"""Lazy NetCDF patch/full-field datasets for 0.25-degree to 1/24-degree Stage 2."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import _crop_with_reflection, _validation_origins
from .prepare import MISSING_ABS_THRESHOLD
from .stage2_prepare import stage2_source_path
from .transforms import (
    PRECIPITATION_NAMES,
    RUNOFF_NAMES,
    TransformSpec,
    forward_numpy,
    specs_from_manifest,
    transform_channels_numpy,
)


def load_stage2_manifest(data_dir: Path) -> dict:
    path = Path(data_dir) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text())
    if manifest.get("format_version") != 3 or manifest.get("storage_layout") != "netcdf_patch_index":
        raise ValueError(f"Unsupported Stage-2 manifest: {path}")
    for key in ("data_root", "dem_root", "normalization_manifest"):
        if key in manifest.get("source", {}):
            value = Path(manifest["source"][key])
            if not value.is_absolute():
                manifest["source"][key] = str((path.parent / value).resolve())
    _validate_stage1_predictions(manifest)
    return manifest


def _validate_stage1_predictions(manifest: dict) -> None:
    """Stage-1 outputs used as Stage-2 inputs must have clean provenance.

    Validation and test inputs must come from a Stage-1 model that never saw
    those years; training inputs may be in sample only when the manifest says so.
    """
    predictions = manifest.get("stage1_predictions")
    if not predictions:
        return
    allowed = set(manifest["splits"]["train"]["years"])
    for split, split_record in manifest["splits"].items():
        for year in split_record["years"]:
            record = predictions.get("years", {}).get(str(year))
            if not record or not record.get("path_template") or not record.get("checkpoint"):
                raise ValueError(f"Missing Stage-1 prediction provenance for {split}/{year}")
            training_years = record.get("checkpoint_training_years")
            allow_in_sample = split == "train" and predictions.get("allow_in_sample_training") is True
            if training_years is None or (year in training_years and not allow_in_sample):
                raise ValueError(f"Stage-1 inputs must be out of sample for {split}/{year}")
            if not set(training_years) <= allowed:
                raise ValueError(f"Stage-1 checkpoint used held-out years for {split}/{year}")


def _select_variables(manifest: dict, requested: Sequence[str] | None) -> tuple[str, ...]:
    available = tuple(str(name) for name in manifest["variables"])
    selected = available if requested is None else tuple(str(name) for name in requested)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Stage-2 variables must be non-empty and unique")
    missing = set(selected) - set(available)
    if missing:
        raise ValueError(f"Stage-2 variables are not indexed: {sorted(missing)}")
    return selected


def _direct_crop(
    field,
    day: int,
    row: int,
    col: int,
    height: int,
    width: int,
    y_offset: int = 0,
    x_offset: int = 0,
    domain_h: int | None = None,
    domain_w: int | None = None,
) -> np.ndarray:
    source_h = int(field.shape[-2]) if domain_h is None else int(domain_h)
    source_w = int(field.shape[-1]) if domain_w is None else int(domain_w)
    top = max(-row, 0)
    left = max(-col, 0)
    bottom = max(row + height - source_h, 0)
    right = max(col + width - source_w, 0)
    row0, row1 = max(row, 0), min(row + height, source_h)
    col0, col1 = max(col, 0), min(col + width, source_w)
    values = np.asarray(
        np.ma.filled(
            field[day, y_offset + row0:y_offset + row1, x_offset + col0:x_offset + col1],
            np.nan,
        ),
        dtype=np.float32,
    )
    if top or bottom or left or right:
        values = np.pad(values, ((top, bottom), (left, right)), mode="reflect")
    if values.shape != (height, width):
        raise RuntimeError(f"NetCDF crop produced {values.shape}, expected {(height, width)}")
    return values


def _direct_full(
    field,
    day: int,
    y_offset: int = 0,
    x_offset: int = 0,
    domain_h: int | None = None,
    domain_w: int | None = None,
) -> np.ndarray:
    if domain_h is None and domain_w is None and y_offset == 0 and x_offset == 0:
        sliced = field[day]
    else:
        source_h = int(field.shape[-2]) if domain_h is None else int(domain_h)
        source_w = int(field.shape[-1]) if domain_w is None else int(domain_w)
        sliced = field[day, y_offset:y_offset + source_h, x_offset:x_offset + source_w]
    return np.asarray(np.ma.filled(sliced, np.nan), dtype=np.float32)


def _slice_bounds(descriptor: dict) -> tuple[int, int, int | None, int | None]:
    y_slice = descriptor.get("y_slice")
    x_slice = descriptor.get("x_slice")
    if y_slice is not None:
        y0, y1 = int(y_slice[0]), int(y_slice[1])
        domain_h: int | None = y1 - y0
    else:
        y0, domain_h = 0, None
    if x_slice is not None:
        x0, x1 = int(x_slice[0]), int(x_slice[1])
        domain_w: int | None = x1 - x0
    else:
        x0, domain_w = 0, None
    return y0, x0, domain_h, domain_w


class _Stage2SourceMixin:
    def _initialize_source(
        self, data_dir: Path, split: str, variable_names: Sequence[str] | None,
        use_stage1_predictions: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.manifest = load_stage2_manifest(self.data_dir)
        # With a stage1_predictions manifest, LR inputs are the Stage-1 model's
        # output (what Stage 2 receives in the cascade). False reads the true
        # coarse reference instead, e.g. to score Stage 2 in isolation.
        self.stage1_predictions = (
            self.manifest.get("stage1_predictions") if use_stage1_predictions else None
        )
        self.variable_names = _select_variables(self.manifest, variable_names)
        self.specs: dict[str, TransformSpec] = specs_from_manifest(self.manifest)
        self.split = split
        self.scale_factor = int(self.manifest["scale_factor"])
        self.lr_shape = tuple(int(value) for value in self.manifest["lr_shape"])
        self.hr_shape = tuple(int(value) for value in self.manifest["hr_shape"])
        self.time = np.load(self.data_dir / "shared" / f"time_{split}.npy", mmap_mode="r")
        source = self.manifest["source"]
        self.data_root = Path(source["data_root"]) if "data_root" in source else self.data_dir
        self.lr_suffix = str(source.get("lr_suffix", "lr"))
        self.hr_suffix = str(source.get("hr_suffix", "hr"))
        self.variable_sources: dict[str, dict] | None = source.get("variables")
        quality = self.manifest.get("data_quality", {})
        self.per_variable_masks = bool(quality.get("per_variable_masks", False))
        self.lr_invalid_fill = str(quality.get("lr_invalid_fill", "zero"))
        if self.lr_invalid_fill not in {"zero", "nearest"}:
            raise ValueError(f"Unsupported lr_invalid_fill: {self.lr_invalid_fill!r}")
        self.nearest_lr_indices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if self.lr_invalid_fill == "nearest":
            shared = self.data_dir / "shared"
            for name in self.variable_names:
                idx_path = shared / f"nearest_lr_{name}.npy"
                if idx_path.exists():
                    indices = np.load(idx_path)
                    if indices.shape != (2, *self.lr_shape):
                        raise ValueError(
                            f"nearest_lr index map shape mismatch for {name}: "
                            f"{indices.shape} != {(2, *self.lr_shape)}"
                        )
                    self.nearest_lr_indices[name] = (
                        np.asarray(indices[0], dtype=np.intp),
                        np.asarray(indices[1], dtype=np.intp),
                    )
        self._handles: OrderedDict[str, object] = OrderedDict()
        # Hold all training years x variables open per worker to avoid Lustre HDF5 open/close thrashing.
        self.max_open_files = 512

    def _dataset(self, path: Path):
        key = str(path)
        if key in self._handles:
            dataset = self._handles.pop(key)
            self._handles[key] = dataset
            return dataset
        try:
            from netCDF4 import Dataset as NetCDFDataset
        except ImportError as exc:
            raise RuntimeError("netCDF4 is required for Stage-2 patch reads") from exc
        dataset = NetCDFDataset(path)
        self._handles[key] = dataset
        while len(self._handles) > self.max_open_files:
            _, old = self._handles.popitem(last=False)
            old.close()
        return dataset

    def _uses_predictions(self, suffix: str | None) -> bool:
        return bool(self.stage1_predictions) and suffix == self.lr_suffix

    def _resolve_path(self, template: str, variable: str, year: int) -> Path:
        path = Path(template.format(variable=variable, year=year))
        if not path.is_absolute():
            path = (self.data_dir / path).resolve()
        return path

    def _descriptor(self, variable: str, suffix: str) -> dict | None:
        if not self.variable_sources or variable not in self.variable_sources:
            return None
        role = "lr" if suffix == self.lr_suffix else "hr"
        return self.variable_sources[variable][role]

    def _field(self, variable: str, year: int, suffix: str):
        if self._uses_predictions(suffix):
            record = self.stage1_predictions["years"][str(year)]
            path = self._resolve_path(record["path_template"], variable, year)
            ds = self._dataset(path)
            nc_var = f"{variable}_dy" if f"{variable}_dy" in ds.variables else variable
            field = ds.variables[nc_var]
            expected_units = self.manifest["variable_metadata"][variable]["units"]
            if getattr(field, "units", None) != expected_units:
                raise ValueError(f"Stage-1 prediction units must be {expected_units}: {path}")
            expected = (int(self.manifest["year_lengths"][str(year)]), *self.lr_shape)
            if field.shape != expected:
                raise ValueError(f"Stage-1 prediction shape differs: {path}: {field.shape} != {expected}")
            return field
        path = stage2_source_path(self.data_root, variable, year, suffix)
        ds = self._dataset(path)
        nc_var = f"{variable}_dy" if f"{variable}_dy" in ds.variables else variable
        return ds.variables[nc_var]

    def _clean(self, values: np.ndarray, variable: str, suffix: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        valid = np.isfinite(values) & (np.abs(values) < MISSING_ABS_THRESHOLD)
        metadata = self.manifest.get("variable_metadata", {}).get(variable, {})
        conversion = metadata.get("unit_conversion", "none")
        # Stage-1 predictions are already written in canonical units.
        if conversion == "kelvin_to_celsius" and not self._uses_predictions(suffix):
            values = values.copy()
            values[valid] -= np.float32(273.15)
        elif conversion == "kgm2s_to_mmday" and not self._uses_predictions(suffix):
            values = values.copy()
            values[valid] *= np.float32(86400.0)
        if variable.lower() in (PRECIPITATION_NAMES | RUNOFF_NAMES):
            values = values.copy()
            values[valid & (values < 0.0)] = 0.0
        if not np.all(valid | np.isnan(values)):
            values = values.copy()
            values[~valid] = np.nan
        return values, valid

    def _read_descriptor_patch(
        self, descriptor: dict, variable: str, year: int, day: int,
        row: int, col: int, height: int, width: int,
    ) -> np.ndarray:
        if descriptor.get("op") == "mean":
            parts = []
            for sub in descriptor["sources"]:
                arr = self._read_descriptor_patch(sub, variable, year, day, row, col, height, width)
                invalid = ~np.isfinite(arr) | (np.abs(arr) >= MISSING_ABS_THRESHOLD)
                if invalid.any():
                    arr = arr.copy()
                    arr[invalid] = np.nan
                parts.append(arr)
            stacked = np.stack(parts, axis=0)
            return np.mean(stacked, axis=0, dtype=np.float32)
        path = self._resolve_path(descriptor["path_template"], variable, year)
        ds = self._dataset(path)
        nc_var = descriptor.get("nc_variable")
        if nc_var is None:
            nc_var = f"{variable}_dy" if f"{variable}_dy" in ds.variables else variable
        y0, x0, dom_h, dom_w = _slice_bounds(descriptor)
        return _direct_crop(
            ds.variables[nc_var], day, row, col, height, width,
            y_offset=y0, x_offset=x0, domain_h=dom_h, domain_w=dom_w,
        )

    def _read_descriptor_full(
        self, descriptor: dict, variable: str, year: int, day: int,
    ) -> np.ndarray:
        if descriptor.get("op") == "mean":
            parts = []
            for sub in descriptor["sources"]:
                arr = self._read_descriptor_full(sub, variable, year, day)
                invalid = ~np.isfinite(arr) | (np.abs(arr) >= MISSING_ABS_THRESHOLD)
                if invalid.any():
                    arr = arr.copy()
                    arr[invalid] = np.nan
                parts.append(arr)
            stacked = np.stack(parts, axis=0)
            return np.mean(stacked, axis=0, dtype=np.float32)
        path = self._resolve_path(descriptor["path_template"], variable, year)
        ds = self._dataset(path)
        nc_var = descriptor.get("nc_variable")
        if nc_var is None:
            nc_var = f"{variable}_dy" if f"{variable}_dy" in ds.variables else variable
        y0, x0, dom_h, dom_w = _slice_bounds(descriptor)
        return _direct_full(
            ds.variables[nc_var], day,
            y_offset=y0, x_offset=x0, domain_h=dom_h, domain_w=dom_w,
        )

    def _read_patch(
        self, variable: str, year: int, day: int, suffix: str,
        row: int, col: int, height: int, width: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._uses_predictions(suffix):
            descriptor = self._descriptor(variable, suffix)
            if descriptor is not None:
                values = self._read_descriptor_patch(
                    descriptor, variable, year, day, row, col, height, width
                )
                return self._clean(values, variable, suffix)
        values = _direct_crop(self._field(variable, year, suffix), day, row, col, height, width)
        return self._clean(values, variable, suffix)

    def _read_full(self, variable: str, year: int, day: int, suffix: str) -> tuple[np.ndarray, np.ndarray]:
        if not self._uses_predictions(suffix):
            descriptor = self._descriptor(variable, suffix)
            if descriptor is not None:
                values = self._read_descriptor_full(descriptor, variable, year, day)
                return self._clean(values, variable, suffix)
        field = self._field(variable, year, suffix)
        values = np.asarray(np.ma.filled(field[day], np.nan), dtype=np.float32)
        return self._clean(values, variable, suffix)

    def _fill_invalid_full(
        self, values: np.ndarray, valid: np.ndarray, variable: str, fallback: float = 0.0
    ) -> np.ndarray:
        if variable in self.nearest_lr_indices:
            iy, ix = self.nearest_lr_indices[variable]
            safe = np.where(valid, values, np.float32(fallback))
            filled = np.where(valid, safe, safe[iy, ix])
            # Guard against unexpected transient NaN at a normally-valid neighbor.
            still_bad = ~np.isfinite(filled) | (~valid & ~valid[iy, ix])
            if still_bad.any():
                filled = np.where(still_bad, np.float32(fallback), filled)
            return filled.astype(np.float32, copy=False)
        return np.where(valid, values, np.float32(fallback)).astype(np.float32, copy=False)

    def close(self) -> None:
        for dataset in self._handles.values():
            dataset.close()
        self._handles.clear()

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_handles"] = OrderedDict()
        return state

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Stage2NetCDFPatchDataset(_Stage2SourceMixin, Dataset):
    """Read only the aligned LR/HR crop requested for one training sample."""

    def __init__(
        self,
        data_dir: Path,
        split: str,
        core_size: int = 8,
        halo: int = 2,
        patches_per_day: int = 8,
        random_patches: bool = True,
        variable_names: Sequence[str] | None = None,
        target_variables: Sequence[str] | None = None,
        use_stage1_predictions: bool = True,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        self._initialize_source(data_dir, split, variable_names, use_stage1_predictions)
        # Inputs are every selected variable; targets may be a subset.
        self.target_variables = (
            self.variable_names if target_variables is None else tuple(str(name) for name in target_variables)
        )
        if not self.target_variables or set(self.target_variables) - set(self.variable_names):
            raise ValueError("target_variables must be a non-empty subset of the input variables")
        self.core_size = int(core_size)
        self.halo = int(halo)
        self.context_size = self.core_size + 2 * self.halo
        self.patches_per_day = int(patches_per_day)
        self.random_patches = bool(random_patches)
        if self.core_size <= 0 or self.halo < 0 or self.patches_per_day <= 0:
            raise ValueError("Invalid Stage-2 patch geometry")
        if self.core_size > min(self.lr_shape):
            raise ValueError("Stage-2 core exceeds the LR field")

        shared = self.data_dir / "shared"
        self.elevation_lr = np.load(shared / "elevation_lr.npy", mmap_mode="r")
        self.elevation_hr = np.load(shared / "elevation_hr.npy", mmap_mode="r")
        self.coordinates_lr = np.load(shared / "coordinates_lr.npy", mmap_mode="r")
        self.coordinates_hr = np.load(shared / "coordinates_hr.npy", mmap_mode="r")
        self.domain_valid_lr = np.load(shared / "valid_lr.npy", mmap_mode="r")
        self.domain_valid_hr = np.load(shared / "valid_hr.npy", mmap_mode="r")
        self._extra_static_hr_masks = [
            np.load(shared / f"{name}_valid_hr.npy", mmap_mode="r")
            for name in self.variable_names
            if name not in self.target_variables and (shared / f"{name}_valid_hr.npy").exists()
        ]
        self.elevation_mean = float(self.manifest["static"]["elevation_mean"])
        self.elevation_std = float(self.manifest["static"]["elevation_std"])
        self._deterministic_origins = _validation_origins(
            self.lr_shape[0], self.lr_shape[1], self.core_size, self.patches_per_day
        )

    def __len__(self) -> int:
        return int(self.time.shape[0]) * self.patches_per_day

    def _origin(self, patch_index: int) -> tuple[int, int]:
        if not self.random_patches:
            return self._deterministic_origins[patch_index]
        # Use PyTorch's per-worker RNG so DataLoader workers never sample duplicate origins.
        return (
            int(torch.randint(0, self.lr_shape[0] - self.core_size + 1, (1,)).item()),
            int(torch.randint(0, self.lr_shape[1] - self.core_size + 1, (1,)).item()),
        )

    def _static_patch(
        self, row: int, col: int, valid_lr: np.ndarray, valid_hr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        size = self.context_size
        factor = self.scale_factor
        hr_size = size * factor
        lr_elevation = _crop_with_reflection(self.elevation_lr, row, col, size, size)[None]
        lr_coordinates = _crop_with_reflection(self.coordinates_lr, row, col, size, size)
        domain_lr = _crop_with_reflection(self.domain_valid_lr, row, col, size, size) > 0.5
        hr_elevation = _crop_with_reflection(
            self.elevation_hr, row * factor, col * factor, hr_size, hr_size
        )[None]
        hr_coordinates = _crop_with_reflection(
            self.coordinates_hr, row * factor, col * factor, hr_size, hr_size
        )
        domain_hr = _crop_with_reflection(
            self.domain_valid_hr, row * factor, col * factor, hr_size, hr_size
        ) > 0.5
        lr_elevation = (lr_elevation.astype(np.float32) - self.elevation_mean) / self.elevation_std
        hr_elevation = (hr_elevation.astype(np.float32) - self.elevation_mean) / self.elevation_std
        static_lr = np.concatenate([
            lr_elevation, lr_coordinates.astype(np.float32), (valid_lr & domain_lr)[None].astype(np.float32)
        ])
        static_hr = np.concatenate([
            hr_elevation, hr_coordinates.astype(np.float32), (valid_hr & domain_hr)[None].astype(np.float32)
        ])
        return static_lr, static_hr, domain_lr, domain_hr

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = index // self.patches_per_day
        patch_index = index % self.patches_per_day
        year, day_of_year = (int(value) for value in self.time[sample])
        day = day_of_year - 1
        core_row, core_col = self._origin(patch_index)
        row, col = core_row - self.halo, core_col - self.halo
        size = self.context_size
        factor = self.scale_factor
        hr_size = size * factor

        lr_scaled_fields, lr_valid_fields = [], []
        hr_scaled_fields, hr_valid_fields = [], []
        for variable in self.variable_names:
            if variable in self.nearest_lr_indices:
                full_raw, full_valid = self._read_full(variable, year, day, self.lr_suffix)
                full_scaled = forward_numpy(
                    np.nan_to_num(full_raw, nan=0.0, posinf=0.0, neginf=0.0),
                    self.specs[variable],
                )
                full_filled = self._fill_invalid_full(full_scaled, full_valid, variable, fallback=0.0)
                lr_scaled_fields.append(_crop_with_reflection(full_filled, row, col, size, size))
                lr_valid_fields.append(_crop_with_reflection(full_valid, row, col, size, size) > 0.5)
            else:
                values, valid = self._read_patch(variable, year, day, self.lr_suffix, row, col, size, size)
                scaled = forward_numpy(
                    np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0),
                    self.specs[variable],
                )
                scaled[~valid] = 0.0
                lr_scaled_fields.append(scaled)
                lr_valid_fields.append(valid)

        for variable in self.target_variables:
            values, valid = self._read_patch(
                variable, year, day, self.hr_suffix,
                row * factor, col * factor, hr_size, hr_size,
            )
            scaled = forward_numpy(
                np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0),
                self.specs[variable],
            )
            scaled[~valid] = 0.0
            hr_scaled_fields.append(scaled)
            hr_valid_fields.append(valid)

        lr_scaled = np.stack(lr_scaled_fields).astype(np.float32, copy=False)
        hr_scaled = np.stack(hr_scaled_fields).astype(np.float32, copy=False)
        valid_lr_joint = np.logical_and.reduce(lr_valid_fields)
        valid_hr_joint = np.logical_and.reduce(hr_valid_fields)
        if self._extra_static_hr_masks:
            for extra_mask in self._extra_static_hr_masks:
                extra_crop = (
                    _crop_with_reflection(
                        extra_mask, row * factor, col * factor, hr_size, hr_size
                    )
                    > 0.5
                )
                valid_hr_joint = valid_hr_joint & extra_crop
        if not self.per_variable_masks:
            lr_scaled[:, ~valid_lr_joint] = 0.0
            hr_scaled[:, ~valid_hr_joint] = 0.0
        static_lr, static_hr, domain_lr, domain_hr = self._static_patch(
            row, col, valid_lr_joint, valid_hr_joint
        )

        margin = self.halo * factor
        core_hr = self.core_size * factor
        if self.per_variable_masks:
            core_box = np.zeros((1, hr_size, hr_size), dtype=np.float32)
            core_box[:, margin:margin + core_hr, margin:margin + core_hr] = 1.0
            loss_mask = core_box * np.stack(
                [(valid & domain_hr).astype(np.float32) for valid in hr_valid_fields], axis=0
            )
            lr_mask = np.stack(
                [(valid & domain_lr).astype(np.float32) for valid in lr_valid_fields], axis=0
            )
        else:
            loss_mask = np.zeros((1, hr_size, hr_size), dtype=np.float32)
            loss_mask[:, margin:margin + core_hr, margin:margin + core_hr] = 1.0
            loss_mask *= static_hr[-1:]
            lr_mask = None

        phase = 2.0 * math.pi * (day_of_year - 1.0) / 365.25
        result = {
            "lr": torch.from_numpy(lr_scaled.copy()),
            "target": torch.from_numpy(hr_scaled.copy()),
            "static_lr": torch.from_numpy(static_lr.copy()),
            "static_hr": torch.from_numpy(static_hr.copy()),
            "loss_mask": torch.from_numpy(loss_mask),
            "season": torch.tensor([math.sin(phase), math.cos(phase)], dtype=torch.float32),
        }
        if lr_mask is not None:
            result["lr_mask"] = torch.from_numpy(lr_mask)
        return result


class Stage2FullFieldDataset(_Stage2SourceMixin, Dataset):
    """Lazily read one complete LR/HR day for evaluation or Stage-1 export."""

    def __init__(
        self, data_dir: Path, split: str = "test", variable_names: Sequence[str] | None = None,
        use_stage1_predictions: bool = True,
    ) -> None:
        self._initialize_source(data_dir, split, variable_names, use_stage1_predictions)
        shared = self.data_dir / "shared"
        elevation_mean = float(self.manifest["static"]["elevation_mean"])
        elevation_std = float(self.manifest["static"]["elevation_std"])
        elevation_lr = np.load(shared / "elevation_lr.npy").astype(np.float32)
        elevation_hr = np.load(shared / "elevation_hr.npy").astype(np.float32)
        coordinates_lr = np.load(shared / "coordinates_lr.npy").astype(np.float32)
        coordinates_hr = np.load(shared / "coordinates_hr.npy").astype(np.float32)
        valid_lr = np.load(shared / "valid_lr.npy").astype(np.float32)
        valid_hr = np.load(shared / "valid_hr.npy").astype(np.float32)
        self.static_lr = np.concatenate([
            ((elevation_lr - elevation_mean) / elevation_std)[None], coordinates_lr, valid_lr[None]
        ]).astype(np.float32)
        self.static_hr = np.concatenate([
            ((elevation_hr - elevation_mean) / elevation_std)[None], coordinates_hr, valid_hr[None]
        ]).astype(np.float32)

    def __len__(self) -> int:
        return int(self.time.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        year, day_of_year = (int(value) for value in self.time[index])
        day = day_of_year - 1
        lr_scaled_fields, lr_raw_fields, lr_valid_fields = [], [], []
        hr_raw_fields, hr_valid_fields = [], []
        for variable in self.variable_names:
            raw_lr, valid_lr = self._read_full(variable, year, day, self.lr_suffix)
            scaled_lr = forward_numpy(
                np.nan_to_num(raw_lr, nan=0.0, posinf=0.0, neginf=0.0),
                self.specs[variable],
            )
            if variable in self.nearest_lr_indices:
                scaled_lr = self._fill_invalid_full(scaled_lr, valid_lr, variable, fallback=0.0)
                raw_lr_clean = self._fill_invalid_full(raw_lr, valid_lr, variable, fallback=0.0)
            else:
                scaled_lr[~valid_lr] = 0.0
                raw_lr_clean = np.nan_to_num(raw_lr, nan=0.0, posinf=0.0, neginf=0.0)
            lr_scaled_fields.append(scaled_lr)
            lr_raw_fields.append(raw_lr_clean)
            lr_valid_fields.append(valid_lr)

            raw_hr, valid_hr = self._read_full(variable, year, day, self.hr_suffix)
            hr_raw_fields.append(np.nan_to_num(raw_hr, nan=0.0, posinf=0.0, neginf=0.0))
            hr_valid_fields.append(valid_hr)

        lr_scaled = np.stack(lr_scaled_fields).astype(np.float32, copy=False)
        lr_raw = np.stack(lr_raw_fields).astype(np.float32, copy=False)
        target_raw = np.stack(hr_raw_fields).astype(np.float32, copy=False)
        valid_lr_joint = np.logical_and.reduce(lr_valid_fields)
        valid_hr_joint = np.logical_and.reduce(hr_valid_fields)
        if not self.per_variable_masks:
            lr_scaled[:, ~valid_lr_joint] = 0.0
        static_lr = self.static_lr.copy()
        static_hr = self.static_hr.copy()
        static_lr[-1] *= valid_lr_joint
        static_hr[-1] *= valid_hr_joint
        if self.per_variable_masks:
            domain_lr = self.static_lr[-1] > 0.5
            domain_hr = self.static_hr[-1] > 0.5
            valid_lr_out = np.stack(
                [(valid & domain_lr).astype(np.float32) for valid in lr_valid_fields], axis=0
            )
            valid_hr_out = np.stack(
                [(valid & domain_hr).astype(np.float32) for valid in hr_valid_fields], axis=0
            )
        else:
            valid_lr_out = valid_lr_joint[None].astype(np.float32)
            valid_hr_out = valid_hr_joint[None].astype(np.float32)
        phase = 2.0 * math.pi * (day_of_year - 1.0) / 365.25
        return {
            "lr": torch.from_numpy(lr_scaled.copy()),
            "lr_raw": torch.from_numpy(lr_raw.copy()),
            "target_raw": torch.from_numpy(target_raw.copy()),
            "static_lr": torch.from_numpy(static_lr),
            "static_hr": torch.from_numpy(static_hr),
            "valid_lr": torch.from_numpy(valid_lr_out),
            "valid_hr": torch.from_numpy(valid_hr_out),
            "season": torch.tensor([math.sin(phase), math.cos(phase)], dtype=torch.float32),
            "time": torch.tensor([year, day_of_year], dtype=torch.int16),
        }
