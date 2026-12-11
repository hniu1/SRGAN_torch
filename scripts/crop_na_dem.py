#!/usr/bin/env python3
"""Crop North America DEMs around TVA, retaining each source's native grid.

These are source crops, not the aligned 025deg/005deg/001deg training DEMs.
One source cell of padding is included for subsequent regridding.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sys

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine_downscaling.daymet_prepare import DEFAULT_TVA_ROOT, daymet_source_path, read_grid


SOURCES = {
    "1deg": "VICa_DEM_1deg_fill0.nc",
    "025deg": "VICa_DEM_0p25deg_fill0.nc",
    "1over24deg": "VICa_DEM_trim_fill0.nc",
}


def crop_sources(source_root: Path, data_root: Path, output_dir: Path, year: int) -> dict:
    template = daymet_source_path(data_root, "tmin", year, "001deg")
    with Dataset(template) as dataset:
        latitude, longitude = read_grid(dataset)
    dy, dx = float(np.median(np.diff(latitude))), float(np.median(np.diff(longitude)))
    south, north = float(latitude[0] - dy / 2), float(latitude[-1] + dy / 2)
    west, east = float(longitude[0] - dx / 2), float(longitude[-1] + dx / 2)
    outputs = {label: output_dir / f"TVA_DEM_source_{label}.nc" for label in SOURCES}
    record_path = output_dir / "crop_provenance.json"
    for path in (*outputs.values(), record_path):
        if path.exists():
            raise FileExistsError(path)
    for filename in SOURCES.values():
        if not (source_root / filename).is_file():
            raise FileNotFoundError(source_root / filename)

    output_dir.mkdir(parents=True, exist_ok=True)
    record = {"daymet_template": str(template.resolve()),
              "target_bounds": {"west": west, "east": east, "south": south, "north": north},
              "padding": "one native source cell", "aligned_training_grids": False, "files": {}}
    for label, filename in SOURCES.items():
        source = source_root / filename
        with Dataset(source) as dataset:
            lat, lon = read_grid(dataset)
            lon = (lon + 180) % 360 - 180
            spacing_lat = float(np.median(np.abs(np.diff(lat))))
            spacing_lon = float(np.median(np.abs(np.diff(lon))))
            rows = np.flatnonzero((lat >= south - spacing_lat) & (lat <= north + spacing_lat))
            cols = np.flatnonzero((lon >= west - spacing_lon) & (lon <= east + spacing_lon))
            rows = rows[np.argsort(lat[rows])]
            cols = cols[np.argsort(lon[cols])]
            if not rows.size or not cols.size:
                raise ValueError(f"Source does not cover TVA: {source}")
            crop_lat, crop_lon = lat[rows], lon[cols]
            if not (crop_lat[0] <= south and crop_lat[-1] >= north and crop_lon[0] <= west and crop_lon[-1] >= east):
                raise ValueError(f"Source does not surround TVA bounds: {source}")
            field = dataset.variables["DEM"]
            if getattr(field, "units", "") != "m":
                raise ValueError(f"Expected DEM units m: {source}")
            if field.dimensions == ("time", "lat", "lon") and field.shape[0] == 1:
                values = field[0, rows, cols]
            elif field.dimensions == ("lat", "lon"):
                values = field[rows, cols]
            else:
                raise ValueError(f"Unexpected DEM dimensions: {source}")
            values = np.asarray(np.ma.filled(values, np.nan), dtype=np.float32)
        output = outputs[label]
        with Dataset(output, "w") as dataset:
            dataset.createDimension("lat", len(crop_lat))
            dataset.createDimension("lon", len(crop_lon))
            for name, coordinates, units in (("lat", crop_lat, "degrees_north"), ("lon", crop_lon, "degrees_east")):
                coordinate = dataset.createVariable(name, "f8", (name,))
                coordinate.units = units
                coordinate[:] = coordinates
            elevation = dataset.createVariable("DEM", "f4", ("lat", "lon"), fill_value=np.nan,
                                               zlib=True, complevel=2)
            elevation.units, elevation.long_name = "m", "digital elevation"
            elevation[:] = values
            dataset.Conventions = "CF-1.6"
            dataset.source_file = str(source.resolve())
            dataset.native_spacing_degrees = spacing_lat
            dataset.grid_role = "Native-resolution TVA source crop; requires regridding before Genesis training"
            dataset.history = f"{dt.datetime.now(dt.timezone.utc).isoformat()}: cropped with one-cell padding; longitudes converted to -180..180; no interpolation"
        with Dataset(output) as dataset:
            np.testing.assert_array_equal(dataset.variables["lat"][:], crop_lat)
            np.testing.assert_array_equal(dataset.variables["lon"][:], crop_lon)
            np.testing.assert_allclose(np.ma.filled(dataset.variables["DEM"][:], np.nan), values,
                                       rtol=0, atol=0, equal_nan=True)
        record["files"][label] = {"source": str(source.resolve()), "output": str(output.resolve()),
                                  "native_spacing_degrees": spacing_lat, "shape": list(values.shape),
                                  "finite_fraction": float(np.isfinite(values).mean())}
        print(f"Cropped {filename}: {values.shape}, spacing {spacing_lat:.8f} degrees -> {output}")
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_TVA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("daymet/dem/na_crops"))
    parser.add_argument("--year", type=int, default=1982)
    args = parser.parse_args()
    crop_sources(args.source_root, args.data_root, args.output_dir, args.year)


if __name__ == "__main__":
    main()
