#!/usr/bin/env python3
"""Build mean and P95 climatology figures for the ACCESS-CM2 precipitation products."""

import argparse
import calendar
import hashlib
import json
import os
from pathlib import Path
import time

from netCDF4 import Dataset, num2date
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "artifacts/gcm/ACCESS-CM2/ssp585/r1i1p1f1"
REFINE = CAMPAIGN / "refine_40y_buffered"
SRGAN = Path("/lustre/orion/proj-shared/cli138/dr6/NA-Downscaling/biascorrection4km/pr/SRGAN")
PREVIOUS = ROOT / "analysis/refine_vs_srgan_1980_2019/logs/compare-180004.out"
REFERENCE = CAMPAIGN / "plots/1980_2019_vs_daymet/prcp_daymet_comparison_1980_2019.nc"
OUTPUT = REFINE / "paper_prcp_climatology"
CACHE = OUTPUT / "annual"
YEARS = tuple(range(1980, 2020))
STATS = ("mean", "p95")
SOURCES = ("daymet", "srgan", "refine")
METHOD = {
    "years": YEARS,
    "aggregation": "Equal-weight mean of annual statistics at each cell",
    "mean": "Arithmetic mean of all days within each year",
    "p95": "Linear 95th percentile of all daily values within each year, including dry days",
    "mask": "A cell must have complete daily coverage in all 40 years for all three products",
    "negative_precipitation": "Daymet reference uses the existing clamp to zero; prediction arrays are preserved",
    "error_change": "abs(REFINE - Daymet/ERA5) - abs(SRGAN - Daymet/ERA5)",
    "spatial_weighting": "Cosine of latitude on the regular geographic grid",
}
SRGAN_UNITS = (
    "The source variable has no units attribute. Used mm/day without conversion, "
    "consistent with the archived comparison of the same SRGAN collection. "
    "Original SRGAN run metadata for units, ensemble member and upstream bias correction remains unverified."
)


def paths(year):
    return {
        "srgan": SRGAN / f"pr_ACCESS-CM2_ssp585_0.0416deg_predict_daily_SRGAN_{year}.nc",
        "refine": REFINE / f"tmin_tmax_prcp_day_ACCESS-CM2_ssp585_r1i1p1f1_REFINE_40y_{year}.nc",
    }


def fingerprint(path):
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def atomic_json(path, value):
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def check_source(dataset, lat, lon, year, variable):
    for axis, expected in (("lat", lat), ("lon", lon)):
        np.testing.assert_array_equal(dataset[axis][:], expected)
    time_axis = dataset["time"]
    expected_dates = np.arange(
        np.datetime64(f"{year}-01-01"), np.datetime64(f"{year + 1}-01-01")
    ).astype(str)
    decoded = num2date(time_axis[:], time_axis.units, time_axis.calendar)
    np.testing.assert_array_equal([d.strftime("%Y-%m-%d") for d in decoded], expected_dates)
    field = dataset[variable]
    if field.dimensions != ("time", "lat", "lon") or field.shape != (len(expected_dates), len(lat), len(lon)):
        raise ValueError(f"Unexpected shape for {variable} in {dataset.filepath()}")
    units = getattr(field, "units", "")
    if units not in ("mm/day", "mm/dy", "mm d-1") and not (variable == "pr" and units == ""):
        raise ValueError(f"Unexpected units {units!r} in {dataset.filepath()}")
    return field


def linear_p95_in_place(values):
    rank = (values.shape[-1] - 1) * 0.95
    low, high = int(np.floor(rank)), int(np.ceil(rank))
    values.partition((low, high), axis=-1)
    return values[..., low].astype("f8") + (rank - low) * (
        values[..., high].astype("f8") - values[..., low]
    )


def annual(path, lat, lon, year, variable):
    with Dataset(path) as dataset:
        field = check_source(dataset, lat, lon, year, variable)
        if variable == "prcp" and getattr(dataset, "status", "") != "complete":
            raise ValueError(f"Incomplete REFINE output {path}")
        values = np.empty((len(lat), len(lon), field.shape[0]), dtype="f4")
        for first in range(0, field.shape[0], 12):
            end = min(first + 12, field.shape[0])
            slab = np.ma.asarray(field[first:end], dtype="f4").filled(np.nan)
            values[..., first:end] = slab.transpose(1, 2, 0)
        means = np.full(values.shape[:2], np.nan, dtype="f8")
        p95 = means.copy()
        negative = 0
        for first in range(0, len(lat), 48):
            tile = values[first:first + 48]
            valid = np.isfinite(tile).all(axis=-1)
            negative += int(np.count_nonzero(tile < 0))
            mean = tile.mean(axis=-1, dtype="f8")
            quantile = linear_p95_in_place(tile)
            means[first:first + 48] = np.where(valid, mean, np.nan)
            p95[first:first + 48] = np.where(valid, quantile, np.nan)
        return means, p95, negative


def cache_key(year):
    return {
        "year": year, "days": 365 + calendar.isleap(year),
        "daily_sources": {name: fingerprint(path) for name, path in paths(year).items()},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def compute_years(lat, lon):
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    workers = int(os.environ.get("SLURM_NTASKS", "1"))
    for year in YEARS[rank::workers]:
        dest = CACHE / f"annual_{year}.npz"
        key = cache_key(year)
        if dest.exists():
            with np.load(dest) as data:
                if json.loads(data["provenance"].item())["key"] == key:
                    print("Verified cache", year, flush=True)
                    continue
        start = time.monotonic()
        fields, negatives = {}, {}
        for name, variable in (("srgan", "pr"), ("refine", "prcp")):
            mean, p95, negatives[name] = annual(paths(year)[name], lat, lon, year, variable)
            fields[f"{name}_mean"], fields[f"{name}_p95"] = mean, p95
            print(year, name, f"{time.monotonic() - start:.0f}s", flush=True)
        if cache_key(year) != key:
            raise ValueError(f"Source files or script changed during {year}")
        with dest.with_suffix(".npz.partial").open("wb") as stream:
            np.savez(stream, **fields, provenance=json.dumps({"key": key, "negative_values": negatives}))
        dest.with_suffix(".npz.partial").replace(dest)


def read_aggregates(lat, lon):
    arrays = {stat: {} for stat in STATS}
    with Dataset(REFERENCE) as nc:
        for stat in STATS:
            arrays[stat]["daymet"] = np.ma.asarray(nc[f"pr_{stat}_daymet"][:], dtype="f8").filled(np.nan)
        reference_mask = (nc["daymet_valid_years"][:] == len(YEARS))
    common = np.asarray(reference_mask, dtype=bool)
    for stat in STATS:
        common &= np.isfinite(arrays[stat]["daymet"])
        for name in SOURCES[1:]:
            arrays[stat][name] = np.zeros((len(lat), len(lon)), dtype="f8")
    records = []
    for year in YEARS:
        with np.load(CACHE / f"annual_{year}.npz") as data:
            record = json.loads(data["provenance"].item())
            if record["key"] != cache_key(year):
                raise ValueError(f"Stale annual cache for {year}")
            records.append(record)
            for stat in STATS:
                for name in SOURCES[1:]:
                    field = data[f"{name}_{stat}"]
                    arrays[stat][name] += field
                    common &= np.isfinite(field)
    if not common.any():
        raise ValueError("No common complete cells")
    for stat in STATS:
        for name in SOURCES:
            if name != "daymet":
                arrays[stat][name] /= len(YEARS)
            arrays[stat][name][~common] = np.nan
        obs, srgan, refine = (arrays[stat][name] for name in SOURCES)
        arrays[stat]["change_absolute_error"] = np.abs(refine - obs) - np.abs(srgan - obs)
    return arrays, common, records


def summarize(fields, mask, lat):
    weight = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], mask.shape)[mask]
    obs = fields["daymet"][mask]
    mae = {name: float(np.average(np.abs(fields[name][mask] - obs), weights=weight)) for name in SOURCES[1:]}
    delta = fields["change_absolute_error"][mask]
    return {
        "cells": int(mask.sum()),
        "spatial_mae_mm_per_day": mae,
        "refine_minus_srgan_mae_mm_per_day": mae["refine"] - mae["srgan"],
        "area_fraction_refine_lower_error": float(weight[delta < 0].sum() / weight.sum()),
        "area_fraction_refine_higher_error": float(weight[delta > 0].sum() / weight.sum()),
        "area_fraction_equal_error": float(weight[delta == 0].sum() / weight.sum()),
    }


def write_data(lat, lon, arrays, common, metadata):
    path = OUTPUT / "prcp_climatology_1980_2019.nc"
    temporary = path.with_suffix(".nc.partial")
    with Dataset(temporary, "w") as out:
        out.title = "ACCESS-CM2 SSP5-8.5 precipitation climatology against Daymet/ERA5"
        out.provenance = json.dumps(metadata)
        for name, axis, units in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            out.createDimension(name, len(axis))
            coordinate = out.createVariable(name, "f8", (name,))
            coordinate.units = units
            coordinate[:] = axis
        out.createVariable("common_valid_mask", "i1", ("lat", "lon"), zlib=True)[:] = common
        for stat, measures in arrays.items():
            for name, values in measures.items():
                field = out.createVariable(f"pr_{stat}_{name}", "f4", ("lat", "lon"), zlib=True, fill_value=np.float32(np.nan))
                field.units = "mm/day"
                field[:] = values
        out.status = "complete"
    temporary.replace(path)


def colorbar_extend(arrays, low, high):
    below = any(np.nanmin(a) < low for a in arrays)
    above = any(np.nanmax(a) > high for a in arrays)
    return { (False, False): "neither", (False, True): "max", (True, False): "min", (True, True): "both" }[below, above]


def render(lat, lon, arrays, rows, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from utility_plot_spatial_statistics import _add_boundaries, _image_extent

    def lon_label(value, _):
        return f"{360 - value:.0f}°W" if value > 180 else f"{value:.0f}°E"

    levels = {"mean": (5, 0.2), "p95": (25, 1)}
    captions = {"mean": "Mean daily precipitation", "p95": "Mean annual daily P95"}
    fields = (*SOURCES, "change_absolute_error")
    labels = ("Daymet/ERA5", "SRGAN", "REFINE", "Change in absolute error")
    nrows = len(rows)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(15.2, 1.05 + 3.45 * nrows), layout="constrained")
        groups = fig.subfigures(nrows, 1, squeeze=False, hspace=0.03).ravel()
        fig.suptitle("ACCESS-CM2 precipitation climatology, 1980–2019", fontsize=16, weight="semibold")
        extent = _image_extent(lon, lat)
        aspect = 1 / np.cos(np.deg2rad(lat.mean()))
        for i, (group, stat) in enumerate(zip(groups, rows, strict=True)):
            group.suptitle(captions[stat], x=0.024, ha="left", fontsize=12, weight="semibold")
            axes = group.subplots(1, 4, squeeze=False).ravel()
            values = arrays[stat]
            physical_max, step = levels[stat]
            delta = values["change_absolute_error"]
            error_max = max(step, np.ceil(np.nanpercentile(np.abs(delta), 98) / step) * step)
            for j, (axis, name, label) in enumerate(zip(axes, fields, labels, strict=True)):
                difference = j == 3
                panel = chr(ord("a") + 4 * i + j)
                axis.set_title(f"({panel})  {label}", loc="left", fontsize=9.5, pad=5)
                image = axis.imshow(values[name], origin="lower", extent=extent, interpolation="nearest",
                                    aspect=aspect, cmap="RdBu_r" if difference else "YlGnBu",
                                    vmin=-error_max if difference else 0,
                                    vmax=error_max if difference else physical_max, rasterized=True)
                axis.set_xlim(extent[:2])
                axis.set_ylim(extent[2:])
                axis.set_xticks([180, 210, 240, 270, 300])
                axis.set_yticks([20, 40, 60], labels=["20°N", "40°N", "60°N"])
                axis.xaxis.set_major_formatter(FuncFormatter(lon_label))
                axis.tick_params(labelsize=7, length=2, labelleft=j == 0, left=j == 0)
                _add_boundaries(axis)
                if difference:
                    change = image
                else:
                    climate = image
            physical = group.colorbar(climate, ax=axes[:3], orientation="horizontal", fraction=0.068,
                                      pad=0.07, aspect=44, shrink=0.68,
                                      extend=colorbar_extend([values[name] for name in SOURCES], 0, physical_max))
            physical.set_label("Precipitation (mm/day)")
            changebar = group.colorbar(change, ax=axes[3], orientation="horizontal", fraction=0.068,
                                        pad=0.07, aspect=21,
                                        extend=colorbar_extend([delta], -error_max, error_max))
            changebar.set_label("REFINE − SRGAN error (mm/day)\nBlue indicates lower REFINE error", fontsize=8)
        for ext in ("pdf", "png"):
            fig.savefig(OUTPUT / f"{base}.{ext}", dpi=300, facecolor="white")
        plt.close(fig)


def finish(lat, lon):
    arrays, common, records = read_aggregates(lat, lon)
    interior = common.copy()
    interior[:12] = interior[-12:] = False
    interior[:, :12] = interior[:, -12:] = False
    metadata = {
        "method": METHOD, "reference": fingerprint(REFERENCE),
        "srgan_units_and_provenance": SRGAN_UNITS, "previous_srgan_comparison": str(PREVIOUS),
        "annual_sources": records,
        "metrics": {stat: {
            "full_common_grid": summarize(arrays[stat], common, lat),
            "excluding_outer_12_cells": summarize(arrays[stat], interior, lat),
        } for stat in STATS},
    }
    write_data(lat, lon, arrays, common, metadata)
    render(lat, lon, arrays, STATS, "prcp_mean_p95_comparison_1980_2019")
    for stat in STATS:
        render(lat, lon, arrays, (stat,), f"prcp_{stat}_comparison_1980_2019")
    atomic_json(OUTPUT / "figure_summary.json", metadata)
    print(json.dumps(metadata["metrics"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compute", "plot"))
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with Dataset(REFERENCE) as nc:
        provenance = json.loads(nc.provenance)
        if (nc.status != "complete" or provenance["aggregation"] != "Equal-weight mean of annual statistics, 1980–2019"
                or provenance["method"]["quantile_method"] != "linear"):
            raise ValueError(f"Unexpected Daymet reference statistics in {REFERENCE}")
        lat, lon = nc["lat"][:], nc["lon"][:]
    if args.mode == "compute":
        compute_years(lat, lon)
    else:
        finish(lat, lon)


if __name__ == "__main__":
    main()
