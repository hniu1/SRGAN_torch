#!/usr/bin/env python3
"""Compute regional and seasonal precipitation comparisons for the REFINE paper."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from scripts.compare_access_cm2_prcp import (
    REFERENCE, REFINE, ROOT, SOURCES, SRGAN_UNITS, YEARS, atomic_json,
    check_source, fingerprint, linear_p95_in_place, paths,
)

OUTPUT = REFINE / "paper_prcp_seasonal_ncei"
PARTS = OUTPUT / "worker_statistics"
DAYMET = Path("/lustre/orion/cli138/proj-shared/dr6/NA-Downscaling/data")
LAND = ROOT / "assets/boundaries/ne_50m_admin_0_countries.geojson"
STATES = ROOT / "assets/boundaries/ne_50m_admin_1_states_provinces.geojson"
LAKES = ROOT / "assets/boundaries/ne_50m_lakes_conus.geojson"
REGION_SOURCE = "https://psl.noaa.gov/data/usclimdivs/data/"
REGIONS = {
    "NW": ("Northwest", "WA OR ID".split()),
    "W": ("West", "CA NV".split()),
    "SW": ("Southwest", "AZ CO NM UT".split()),
    "WNC": ("Northern Rockies and Plains", "MT NE ND SD WY".split()),
    "ENC": ("Upper Midwest", "IA MI MN WI".split()),
    "S": ("South", "AR KS LA MS OK TX".split()),
    "C": ("Ohio Valley", "IL IN KY MO OH TN WV".split()),
    "SE": ("Southeast", "AL FL GA NC SC VA".split()),
    "NE": ("Northeast", "CT DE ME MD MA NH NJ NY PA RI VT".split()),
}
PERIODS = ("DJF", "MAM", "JJA", "SON", "Annual")
METRICS = {
    "total": ("Precipitation total", "mm"),
    "p95": ("Daily precipitation P95", "mm/day"),
    "wet_frequency": ("Wet-day frequency", "percentage points"),
    "cdd": ("Longest dry spell", "days"),
}
VARIABLES = {"daymet": "prcp_dy", "srgan": "pr", "refine": "prcp"}
METHOD = {
    "years": [1980, 2019],
    "winter_years": [1981, 2019],
    "winter": "December of the previous year plus January and February of the named year",
    "total": "Sum of daily precipitation within each period in mm",
    "p95": "Linear daily 95th percentile within each period, including dry days",
    "wet_frequency": "Percentage of days with precipitation >= 1 mm/day",
    "cdd": "Longest consecutive run of days below 1 mm/day within the period",
    "climatology": "Equal-weight mean across years of each grid-cell statistic and period",
    "regional_spatial_mae": "Mean absolute grid-cell climatology error from Daymet/ERA5 within each region, weighted by cosine of latitude",
    "heatmap": "100 × (SRGAN spatial MAE − REFINE spatial MAE) / SRGAN spatial MAE",
    "yearly_heatmap": "REFINE minus SRGAN area-weighted regional mean of each annual grid-cell statistic",
    "mask": "Grid-cell centers in the 48 contiguous states, grouped using NOAA NCEI region membership, intersected with the first figure's complete common grid and Natural Earth land polygons with mapped lakes removed",
    "region_source": REGION_SOURCE,
    "region_scope": "Nine NOAA NCEI climate regions of the contiguous United States",
    "srgan_provenance": SRGAN_UNITS,
}


def region_mask(lat, lon, common):
    from matplotlib.path import Path as PolygonPath

    def contains(vertices):
        xy = np.asarray(vertices)[:, :2]
        x, y = xy.T
        rows = slice(*np.searchsorted(lat, [y.min(), y.max()]))
        cols = slice(*np.searchsorted(lon, [x.min(), x.max()]))
        gx, gy = np.meshgrid(lon[cols], lat[rows])
        ring = np.vstack([xy, xy[0]])
        inside = PolygonPath(ring).contains_points(np.column_stack([gx.ravel(), gy.ravel()]))
        return (rows, cols), inside.reshape(gx.shape)

    def polygon_cells(geom):
        polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for exterior, *holes in polygons:
            area, inside = contains(exterior)
            if not inside.any():
                continue
            for hole in holes:
                cut, skip = contains(hole)
                sub = tuple(slice(s.start - a.start, s.stop - a.start) for s, a in zip(cut, area, strict=True))
                inside[sub] &= ~skip
            yield area, inside

    land = np.zeros(common.shape, dtype=bool)
    for feature in json.loads(LAND.read_text())["features"]:
        if feature["properties"].get("ADM0_A3") == "USA":
            for area, inside in polygon_cells(feature["geometry"]):
                land[area] |= inside
    for feature in json.loads(LAKES.read_text())["features"]:
        for area, inside in polygon_cells(feature["geometry"]):
            land[area] &= ~inside

    state_region = {
        state: i for i, (_, states) in enumerate(REGIONS.values()) for state in states
    }
    if len(state_region) != 48 or sum(len(states) for _, states in REGIONS.values()) != 48:
        raise ValueError("Expected each of the 48 contiguous states in exactly one region")
    represented = set()
    assigned = np.full(common.shape, -1, dtype="i1")
    for feature in json.loads(STATES.read_text())["features"]:
        props = feature["properties"]
        state = props.get("postal")
        if props.get("adm0_a3") != "USA" or state not in state_region:
            continue
        for area, inside in polygon_cells(feature["geometry"]):
            local = assigned[area]
            selected = inside & land[area] & common[area] & (local == -1)
            local[selected] = state_region[state]
            if selected.any():
                represented.add(state)
    if represented != set(state_region) or set(np.unique(assigned)) != {-1, *range(len(REGIONS))}:
        raise ValueError(f"Missing states from the mask: {sorted(set(state_region) - represented)}")
    return assigned


def source_path(source, year):
    if source == "daymet":
        return DAYMET / f"Daymet_ERA5_prcp_dy_{year}_trim.nc"
    return paths(year)[source]


def as_land_series(source, year, lat, lon, mask, december=False):
    path = source_path(source, year)
    with Dataset(path) as nc:
        field = check_source(nc, lat, lon, year, VARIABLES[source])
        if source == "refine" and nc.status != "complete":
            raise ValueError(f"Incomplete REFINE output: {path}")
        start = len(field) - 31 if december else 0
        series = np.empty((mask.sum(), len(field) - start), dtype="f4")
        rows, cols = mask.nonzero()
        row = slice(rows.min(), rows.max() + 1)
        col = slice(cols.min(), cols.max() + 1)
        region = mask[row, col]
        for first in range(start, len(field), 12):
            last = min(first + 12, len(field))
            days = np.ma.asarray(field[first:last, row, col], dtype="f4").filled(np.nan)
            series[:, first - start:last - start] = days[:, region].T
    if not np.isfinite(series).all():
        raise ValueError(f"Missing values in the common land mask: {path}")
    if source == "daymet":
        np.maximum(series, 0, out=series)
    elif np.any(series < 0):
        raise ValueError(f"Negative model precipitation in {path}")
    return series


def indices(values):
    days = np.arange(values.shape[-1], dtype="i2")
    wet = values >= 1
    last_wet = np.where(wet, days, -1)
    np.maximum.accumulate(last_wet, axis=-1, out=last_wet)
    cdd = (days - last_wet).max(axis=-1)
    return np.stack((
        values.sum(axis=-1, dtype="f8"),
        linear_p95_in_place(np.ascontiguousarray(values).copy()),
        wet.mean(axis=-1) * 100,
        cdd,
    ))


def period_indices(series, previous_december, year, sums):
    months = ((3, 6), (6, 9), (9, 12))
    start_year = np.datetime64(f"{year}-01-01")

    def offset(month):
        return (np.datetime64(f"{year}-{month:02d}-01") - start_year).astype(int)

    for start in range(0, len(series), 32768):
        tile = slice(start, start + 32768)
        annual = series[tile]
        if previous_december is not None:
            winter = np.concatenate((previous_december[tile], annual[:, :offset(3)]), axis=1)
            sums[0, :, tile] += indices(winter)
        for period, (left, right) in enumerate(months, start=1):
            sums[period, :, tile] += indices(annual[:, offset(left):offset(right)])
        sums[-1, :, tile] += indices(annual)


def mask_record(lat, lon, assigned):
    return {
        "dimensions": [len(lat), len(lon)],
        "region_mask_sha256": hashlib.sha256(assigned.tobytes()).hexdigest(),
        "land_boundaries": fingerprint(LAND),
        "state_boundaries": fingerprint(STATES),
        "lake_boundaries": fingerprint(LAKES),
        "common_mask_source": fingerprint(REFERENCE),
    }


def worker(lat, lon, assigned):
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    ranks = int(os.environ.get("SLURM_NTASKS", "1"))
    selected = YEARS[rank::ranks]
    mask = assigned >= 0
    zones = assigned[mask]
    weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], mask.shape)[mask]
    denominator = np.bincount(zones, weights=weights)
    sums = np.zeros((len(SOURCES), len(PERIODS), len(METRICS), len(zones)), dtype="f8")
    rows, files = [], {}
    for year in selected:
        for i, source in enumerate(SOURCES):
            input_years = (year,) if year == YEARS[0] else (year - 1, year)
            for y in input_years:
                path = source_path(source, y)
                files[str(path)] = fingerprint(path)
            series = as_land_series(source, year, lat, lon, mask)
            previous = as_land_series(source, year - 1, lat, lon, mask, True) if year != YEARS[0] else None
            output = np.zeros(sums[i].shape, dtype="f8")
            period_indices(series, previous, year, output)
            sums[i] += output
            for p, period in enumerate(PERIODS):
                if period == "DJF" and previous is None:
                    continue
                for m, metric in enumerate(METRICS):
                    means = np.bincount(zones, weights=weights * output[p, m]) / denominator
                    for region, value in zip(REGIONS, means, strict=True):
                        rows.append((year, source, region, period, metric, float(value)))
            del series, previous, output
            print(year, source, "complete", flush=True)
    out = PARTS / f"worker_{ranks:03d}_{rank:03d}.npz"
    record = {"years": selected, "inputs": files, "mask": mask_record(lat, lon, assigned)}
    temporary = out.with_suffix(".npz.partial")
    with temporary.open("wb") as stream:
        np.savez(stream, sums=sums.astype("f4"), rows=json.dumps(rows), record=json.dumps(record))
    temporary.replace(out)


def csv_file(path, header, rows):
    with path.open("w", newline="") as stream:
        f = csv.writer(stream)
        f.writerow(header)
        f.writerows(rows)


def assemble(lat, lon, assigned, ranks):
    mask = assigned >= 0
    zones = assigned[mask]
    weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], mask.shape)[mask]
    region_weights = np.bincount(zones, weights=weights)
    sums = np.zeros((len(SOURCES), len(PERIODS), len(METRICS), len(zones)), dtype="f8")
    years, rows, files = [], [], {}
    current_mask = mask_record(lat, lon, assigned)
    for rank in range(ranks):
        with np.load(PARTS / f"worker_{ranks:03d}_{rank:03d}.npz") as nc:
            record = json.loads(nc["record"].item())
            if record["mask"] != current_mask:
                raise ValueError(f"Worker {rank} used a different land mask")
            years.extend(record["years"])
            for name, entry in record["inputs"].items():
                if name not in files and fingerprint(Path(name)) != entry or name in files and files[name] != entry:
                    raise ValueError(f"Input changed during evaluation: {name}")
                files[name] = entry
            sums += nc["sums"]
            rows.extend(json.loads(nc["rows"].item()))
    if sorted(years) != list(YEARS):
        raise ValueError(f"Unexpected worker years: {years}")
    counts = np.array([len(YEARS) - 1, *([len(YEARS)] * 4)])
    sums /= counts[None, :, None, None]

    summary, results = [], {}
    improvement = np.zeros((len(METRICS), len(REGIONS), len(PERIODS)))
    for m, (metric, (label, units)) in enumerate(METRICS.items()):
        results[metric] = {}
        for p, period in enumerate(PERIODS):
            daymet, srgan, refine = sums[:, p, m]
            e_srgan = np.bincount(zones, weights=weights * np.abs(srgan - daymet)) / region_weights
            e_refine = np.bincount(zones, weights=weights * np.abs(refine - daymet)) / region_weights
            if np.any(e_srgan <= 0):
                raise ValueError(f"Zero SRGAN MAE for {metric}/{period}")
            reduction = 100 * (e_srgan - e_refine) / e_srgan
            improvement[m, :, p] = reduction
            results[metric][period] = {}
            for i, region in enumerate(REGIONS):
                results[metric][period][region] = {
                    "srgan_mae": float(e_srgan[i]), "refine_mae": float(e_refine[i]),
                    "relative_mae_reduction_pct": float(reduction[i]),
                }
                summary.append((region, period, metric, units, counts[p], e_srgan[i], e_refine[i], reduction[i]))
    csv_file(OUTPUT / "regional_climatology_errors.csv",
             ("region", "period", "metric", "units", "periods", "srgan_mae", "refine_mae", "refine_mae_reduction_pct"), summary)
    csv_file(OUTPUT / "regional_yearly_and_seasonal_indices.csv",
             ("year", "source", "region", "period", "metric", "regional_mean"),
             sorted(rows))
    metadata = {
        "methods": METHOD,
        "regions": {region: {"name": name, "states": states, "cells": int(np.count_nonzero(zones == i))}
                    for i, (region, (name, states)) in enumerate(REGIONS.items())},
        "common_land_cells": len(zones), "mask": current_mask,
        "source_files": files, "results": results,
    }
    render(improvement, rows, lat, lon, assigned)
    atomic_json(OUTPUT / "seasonal_comparison_summary.json", metadata)
    return metadata


def render(improvement, data, lat, lon, assigned):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.ticker import FuncFormatter
    from utility_plot_spatial_statistics import _add_boundaries, _image_extent

    names = [f"{code}  {name}" for code, (name, _) in REGIONS.items()]

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(OUTPUT / f"{name}.{ext}", dpi=300, facecolor="white")
        plt.close(fig)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}):
        fig, panels = plt.subplots(2, 2, figsize=(12.4, 8.8), layout="constrained")
        fig.suptitle("Seasonal and annual precipitation across NOAA NCEI climate regions, 1980–2019",
                     fontsize=15, weight="semibold")
        limit = max(10, np.ceil(np.abs(improvement).max() / 10) * 10)
        for j, (ax, (label, _)) in enumerate(zip(panels.flat, METRICS.values(), strict=True)):
            image = ax.imshow(improvement[j], cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
            ax.set_title(f"({chr(97+j)})  {label}", loc="left", weight="semibold")
            ax.set_xticks(range(5), PERIODS)
            ax.set_yticks(range(len(REGIONS)), names if j % 2 == 0 else list(REGIONS))
            ax.tick_params(length=0)
            for row, column in np.ndindex(improvement[j].shape):
                value = improvement[j, row, column]
                label = f"{value:+.0f}"
                if abs(value) < 1:
                    label = f"{value:+.1f}" if abs(value) >= 0.05 else "0"
                ax.text(column, row, label, ha="center", va="center",
                        color="white" if abs(value) >= 0.63 * limit else "#172338", fontsize=8.5)
        bar = fig.colorbar(image, ax=panels, orientation="horizontal", shrink=0.62, pad=0.05,
                          fraction=0.045, aspect=40)
        bar.set_label("REFINE reduction in absolute error relative to SRGAN (%)   ·   Blue indicates lower REFINE error")
        save(fig, "prcp_seasonal_annual_error_heatmap_1980_2019")

        lookup = {(y, source, reg, metric): val for y, source, reg, period, metric, val in data if period == "Annual"}
        fig, panels = plt.subplots(2, 1, figsize=(12.2, 7.1), layout="constrained")
        fig.suptitle("Year-to-year precipitation differences, REFINE − SRGAN", fontsize=15, weight="semibold")
        for i, (metric, step) in enumerate((("total", 20), ("p95", 0.2))):
            ax = panels[i]
            arr = np.array([[lookup[year, "refine", region, metric] - lookup[year, "srgan", region, metric]
                             for year in YEARS] for region in REGIONS])
            lim = max(step, np.ceil(np.abs(arr).max() / step) * step)
            bar_field = ax.imshow(arr, vmin=-lim, vmax=lim, cmap="BrBG", aspect="auto", interpolation="nearest")
            label, units = METRICS[metric]
            ax.set_title(f"({chr(97+i)})  {label}", loc="left", weight="semibold")
            ticks = [*range(0, len(YEARS), 5), len(YEARS)-1]
            ax.set_xticks(ticks, [YEARS[j] for j in ticks])
            ax.set_yticks(range(len(REGIONS)), names)
            ax.tick_params(length=0)
            bar = fig.colorbar(bar_field, ax=ax, shrink=0.92, pad=0.02, aspect=12)
            bar.set_label(f"REFINE − SRGAN ({units})")
        save(fig, "prcp_yearly_product_difference_1980_2019")

        from matplotlib.patches import Patch
        fig, ax = plt.subplots(figsize=(9.7, 5.5), layout="constrained")
        palette = ("#699ec0", "#e99a7c", "#daaf6c", "#b4a5d7", "#a9be77",
                   "#79b6a0", "#dbc56e", "#cc9fbb", "#9bb3d7")
        extent = _image_extent(lon, lat)
        ax.imshow(np.ma.masked_less(assigned, 0), origin="lower", extent=extent, interpolation="nearest",
                  cmap=ListedColormap(palette), vmin=-0.5, vmax=len(REGIONS)-0.5,
                  aspect=1 / np.cos(np.deg2rad(lat.mean())), rasterized=True)
        ax.set_xlim(234, 294)
        ax.set_ylim(24, 51)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{360-value:.0f}°W"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}°N"))
        ax.set_title("NOAA NCEI climate regions on the common land grid", weight="semibold")
        _add_boundaries(ax)
        ax.legend(handles=[Patch(color=color, label=label) for color, label in zip(palette, names, strict=True)],
                  loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False)
        save(fig, "prcp_comparison_regions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compute", "plot", "check-mask"))
    parser.add_argument("--ranks", type=int, default=20)
    args = parser.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    with Dataset(REFERENCE) as nc:
        lat, lon = (np.asarray(nc[a][:]) for a in ("lat", "lon"))
        common = np.asarray(nc["common_valid_mask"][:]) == 1
    assigned = region_mask(lat, lon - 360, common)
    if args.mode == "compute":
        worker(lat, lon, assigned)
    elif args.mode == "plot":
        assemble(lat, lon, assigned, args.ranks)
    else:
        print({region: int(np.count_nonzero(assigned == i)) for i, region in enumerate(REGIONS)})


if __name__ == "__main__":
    main()
