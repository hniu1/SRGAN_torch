#!/usr/bin/env python3
"""Compare annual extremes of area-average precipitation in four USGS subregions."""

import argparse
from datetime import date, timedelta
import gzip
import hashlib
import json
import os
from pathlib import Path

from netCDF4 import Dataset
import numpy as np

from scripts.compare_access_cm2_prcp import (
    REFERENCE, REFINE, ROOT, SOURCES, SRGAN_UNITS, YEARS, atomic_json, check_source, fingerprint,
)
from scripts.compare_access_cm2_seasonal_prcp import VARIABLES, csv_file, source_path

OUTPUT = REFINE / "paper_prcp_basin_extremes"
BOUNDARY = ROOT / "assets/boundaries/usgs_wbd_huc4_cases.geojson.gz"
WBD_SOURCE = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/2"
HUCS = ("1709", "1401", "0509", "0303")
METRICS = {"rx1day": "Rx1day", "rx5day": "Rx5day"}
STYLES = {
    "daymet": ("Daymet/ERA5", "#262626"),
    "srgan": ("SRGAN", "#b35b22"),
    "refine": ("REFINE", "#126b98"),
}
METHOD = {
    "basin_selection": (
        "Four USGS HUC4 subregions selected to contrast the Pacific Northwest, "
        "Rocky Mountain headwaters, Ohio Valley and Atlantic coastal plain"
    ),
    "years": [YEARS[0], YEARS[-1]],
    "grid": "Common 1/24 degree grid; daily precipitation averaged over common cell centers in each WBD polygon using cell area weights",
    "rx1day": "Maximum daily basin-mean precipitation amount within each calendar year, in mm",
    "rx5day": "Maximum rolling sum of five consecutive daily basin-mean amounts within each calendar year, in mm",
    "negative_precipitation": "Daymet values below zero are clamped to zero; model values are preserved",
    "distribution_distance": "Empirical Wasserstein-1 distance to Daymet/ERA5, computed as the mean absolute difference between equally ranked annual maxima in mm",
    "paired_interval": (
        "Percentile 95% interval for the mean of the paired annual REFINE minus SRGAN maxima, "
        "using 10000 circular moving-block resamples of five years with seed 24601"
    ),
    "srgan_provenance": SRGAN_UNITS,
}


def basins(lat, lon, common):
    from matplotlib.path import Path as PolygonPath

    features = json.loads(gzip.decompress(BOUNDARY.read_bytes()))["features"]
    polygons = {f["properties"]["huc4"]: f for f in features}
    if set(polygons) != set(HUCS) or len(features) != len(HUCS):
        raise ValueError("Unexpected USGS subregion inventory")
    result = {}
    dlat, dlon = np.median(np.diff(lat)), np.median(np.diff(lon))
    km2 = 6371.0088**2 * np.deg2rad(dlon) * (
        np.sin(np.deg2rad(lat + dlat / 2)) - np.sin(np.deg2rad(lat - dlat / 2))
    )
    for code in HUCS:
        f = polygons[code]
        geom = f["geometry"]
        rings_by_polygon = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        vertices = np.concatenate([np.asarray(rings[0]) for rings in rings_by_polygon])
        west, south = vertices.min(axis=0)
        east, north = vertices.max(axis=0)
        if west < lon[0] - dlon / 2 or east > lon[-1] + dlon / 2 or south < lat[0] - dlat / 2 or north > lat[-1] + dlat / 2:
            raise ValueError(f"WBD unit {code} extends beyond the model grid")
        x = slice(*np.searchsorted(lon, [west, east]))
        y = slice(*np.searchsorted(lat, [south, north]))
        gx, gy = np.meshgrid(lon[x], lat[y])
        centers = np.column_stack((gx.ravel(), gy.ravel()))
        mask = np.zeros(len(centers), dtype=bool)
        for exterior, *holes in rings_by_polygon:
            inside = PolygonPath(np.asarray(exterior)).contains_points(centers)
            for hole in holes:
                inside &= ~PolygonPath(np.asarray(hole)).contains_points(centers)
            mask |= inside
        raster = mask.reshape(gx.shape)
        valid = raster & common[y, x]
        cell_areas = np.broadcast_to(km2[y, None], valid.shape)
        area = cell_areas[valid].sum()
        metadata = {
            "name": f["properties"]["name"],
            "reported_area_km2": float(f["properties"]["areasqkm"]),
            "grid_area_km2": float(area),
            "polygon_grid_cells": int(raster.sum()),
            "common_grid_cells": int(valid.sum()),
            "common_fraction_of_raster_area": float(area / cell_areas[raster].sum()),
        }
        if metadata["common_fraction_of_raster_area"] < 0.99 or abs(area / metadata["reported_area_km2"] - 1) > 0.05:
            raise ValueError(f"Unexpected area coverage for WBD unit {code}: {metadata}")
        result[code] = (y, x, valid, cell_areas[valid] / area, metadata)
    return result


def annual_daily_means(source, year, lat, lon, units):
    path = source_path(source, year)
    before = fingerprint(path)
    with Dataset(path) as ds:
        field = check_source(ds, lat, lon, year, VARIABLES[source])
        if source == "refine" and ds.status != "complete":
            raise ValueError(f"Incomplete REFINE product {path}")
        result = {code: np.empty(len(field), dtype="f8") for code in units}
        for code, (y, x, mask, weights, _) in units.items():
            for start in range(0, len(field), 24):
                stop = min(start + 24, len(field))
                slab = np.ma.asarray(field[start:stop, y, x], dtype="f4").filled(np.nan)
                selected = slab[:, mask]
                if not np.isfinite(selected).all():
                    raise ValueError(f"Missing values in {source}, {year}, basin {code}")
                if source == "daymet":
                    np.maximum(selected, 0, out=selected)
                elif (selected < 0).any():
                    raise ValueError(f"Negative values in {source}, {year}, basin {code}")
                result[code][start:stop] = selected @ weights
    if before != fingerprint(path):
        raise ValueError(f"Source changed during {year}: {path}")
    return result, before


def max_windows(values, year):
    one = int(np.argmax(values))
    roll = np.lib.stride_tricks.sliding_window_view(values, 5).sum(axis=-1)
    five = int(np.argmax(roll))
    start = date(year, 1, 1)

    def timestamp(day):
        return (start + timedelta(days=day)).isoformat()

    return {
        "rx1day": {"mm": float(values[one]), "start": timestamp(one), "end": timestamp(one)},
        "rx5day": {"mm": float(roll[five]), "start": timestamp(five), "end": timestamp(five + 4)},
    }


def baseline():
    with Dataset(REFERENCE) as ds:
        lat, lon = (np.asarray(ds[axis][:]) for axis in ("lat", "lon"))
        common = np.asarray(ds["common_valid_mask"][:]) == 1
    return lat, lon, common


def save_mask():
    lat, lon, common = baseline()
    masks = basins(lat, lon - 360, common)
    record = {code: vals[-1] for code, vals in masks.items()}
    aux = {
        f"{code}_{key}": value
        for code, (y, x, mask, weights, _) in masks.items()
        for key, value in (
            ("bbox", np.array([y.start, y.stop, x.start, x.stop])), ("mask", mask), ("weights", weights),
        )
    }
    with (OUTPUT / "common_basin_masks.npz").open("wb") as stream:
        np.savez_compressed(stream, **aux, lat=lat, lon=lon, records=json.dumps(record))
    print("Prepared WBD masks", json.dumps(record), flush=True)


def read_mask():
    with np.load(OUTPUT / "common_basin_masks.npz") as ds:
        data = json.loads(ds["records"].item())
        units = {}
        for code in HUCS:
            y0, y1, x0, x1 = ds[f"{code}_bbox"]
            units[code] = (slice(y0, y1), slice(x0, x1), ds[f"{code}_mask"], ds[f"{code}_weights"], data[code])
        return ds["lat"], ds["lon"], units


def setup_key():
    return {
        "boundary": fingerprint(BOUNDARY),
        "mask": fingerprint(OUTPUT / "common_basin_masks.npz"),
        "common_grid": fingerprint(REFERENCE),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def compute():
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    ranks = int(os.environ.get("SLURM_NTASKS", "1"))
    lat, lon, units = read_mask()
    setup = setup_key()
    for year in YEARS[rank::ranks]:
        rows, sources = [], {}
        for source in SOURCES:
            means, sources[source] = annual_daily_means(source, year, lat, lon, units)
            for code, values in means.items():
                for metric, record in max_windows(values, year).items():
                    rows.append({"year": year, "source": source, "huc4": code, "metric": metric, **record})
        atomic_json(OUTPUT / "annual" / f"{year}.json", {"setup": setup, "inputs": sources, "rows": rows})
        print(year, "all basin maxima complete", flush=True)


def bootstrap_indices(size):
    rng = np.random.default_rng(24601)
    block_size = 5
    starts = rng.integers(0, size, size=(10000, (size + block_size - 1) // block_size, 1))
    return ((starts + np.arange(block_size)) % size).reshape(len(starts), -1)[:, :size]


def summarize(data):
    stats = {}
    indices = bootstrap_indices(len(YEARS))
    for code in HUCS:
        stats[code] = {}
        for metric in METRICS:
            values = {source: data[code, metric, source] for source in SOURCES}
            ref = values["daymet"]
            estimates = {}
            for source, vec in values.items():
                lower, median, upper = np.quantile(vec, [0.25, 0.50, 0.75])
                estimates[source] = {
                    "mean_mm": float(np.mean(vec)),
                    "median_mm": float(median),
                    "iqr_mm": [float(lower), float(upper)],
                    "distribution_distance_mm": float(np.mean(np.abs(np.sort(vec) - np.sort(ref)))),
                }
            differences = values["refine"] - values["srgan"]
            ci = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])
            stats[code][metric] = {
                "products": estimates,
                "paired_mean_refine_minus_srgan_mm": float(differences.mean()),
                "paired_mean_refine_minus_srgan_95pct_block_bootstrap_mm": ci.tolist(),
                "years_refine_higher": int((differences > 0).sum()),
            }
    return stats


def render(data, metadata, stats, lat, lon, masks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter
    from utility_plot_spatial_statistics import _add_boundaries, _image_extent

    def save(fig, stem):
        for extension in ("pdf", "png"):
            fig.savefig(OUTPUT / f"{stem}.{extension}", dpi=300, facecolor="white")
        plt.close(fig)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 4, figsize=(13.8, 6.4), layout="constrained")
        fig.suptitle("Annual extremes of basin-average precipitation, 1980–2019", fontsize=15, weight="semibold")
        probability = 100 * np.arange(1, len(YEARS) + 1) / (len(YEARS) + 1)
        for i, (metric, label) in enumerate(METRICS.items()):
            for j, code in enumerate(HUCS):
                ax = axes[i, j]
                for source, (name, color) in STYLES.items():
                    vals = data[code, metric, source]
                    ax.plot(probability, np.sort(vals)[::-1], color=color, lw=1.7, label=name)
                ax.set_title(f"({chr(97 + 4*i + j)})  {metadata[code]['name']}", loc="left", weight="semibold")
                ax.set_xlim(0, 100)
                ax.set_xticks([0, 25, 50, 75, 100])
                ax.tick_params(labelbottom=i == 1)
                ax.grid(alpha=0.22)
                if j == 0:
                    ax.set_ylabel(f"{label} (mm)")
                if i == 1:
                    ax.set_xlabel("Empirical exceedance probability (%)")
        fig.legend(handles=[Line2D([0], [0], lw=2, label=name, color=color) for name, color in STYLES.values()],
                   loc="outside lower center", ncol=3, frameon=False)
        save(fig, "prcp_basin_annual_extreme_distributions_1980_2019")

        fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.65), layout="constrained", sharey=True)
        fig.suptitle("Paired differences in annual precipitation maxima, REFINE − SRGAN", fontsize=14,
                     weight="semibold")
        names = [metadata[code]["name"] for code in HUCS]
        for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
            ax.axvline(0, lw=1, color="#535862", ls="--")
            for j, code in enumerate(HUCS):
                row = stats[code][metric]
                mid = row["paired_mean_refine_minus_srgan_mm"]
                low, high = row["paired_mean_refine_minus_srgan_95pct_block_bootstrap_mm"]
                ax.hlines(j, low, high, color="#126b98", lw=2)
                ax.plot(mid, j, "o", color="#126b98", markersize=6)
            ax.set_title(label, loc="left", weight="semibold")
            ax.set_xlabel("Mean paired difference (mm)")
            ax.set_yticks(range(len(names)), names)
            ax.set_ylim(len(names) - 0.5, -0.5)
            ax.grid(axis="x", alpha=0.2)
        save(fig, "prcp_basin_paired_extreme_differences_1980_2019")

        fig, ax = plt.subplots(figsize=(9.2, 5.1), layout="constrained")
        colors = ["#266f87", "#bc702e", "#736299", "#4e8760"]
        raster = np.full((len(lat), len(lon)), -1, dtype="i1")
        from matplotlib.colors import ListedColormap
        for i, (y, x, valid, _, _) in enumerate(masks.values()):
            raster[y, x][valid] = i
        extent = _image_extent(lon, lat)
        ax.imshow(np.ma.masked_less(raster, 0), origin="lower", extent=extent, interpolation="nearest",
                  aspect=1 / np.cos(np.deg2rad(39)), cmap=ListedColormap(colors), vmin=-0.5, vmax=3.5,
                  rasterized=True)
        ax.set_xlim(234, 294)
        ax.set_ylim(24, 51)
        ax.set_title("USGS hydrologic subregions used in the extreme-precipitation analysis", weight="semibold")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{360-v:.0f}°W"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}°N"))
        _add_boundaries(ax)
        ax.legend(handles=[Patch(facecolor=color, label=f"{name} ({code})")
                           for color, name, code in zip(colors, names, HUCS, strict=True)],
                  loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False)
        save(fig, "prcp_basin_extreme_study_areas")


def finish():
    lat, lon, units = read_mask()
    geometry = {code: data[-1] for code, data in units.items()}
    setup = setup_key()
    rows, sources = [], {}
    for year in YEARS:
        item = json.loads((OUTPUT / "annual" / f"{year}.json").read_text())
        if item["setup"] != setup or len(item["rows"]) != len(HUCS) * len(METRICS) * len(SOURCES):
            raise ValueError(f"Stale or incomplete maxima for {year}")
        for name, info in item["inputs"].items():
            if info != fingerprint(source_path(name, year)):
                raise ValueError(f"Daily input changed for {name}/{year}")
        sources[year] = item["inputs"]
        rows.extend(item["rows"])
    order = ("year", "source", "huc4", "metric", "mm", "start", "end")
    csv_file(OUTPUT / "basin_annual_maxima.csv", order, ([r[key] for key in order] for r in rows))
    lookup = {(r["huc4"], r["metric"], r["source"], r["year"]): r["mm"] for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate annual maxima")
    data = {(code, metric, source): np.array([lookup[code, metric, source, y] for y in YEARS])
            for code in HUCS for metric in METRICS for source in SOURCES}
    stats = summarize(data)
    for code in HUCS:
        for source in SOURCES:
            if np.any(data[code, "rx5day", source] < data[code, "rx1day", source]):
                raise ValueError(f"Rx5day below Rx1day for {source}/{code}")
    render(data, geometry, stats, lat, lon, units)
    atomic_json(OUTPUT / "basin_extremes_summary.json", {
        "methods": METHOD, "basins": geometry, "wbd_source": WBD_SOURCE,
        "inputs": sources, "grid_and_geometry": setup, "results": stats,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("mask", "compute", "plot"))
    args = parser.parse_args()
    (OUTPUT / "annual").mkdir(parents=True, exist_ok=True)
    {"mask": save_mask, "compute": compute, "plot": finish}[args.mode]()


if __name__ == "__main__":
    main()
