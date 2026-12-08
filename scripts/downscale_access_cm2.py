#!/usr/bin/env python3
"""Validate buffered REFINE inference and downscale the ACCESS-CM2 campaign."""

import argparse
import calendar
from contextlib import ExitStack
from datetime import date, timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from netCDF4 import Dataset, num2date
import torch

from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.transforms import (
    inverse_channels_numpy,
    specs_from_manifest,
    transform_channels_numpy,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/lustre/orion/cli138/proj-shared/dr6/NA-Downscaling")
CAMPAIGN = "ACCESS-CM2_ssp585_r1i1p1f1"
OLD = ROOT / "artifacts/gcm/ACCESS-CM2/ssp585/r1i1p1f1"
OUTPUT = OLD / "refine_40y_buffered"
TRAINING = ROOT / "artifacts/long_record_40y_v1"
NAMES = ("tmin", "tmax", "prcp")
UNITS = ("degC", "degC", "mm/day")
CALENDAR = "proleptic_gregorian"
STAMP = f"{CAMPAIGN}_gn_198001-201912_1deg_NA"
INPUTS = tuple(SOURCE / "gcm" / name for name in (
    f"tmin_day_{STAMP}_BC_dims.nc",
    f"tmax_day_{STAMP}_BC.nc",
    f"pr_day_{STAMP}_BC_dims.nc",
    f"tasmax_day_{STAMP}.nc",
))
GRID = OLD / "legacy_8y" / f"pr_day_{CAMPAIGN}_REFINE_1980.nc"

# Each positive halo is measured on that stage's input grid. A multiple of
# eight preserves the attention-window origin on the retained grid.
STRATEGIES = {
    "unbuffered": (0, 0),
    "stage2_mirror": (0, 8),
    "cascade_mirror": (8, 32),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_report(path, report):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def dates(dataset):
    time = dataset["time"]
    return np.array([day.strftime("%Y-%m-%d") for day in num2date(
        time[:], time.units, getattr(time, "calendar", "standard")
    )])


def check_grid(dataset, expected):
    for key, axis in zip(("lat", "lon"), expected, strict=True):
        np.testing.assert_allclose(dataset[key][:], axis, rtol=0, atol=1e-6)


def nested_axis(axis, scale):
    return axis.reshape(-1, scale).mean(axis=1)


def read_fields(fields, index):
    array = np.stack([np.ma.asarray(field[index], dtype="f4").filled(np.nan) for field in fields])
    if not np.isfinite(array).all():
        raise ValueError(f"Missing/nonfinite field at index {index}")
    return array


def open_gcm(stack, grid):
    sources = [stack.enter_context(Dataset(path)) for path in INPUTS]
    axes = [nested_axis(grid[key][:], 24) for key in ("lat", "lon")]
    for source in (sources[0], sources[2]):
        check_grid(source, axes)

    # The existing bias correction indexes Tmax onto the Daymet grid. The
    # corrected file omits coordinates and time, so use the original run's
    # convention and verify time against its raw Tmax source and both peers.
    expected = np.arange(np.datetime64("1980-01-01"), np.datetime64("2020-01-01")).astype(str)
    for source in (sources[0], sources[2], sources[3]):
        np.testing.assert_array_equal(dates(source), expected)
        np.testing.assert_array_equal(source["time"][:], sources[0]["time"][:])
        if source["time"].units != sources[0]["time"].units:
            raise ValueError("Time units differ across the GCM inputs")
    fields = [source[key] for source, key in zip(sources[:3], ("tmin", "tmax", "pr"), strict=True)]
    expected_shape = (len(expected), *(len(axis) for axis in axes))
    if any(field.shape != expected_shape for field in fields):
        raise ValueError(f"Expected GCM field shape {expected_shape}")
    return fields, sources[0]["time"]


def mirror(array, halo):
    # Reflect cell averages about a common cell edge so the coarse and fine
    # halos represent the same area when centered on different grids.
    return np.pad(array, ((0, 0), (halo, halo), (halo, halo)), mode="symmetric") if halo else array


class Cascade:
    def __init__(self, strategy_names):
        self.device = torch.device("cuda")
        self.stages = []
        self.checkpoints = {}
        self.manifests = {}
        halos = zip(*(STRATEGIES[name] for name in strategy_names), strict=True)
        for (stage, scale), stage_halos in zip((("stage1", 4), ("stage2", 6)), halos, strict=True):
            base = TRAINING / stage
            checkpoint_path = base / "run/best.pt"
            manifest_path = base / "data/manifest.json"
            manifest = json.loads(manifest_path.read_text())
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            config = REFINEConfig.from_dict(checkpoint["model_config"])
            if config.scale_factor != scale or tuple(config.variable_names) != NAMES or tuple(config.outputs) != NAMES:
                raise ValueError(f"Unexpected model configuration in {checkpoint_path}")
            np.testing.assert_array_equal(manifest["splits"]["train"]["years"], list(range(1980, 2020)))
            if checkpoint["data_manifest"]["transforms"] != manifest["transforms"]:
                raise ValueError(f"Checkpoint transforms differ from {manifest_path}")
            model = REFINE(config).to(self.device).eval()
            model.load_state_dict(checkpoint["model"])
            statics = {}
            for grid in ("lr", "hr"):
                directory = base / "data/shared"
                elevation = np.load(directory / f"elevation_{grid}.npy")
                norm = manifest["static"]
                elevation = (elevation - norm["elevation_mean"]) / norm["elevation_std"]
                statics[grid] = np.concatenate([
                    elevation[None],
                    np.load(directory / f"coordinates_{grid}.npy"),
                    np.load(directory / f"valid_{grid}.npy")[None],
                ]).astype("f4")
                if statics[grid].shape != (4, *manifest[f"{grid}_shape"]):
                    raise ValueError(f"Unexpected static grid for {stage}/{grid}")
            padded = {halo: [
                torch.from_numpy(mirror(statics["lr"], halo))[None].to(self.device),
                torch.from_numpy(mirror(statics["hr"], halo * scale))[None].to(self.device),
            ] for halo in set(stage_halos)}
            self.stages.append((model, specs_from_manifest(manifest), padded, scale))
            self.checkpoints[stage] = sha256(checkpoint_path)
            self.manifests[stage] = sha256(manifest_path)

    def predict(self, physical, day, strategy):
        phase = 2 * np.pi * (day.timetuple().tm_yday - 1) / 365.25
        season = torch.tensor([[np.sin(phase), np.cos(phase)]], dtype=torch.float32, device=self.device)
        stage1_halo, stage2_halo = STRATEGIES[strategy]
        physical = mirror(physical, stage1_halo)
        for index, (halo, (model, specs, statics, scale)) in enumerate(zip(
            (stage1_halo, stage2_halo), self.stages, strict=True
        )):
            if index == 1 and not stage1_halo:
                physical = mirror(physical, stage2_halo)
            values = transform_channels_numpy(physical, NAMES, specs)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(torch.from_numpy(values)[None].to(self.device), *statics[halo], season)
            if index == 1 and halo:
                crop = halo * scale
                output = output[..., crop:-crop, crop:-crop]
            physical = inverse_channels_numpy(output[0].float().cpu().numpy(), NAMES, specs)
            del output
        if not np.isfinite(physical).all():
            raise ValueError(f"Nonfinite prediction for {day}")
        invalid = physical[0] > physical[1]
        midpoint = (physical[0][invalid] + physical[1][invalid]) * 0.5
        physical[:2, invalid] = midpoint
        return physical


def edge_regions(shape):
    distance = np.minimum(
        np.minimum(np.arange(shape[0]), np.arange(shape[0] - 1, -1, -1))[:, None],
        np.minimum(np.arange(shape[1]), np.arange(shape[1] - 1, -1, -1))[None, :],
    )
    return {
        "edge_0_5": distance < 6,
        "edge_6_11": (distance >= 6) & (distance < 12),
        "inner_12_47": (distance >= 12) & (distance < 48),
        "interior_48_plus": distance >= 48,
    }


def validate(grid, quick):
    names = tuple(STRATEGIES)
    model = Cascade(names)
    shape = (len(grid["lat"]), len(grid["lon"]))
    regions = edge_regions(shape)
    sums = {strategy: {band: np.zeros((3, 4)) for band in regions} for strategy in names}
    sample_dates = []
    for year in (2022, 2023):
        with ExitStack() as stack:
            inputs, targets = [], []
            for suffix, fields, scale in (("1deg", inputs, 24), ("trim", targets, 1)):
                for name in NAMES:
                    path = SOURCE / "data" / f"Daymet_ERA5_{name}_dy_{year}_{suffix}.nc"
                    source = stack.enter_context(Dataset(path))
                    check_grid(source, [nested_axis(grid[key][:], scale) for key in ("lat", "lon")])
                    year_dates = np.datetime64(f"{year}-01-01") + np.arange(365)
                    np.testing.assert_array_equal(dates(source), year_dates.astype(str))
                    fields.append(source[f"{name}_dy"])
            months = (1, 7) if quick else range(1, 13)
            for month in months:
                for day_of_month in ((15,) if quick else (1, 15)):
                    day = date(year, month, day_of_month)
                    index = day.timetuple().tm_yday - 1
                    sample_dates.append(day.isoformat())
                    coarse = read_fields(inputs, index)
                    target = read_fields(targets, index)
                    target[2] = np.maximum(target[2], 0.0)
                    for strategy in names:
                        prediction = model.predict(coarse, day, strategy)
                        for band, mask in regions.items():
                            errors = prediction[:, mask] - target[:, mask]
                            wet_bias = (prediction[:, mask] > 1).sum(axis=1) - (target[:, mask] > 1).sum(axis=1)
                            sums[strategy][band] += np.stack((
                                errors.sum(axis=1, dtype="f8"),
                                np.abs(errors).sum(axis=1, dtype="f8"),
                                np.square(errors).sum(axis=1, dtype="f8"),
                                wet_bias,
                            ), axis=1)
                    print("Validated", day, flush=True)
    metrics = {}
    for strategy in names:
        metrics[strategy] = {}
        for band, mask in regions.items():
            averages = sums[strategy][band] / (mask.sum() * len(sample_dates))
            metrics[strategy][band] = {
                name: {"bias": row[0], "mae": row[1], "rmse": np.sqrt(row[2]),
                       **({"wet_day_frequency_bias": row[3]} if name == "prcp" else {})}
                for name, row in zip(NAMES, averages, strict=True)
            }

    # Select an improvement in outer-band precipitation bias and MAE. Record
    # all variables and distances so the campaign can be evaluated separately.
    baseline = metrics["unbuffered"]["edge_0_5"]["prcp"]
    candidates = [
        name for name in names[1:]
        if metrics[name]["edge_0_5"]["prcp"]["mae"] < baseline["mae"]
        and abs(metrics[name]["edge_0_5"]["prcp"]["bias"]) < abs(baseline["bias"])
    ]
    selected = min(candidates, key=lambda name: metrics[name]["edge_0_5"]["prcp"]["mae"], default=None)
    if selected:
        with ExitStack() as stack:
            fields, _ = open_gcm(stack, grid)
            for day in (date(1980, 1, 1), date(2019, 7, 15)):
                index = (day - date(1980, 1, 1)).days
                prediction = model.predict(read_fields(fields, index), day, selected)
                print("ACCESS-CM2 smoke", day, selected, prediction.shape,
                      list(zip(prediction.min(axis=(1, 2)).tolist(), prediction.max(axis=(1, 2)).tolist())), flush=True)
    report = {"selected": selected, "sample_dates": sample_dates, "checkpoint_sha256": model.checkpoints,
              "manifest_sha256": model.manifests, "metrics": metrics, "strategies": STRATEGIES}
    write_report(OUTPUT / ("validation_quick.json" if quick else "validation.json"), report)
    print("Boundary validation selected", selected, flush=True)
    if selected is None:
        raise RuntimeError("Neither buffer improved both precipitation bias and MAE in the outer six cells")


def provenance(model, strategy):
    return json.dumps({
        "checkpoint_sha256": model.checkpoints,
        "manifest_sha256": model.manifests,
        "strategy": strategy,
        "halo_by_stage_input_cells": STRATEGIES[strategy],
        "halo_type": "symmetric reflection about the grid edge",
        "source_files": {str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in INPUTS},
        "code_sha256": sha256(Path(__file__)),
        "model_code_sha256": sha256(ROOT / "refine_downscaling/model.py"),
        "transforms_code_sha256": sha256(ROOT / "refine_downscaling/transforms.py"),
    }, sort_keys=True)


def check_gcm_boundary(grid):
    report = json.loads((OUTPUT / "validation.json").read_text())
    strategy = report["selected"]
    names = ("unbuffered", strategy)
    model = Cascade(names)
    if model.checkpoints != report["checkpoint_sha256"] or model.manifests != report["manifest_sha256"]:
        raise ValueError("The GCM check checkpoints or manifests differ from validation")
    shape = (3, len(grid["lat"]), len(grid["lon"]))
    means = {name: np.zeros(shape, dtype="f8") for name in names}
    samples = [date(year, month, 15) for year in (1980, 2019) for month in range(1, 13)]
    with ExitStack() as stack:
        fields, _ = open_gcm(stack, grid)
        for day in samples:
            coarse = read_fields(fields, (day - date(1980, 1, 1)).days)
            for name in names:
                means[name] += model.predict(coarse, day, name) / len(samples)
            print("Checked ACCESS-CM2 boundary", day, flush=True)
    metrics = {}
    for name, mean in means.items():
        metrics[name] = {}
        sides = {"south": mean, "north": mean[:, ::-1], "west": mean.swapaxes(1, 2),
                 "east": mean[:, :, ::-1].swapaxes(1, 2)}
        for side, values in sides.items():
            # Exclude corners and compare adjacent strips along the same edge.
            outer = values[:, :6, 24:-24].mean(axis=1)
            next_strip = values[:, 6:12, 24:-24].mean(axis=1)
            delta = outer - next_strip
            metrics[name][side] = {
                variable: {"signed_strip_difference": signed, "mean_absolute_strip_difference": absolute}
                for variable, signed, absolute in zip(
                    NAMES, delta.mean(axis=1), np.abs(delta).mean(axis=1), strict=True
                )
            }
    write_report(OUTPUT / "gcm_boundary_check.json", {
        "selected": strategy, "checkpoint_sha256": model.checkpoints, "metrics": metrics,
        "sample_dates": [day.isoformat() for day in samples],
        "definition": "Outer six cells minus the next six in the sampled mean; this includes real weather gradients",
    })


def downscale(grid, year):
    report = json.loads((OUTPUT / "validation.json").read_text())
    strategy = report["selected"]
    if strategy not in STRATEGIES or strategy == "unbuffered":
        raise ValueError("Missing a validated buffer strategy")
    model = Cascade((strategy,))
    if model.checkpoints != report["checkpoint_sha256"] or model.manifests != report["manifest_sha256"]:
        raise ValueError("The production checkpoints or manifests differ from validation")
    record = provenance(model, strategy)
    path = OUTPUT / f"tmin_tmax_prcp_day_{CAMPAIGN}_REFINE_40y_{year}.nc"
    offset = (date(year, 1, 1) - date(1980, 1, 1)).days
    count = 365 + calendar.isleap(year)
    with path.with_suffix(".lock").open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            with Dataset(path) as nc:
                if nc.provenance == record and nc.status == "complete" and len(nc["time"]) == count:
                    print("Verified existing", path, flush=True)
                    return
            raise FileExistsError(f"Existing output has different provenance: {path}")
        fields, time = open_gcm(stack, grid)
        temporary = path.with_suffix(".nc.partial")
        with Dataset(temporary, "w") as nc:
            nc.setncatts({
                "Conventions": "CF-1.8", "source_id": "ACCESS-CM2", "experiment_id": "ssp585",
                "variant_label": "r1i1p1f1", "grid_label": "gn", "provenance": record,
                "title": "Daily 1/24 degree climate from the buffered 40-year REFINE cascade",
                "temperature_order_enforced": "Final output only; crossed values set to their midpoint",
            })
            nc.createDimension("time", count)
            nc.createDimension("bnds", 2)
            for key in ("lat", "lon"):
                nc.createDimension(key, len(grid[key]))
                for var in (key, f"{key}_bnds"):
                    source = grid[var]
                    dest = nc.createVariable(var, source.dtype, source.dimensions)
                    dest.setncatts({attr: source.getncattr(attr) for attr in source.ncattrs() if attr != "_FillValue"})
                    dest[:] = source[:]
            t = nc.createVariable("time", "f8", ("time",))
            t.setncatts({"units": time.units, "calendar": CALENDAR, "bounds": "time_bnds", "standard_name": "time"})
            timestamps = np.asarray(time[offset:offset + count])
            t[:] = timestamps
            nc.createVariable("time_bnds", "f8", ("time", "bnds"))[:] = timestamps[:, None] + [-0.5, 0.5]
            output = []
            for name, unit, standard in zip(
                NAMES, UNITS, ("air_temperature", "air_temperature", "lwe_precipitation_rate"), strict=True
            ):
                variable = nc.createVariable(name, "f4", ("time", "lat", "lon"),
                                             zlib=True, complevel=1, chunksizes=(1, 228, 516), fill_value=np.float32(np.nan))
                variable.setncatts({"units": unit, "standard_name": standard,
                                    "cell_methods": f"time: {dict(tmin='minimum', tmax='maximum', prcp='mean')[name]}"})
                output.append(variable)
            for i in range(count):
                day = date(year, 1, 1) + timedelta(days=i)
                prediction = model.predict(read_fields(fields, offset + i), day, strategy)
                for variable, values in zip(output, prediction, strict=True):
                    variable[i] = values
                if i % 30 == 0 or i == count - 1:
                    nc.sync()
                    print(day, f"{i + 1}/{count}", flush=True)
            nc.status = "complete"
        temporary.replace(path)
    print("Complete", path, flush=True)


def audit(grid):
    report = json.loads((OUTPUT / "validation.json").read_text())
    outputs = []
    for year in range(1980, 2020):
        path = OUTPUT / f"tmin_tmax_prcp_day_{CAMPAIGN}_REFINE_40y_{year}.nc"
        with Dataset(path) as nc:
            record = json.loads(nc.provenance)
            expected = np.arange(np.datetime64(f"{year}-01-01"), np.datetime64(f"{year + 1}-01-01")).astype(str)
            np.testing.assert_array_equal(dates(nc), expected)
            check_grid(nc, [grid[key][:] for key in ("lat", "lon")])
            if nc.status != "complete" or record["checkpoint_sha256"] != report["checkpoint_sha256"] or record["strategy"] != report["selected"]:
                raise ValueError(f"Unexpected output provenance: {path}")
            for i in (0, len(expected) // 2, len(expected) - 1):
                a = read_fields([nc[name] for name in NAMES], i)
                if (a[0] > a[1]).any() or (a[2] < 0).any():
                    raise ValueError(f"Out-of-range output in {path} at {expected[i]}")
            outputs.append({"year": year, "days": len(expected), "file": path.name, "bytes": path.stat().st_size})
    write_report(OUTPUT / "campaign_complete.json", {
        "strategy": report["selected"], "checkpoint_sha256": report["checkpoint_sha256"],
        "variables": NAMES, "files": outputs, "days": sum(item["days"] for item in outputs),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "validate", "quick", "check_gcm", "year", "audit"))
    parser.add_argument("--year", type=int, choices=range(1980, 2020))
    args = parser.parse_args()
    if (args.mode == "year") != (args.year is not None):
        parser.error("year mode requires --year and other modes do not accept it")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    with Dataset(GRID) as grid:
        if args.mode == "preflight":
            with ExitStack() as stack:
                fields, _ = open_gcm(stack, grid)
                print("Aligned ACCESS-CM2 inputs", [(v.name, v.shape) for v in fields], flush=True)
        elif args.mode == "audit":
            audit(grid)
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("Run model inference on a Riker GPU")
            if args.mode == "year":
                downscale(grid, args.year)
            elif args.mode == "check_gcm":
                check_gcm_boundary(grid)
            else:
                validate(grid, args.mode == "quick")


if __name__ == "__main__":
    main()
