#!/usr/bin/env python3
"""Export boundary-buffered (cascade_mirror) CONUS Stage-1 0.25deg predictions for Stage-2 training.

Runs the completed Stage-1 checkpoint (1deg -> 0.25deg, 4x) across all 40 years (1980-2019)
using symmetric 8-cell reflection halo padding (crop 32 cells at 0.25deg) so Stage 2 trains
on the exact same edge-artifact-free 0.25deg distribution produced at cascade inference time.
Non-negative fluxes (prcp, runoff) are clamped to >= 0, and runoff is masked to NaN outside
the static 0.25deg CONUS VIC4 land mask.

Supports sharding across GPUs (--shard-index / --num-shards) followed by atomic manifest
registration (--register-manifest) into stage2/data/manifest.json with SHA-256 provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from netCDF4 import Dataset

from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.stage2_data import Stage2FullFieldDataset, load_stage2_manifest
from refine_downscaling.transforms import (
    PRECIPITATION_NAMES,
    RUNOFF_NAMES,
    inverse_channels_numpy,
)


DEFAULT_WORK_DIR = Path("artifacts/conus_prcp_tmean_runoff_v1")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mirror_3d(array: np.ndarray, halo: int) -> np.ndarray:
    if halo <= 0:
        return array
    return np.pad(array, ((0, 0), (halo, halo), (halo, halo)), mode="symmetric")


def verify_stage1_ready(work_dir: Path, allow_incomplete: bool = False) -> tuple[Path, str]:
    run_dir = work_dir / "stage1/run"
    checkpoint_path = run_dir / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Stage-1 best checkpoint not found: {checkpoint_path}")
    status_path = run_dir / "training_status.json"
    if not allow_incomplete:
        if not status_path.is_file():
            raise RuntimeError(f"Stage-1 training_status.json missing: {status_path}")
        status = json.loads(status_path.read_text())
        if status.get("complete") is not True:
            raise RuntimeError(f"Stage-1 training is not marked complete: {status}")
    return checkpoint_path, sha256_file(checkpoint_path)


def export_years(
    work_dir: Path,
    halo: int,
    batch_size: int,
    shard_index: int,
    num_shards: int,
    amp: bool,
    overwrite: bool,
    allow_incomplete: bool,
) -> None:
    checkpoint_path, digest = verify_stage1_ready(work_dir, allow_incomplete=allow_incomplete)
    stage1_data_dir = work_dir / "stage1/data"
    manifest = load_stage2_manifest(stage1_data_dir)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = REFINEConfig.from_dict(checkpoint["model_config"])
    if tuple(config.variable_names) != tuple(manifest["variables"]) or config.scale_factor != 4:
        raise ValueError(
            f"Unexpected Stage-1 checkpoint config: vars={config.variable_names}, scale={config.scale_factor}"
        )
    ckpt_manifest = checkpoint.get("data_manifest", {})
    if ckpt_manifest.get("transforms") != manifest["transforms"]:
        raise ValueError("Stage-1 checkpoint transforms differ from stage1/data/manifest.json")
    ckpt_train_years = ckpt_manifest.get("splits", {}).get("train", {}).get("years")
    if ckpt_train_years is not None and list(ckpt_train_years) != list(manifest["splits"]["train"]["years"]):
        raise ValueError("Stage-1 checkpoint training years differ from stage1/data/manifest.json")

    all_years = sorted(int(y) for split in manifest["splits"].values() for y in split["years"])
    my_years = [y for idx, y in enumerate(all_years) if idx % num_shards == shard_index]
    if not my_years:
        print(f"[export] Shard {shard_index}/{num_shards}: no years assigned.", flush=True)
        return

    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = REFINE(config).to(device).eval()
    model.load_state_dict(checkpoint["model"])

    # Static runoff mask on 0.25deg HR grid (for masking exported runoff to exact CONUS land)
    runoff_valid_hr = np.load(stage1_data_dir / "shared/runoff_valid_hr.npy") > 0.5
    pred_dir = work_dir / "predictions/stage1"
    pred_dir.mkdir(parents=True, exist_ok=True)
    coarse_dir = work_dir / "source_conus_coarse"

    year_to_split = {
        int(y): split_name
        for split_name, record in manifest["splits"].items()
        for y in record["years"]
    }
    split_datasets: dict[str, Stage2FullFieldDataset] = {}

    try:
        for year in my_years:
            paths = {
                var: pred_dir / f"CONUS_{var}_dy_{year}_0p25deg.nc"
                for var in config.variable_names
            }
            if not overwrite and all(p.exists() for p in paths.values()):
                valid_existing = True
                for var, p in paths.items():
                    with Dataset(p) as nc:
                        if getattr(nc, "stage1_checkpoint_sha256", None) != digest:
                            valid_existing = False
                            break
                        if int(getattr(nc, "stage1_mirror_halo", -1)) != halo:
                            valid_existing = False
                            break
                if valid_existing:
                    print(f"[export] Shard {shard_index}: year {year} already complete (sha256 match).", flush=True)
                    continue

            split = year_to_split[year]
            if split not in split_datasets:
                split_datasets[split] = Stage2FullFieldDataset(
                    stage1_data_dir, split=split, variable_names=config.variable_names
                )
            dataset = split_datasets[split]
            indices = np.flatnonzero(dataset.time[:, 0] == year)
            days = int(manifest["year_lengths"][str(year)])
            if len(indices) != days:
                raise ValueError(f"Time index length mismatch for {year}: {len(indices)} != {days}")

            ref_path = coarse_dir / f"CONUS_prcp_dy_{year}_0p25deg.nc"
            with Dataset(ref_path) as ref_nc:
                lat = np.asarray(ref_nc.variables["lat"][:], dtype=np.float64)
                lon = np.asarray(ref_nc.variables["lon"][:], dtype=np.float64)
                time_vals = np.asarray(ref_nc.variables["time"][:], dtype=np.float64)
                time_units = str(getattr(ref_nc.variables["time"], "units", f"days since {year}-01-01"))
                calendar = str(getattr(ref_nc.variables["time"], "calendar", "standard"))

            # Precompute mirrored static fields once per year (verified static across all 40 years)
            first_sample = dataset[int(indices[0])]
            static_lr_pad = torch.from_numpy(
                mirror_3d(first_sample["static_lr"].numpy(), halo)
            )[None].to(device)
            static_hr_pad = torch.from_numpy(
                mirror_3d(first_sample["static_hr"].numpy(), halo * config.scale_factor)
            )[None].to(device)
            crop = halo * config.scale_factor

            outputs = {
                var: np.empty((days, *dataset.hr_shape), dtype=np.float32)
                for var in config.variable_names
            }
            for start in range(0, days, batch_size):
                end = min(start + batch_size, days)
                batch_lr = []
                batch_season = []
                for pos in range(start, end):
                    sample = dataset[int(indices[pos])]
                    batch_lr.append(mirror_3d(sample["lr"].numpy(), halo))
                    batch_season.append(sample["season"].numpy())
                lr_tensor = torch.from_numpy(np.stack(batch_lr, axis=0)).to(device)
                season_tensor = torch.from_numpy(np.stack(batch_season, axis=0)).to(device)
                bsz = lr_tensor.shape[0]
                with torch.inference_mode():
                    if amp and device.type == "cuda":
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            pred_norm = model(
                                lr_tensor,
                                static_lr_pad.expand(bsz, -1, -1, -1),
                                static_hr_pad.expand(bsz, -1, -1, -1),
                                season_tensor,
                            )
                    else:
                        pred_norm = model(
                            lr_tensor,
                            static_lr_pad.expand(bsz, -1, -1, -1),
                            static_hr_pad.expand(bsz, -1, -1, -1),
                            season_tensor,
                        )
                if crop > 0:
                    pred_norm = pred_norm[:, :, crop:-crop, crop:-crop]
                pred_np = pred_norm.float().cpu().numpy()
                for b_idx in range(bsz):
                    physical = inverse_channels_numpy(
                        pred_np[b_idx], config.variable_names, dataset.specs
                    )
                    if not np.isfinite(physical).all():
                        raise ValueError(f"Non-finite Stage-1 prediction at {year}/day {start + b_idx + 1}")
                    for ch, var in enumerate(config.variable_names):
                        field = physical[ch]
                        lname = var.lower()
                        if lname in PRECIPITATION_NAMES:
                            field = np.maximum(field, np.float32(0.0))
                        elif lname in RUNOFF_NAMES:
                            field = np.maximum(field, np.float32(0.0))
                            field = np.where(runoff_valid_hr, field, np.float32(np.nan))
                        outputs[var][start + b_idx] = field

            for var, out_path in paths.items():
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
                    field = dst.createVariable(
                        f"{var}_dy",
                        "f4",
                        ("time", "lat", "lon"),
                        chunksizes=(1, len(lat), len(lon)),
                        fill_value=np.float32(np.nan),
                    )
                    field[:] = outputs[var]
                    field.units = manifest["variable_metadata"][var]["units"]
                    field.long_name = f"Stage-1 REFINE cascade_mirror prediction: {var}"
                    dst.stage1_checkpoint = str(checkpoint_path.resolve())
                    dst.stage1_checkpoint_sha256 = digest
                    dst.stage1_mirror_halo = int(halo)
                    dst.stage1_training_years = json.dumps(manifest["splits"]["train"]["years"])
                os.replace(tmp_path, out_path)
            print(f"[export] Shard {shard_index}: exported year {year} ({days} days)", flush=True)
    finally:
        for ds in split_datasets.values():
            ds.close()


def register_stage2_manifest(work_dir: Path, halo: int, allow_incomplete: bool) -> None:
    checkpoint_path, digest = verify_stage1_ready(work_dir, allow_incomplete=allow_incomplete)
    stage1_manifest = load_stage2_manifest(work_dir / "stage1/data")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_train_years = (
        checkpoint.get("data_manifest", {}).get("splits", {}).get("train", {}).get("years")
    )
    manifest_train_years = [int(y) for y in stage1_manifest["splits"]["train"]["years"]]
    if ckpt_train_years is not None and [int(y) for y in ckpt_train_years] != manifest_train_years:
        raise ValueError(
            "Stage-1 checkpoint training years disagree with stage1/data/manifest.json"
        )
    train_years = manifest_train_years

    stage2_dir = work_dir / "stage2/data"
    stage2_manifest_path = stage2_dir / "manifest.json"
    stage2_manifest = json.loads(stage2_manifest_path.read_text())

    pred_dir = (work_dir / "predictions/stage1").resolve()
    rel_pred = os.path.relpath(pred_dir, stage2_dir)
    all_years = sorted(int(y) for split in stage2_manifest["splits"].values() for y in split["years"])
    expected_shape_hw = tuple(int(v) for v in stage2_manifest["lr_shape"])

    years_meta: dict[str, dict] = {}
    for year in all_years:
        expected_days = int(stage2_manifest["year_lengths"][str(year)])
        for var in stage2_manifest["variables"]:
            p = pred_dir / f"CONUS_{var}_dy_{year}_0p25deg.nc"
            if not p.is_file():
                raise FileNotFoundError(f"Missing Stage-1 prediction file: {p}")
            with Dataset(p) as nc:
                field = nc.variables[f"{var}_dy"]
                if field.shape != (expected_days, *expected_shape_hw):
                    raise ValueError(f"Shape mismatch in {p}: {field.shape}")
                if getattr(field, "units", None) != stage2_manifest["variable_metadata"][var]["units"]:
                    raise ValueError(f"Units mismatch in {p}: {getattr(field, 'units', None)}")
                if getattr(nc, "stage1_checkpoint_sha256", None) != digest:
                    raise ValueError(f"Checkpoint SHA-256 mismatch in {p}")
                if int(getattr(nc, "stage1_mirror_halo", -1)) != halo:
                    raise ValueError(f"Mirror halo mismatch in {p}")
        years_meta[str(year)] = {
            "path_template": f"{rel_pred}/CONUS_{{variable}}_dy_{year}_0p25deg.nc",
            "checkpoint": os.path.relpath(checkpoint_path.resolve(), stage2_dir),
            "checkpoint_sha256": digest,
            "mirror_halo": int(halo),
            "checkpoint_training_years": train_years,
        }

    stage2_manifest["stage1_predictions"] = {
        "allow_in_sample_training": True,
        "checkpoint_sha256": digest,
        "mirror_halo": int(halo),
        "years": years_meta,
    }
    tmp = stage2_manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stage2_manifest, indent=2) + "\n")
    os.replace(tmp, stage2_manifest_path)

    # Validate via canonical loader (enforces out-of-sample val/test provenance).
    load_stage2_manifest(stage2_dir)
    print(
        f"[register] Verified all {len(all_years) * len(stage2_manifest['variables'])} Stage-1 "
        f"prediction files (sha256={digest[:12]}...) and registered into {stage2_manifest_path}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--halo", type=int, default=8, help="Symmetric 1deg reflection halo (default: 8)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--register-manifest", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    work_dir = args.work_dir.resolve()
    if args.register_manifest:
        register_stage2_manifest(work_dir, halo=args.halo, allow_incomplete=args.allow_incomplete)
        return
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"Invalid shard {args.shard_index}/{args.num_shards}")
    export_years(
        work_dir=work_dir,
        halo=args.halo,
        batch_size=args.batch_size,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        amp=args.amp,
        overwrite=args.overwrite,
        allow_incomplete=args.allow_incomplete,
    )


if __name__ == "__main__":
    main()
