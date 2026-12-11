#!/usr/bin/env python3
"""Replace cascade rainfall with a rainfall-only Stage-2 REFINE model.

The cascade's existing Stage-1 output (``predicted_005deg.nc``: tmin, tmax,
prcp on the 0.05-degree grid) is the model input, exactly as in
``pipeline_04_infer.py``: same normalization, invalid-cell masking, season
encoding and ``predict_full_field`` edge context. The existing 1 km output is
copied to ``--output`` and only its ``prcp`` variable is overwritten, so tmin
and tmax (and all coordinates/time metadata) stay byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from netCDF4 import Dataset

from refine_downscaling.daymet_prepare import check_grid, read_dates, read_grid
from refine_downscaling.data import validate_checkpoint_manifest
from refine_downscaling.inference import predict_full_field
from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.stage2_data import Stage2FullFieldDataset
from refine_downscaling.transforms import inverse_numpy, specs_from_manifest, transform_channels_numpy


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Stage-2 prepared data (statics, transforms)")
    parser.add_argument("--stage1-predictions", type=Path, required=True, help="Cascade predicted_005deg.nc")
    parser.add_argument("--template", type=Path, required=True, help="Existing cascade predicted_001deg.nc")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    specs = specs_from_manifest(manifest)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_checkpoint_manifest(checkpoint, manifest)
    config = REFINEConfig.from_dict(checkpoint["model_config"])
    if config.outputs != ("prcp",):
        raise ValueError(f"Expected a rainfall-only checkpoint, got outputs {config.outputs}")
    inputs = config.variable_names
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = REFINE(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    statics = Stage2FullFieldDataset(args.data_dir, split="test", variable_names=inputs)
    static_lr = torch.from_numpy(statics.static_lr)[None].to(device)
    static_hr = torch.from_numpy(statics.static_hr)[None].to(device)
    invalid_hr = np.asarray(statics.static_hr[-1] < 0.5)
    lr_coordinates = tuple(np.load(args.data_dir / "shared" / f"{axis}_lr.npy") for axis in ("lat", "lon"))
    hr_coordinates = tuple(np.load(args.data_dir / "shared" / f"{axis}_hr.npy") for axis in ("lat", "lon"))

    template_sha = sha256(args.template)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial.nc")
    shutil.copyfile(args.template, temporary)

    with Dataset(args.stage1_predictions) as source, Dataset(temporary, "a") as target:
        check_grid(read_grid(source), lr_coordinates, "stage1 predictions")
        check_grid(read_grid(target), hr_coordinates, "template")
        dates = read_dates(source)
        if read_dates(target) != dates:
            raise ValueError("Stage-1 predictions and template have different dates")
        fields = [source.variables[name] for name in inputs]
        output = target.variables["prcp"]
        count = len(dates)
        with torch.no_grad():
            for start in range(0, count, args.batch_size):
                end = min(start + args.batch_size, count)
                raw = np.stack([np.asarray(np.ma.filled(f[start:end], np.nan), dtype=np.float32) for f in fields], axis=1)
                if np.any(raw[:, inputs.index("prcp")] < 0):
                    raise ValueError("Stage-1 precipitation must be nonnegative")
                valid_lr = np.isfinite(raw).all(axis=1)
                raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
                normalized = np.stack([transform_channels_numpy(sample, inputs, specs) for sample in raw])
                normalized *= valid_lr[:, None]
                batch = torch.from_numpy(normalized).to(device)
                lr_static = static_lr.expand(batch.shape[0], -1, -1, -1).clone()
                lr_static[:, -1] *= torch.from_numpy(valid_lr).to(device)
                hr_static = static_hr.expand(batch.shape[0], -1, -1, -1)
                phases = [2.0 * np.pi * (dates[i].timetuple().tm_yday - 1.0) / 365.25 for i in range(start, end)]
                season = torch.tensor([(np.sin(p), np.cos(p)) for p in phases], dtype=torch.float32, device=device)
                predicted = predict_full_field(model, batch, lr_static, hr_static, season)
                rainfall = inverse_numpy(predicted[:, 0].float().cpu().numpy(), specs["prcp"])
                rainfall[:, invalid_hr] = np.nan
                output[start:end] = rainfall
                print(f"Downscaled rainfall {end}/{count}", flush=True)
        output.long_name = "REFINE downscaled prcp (rainfall-only Stage-2 model)"
        output.source_checkpoint = str(args.checkpoint)
        target.rainfall_model = str(args.checkpoint)
        target.temperature_source = f"copied unchanged from {args.template}"

    temporary.rename(args.output)
    with Dataset(args.template) as old, Dataset(args.output) as new:
        for name in ("tmin", "tmax"):
            for start in range(0, len(new.dimensions["time"]), 30):
                a = np.ma.filled(old[name][start:start + 30], np.nan)
                b = np.ma.filled(new[name][start:start + 30], np.nan)
                if not np.array_equal(a, b, equal_nan=True):
                    raise RuntimeError(f"{name} changed while copying")
    metadata = {
        "checkpoint": str(args.checkpoint),
        "data_dir": str(args.data_dir),
        "stage1_predictions": str(args.stage1_predictions),
        "template": str(args.template),
        "template_sha256": template_sha,
        "output": str(args.output),
        "replaced_variables": ["prcp"],
        "unchanged_variables": ["tmin", "tmax"],
        "precipitation_boundary": "reflected_backbone_residual_context",
        "days": len(dates),
        "start_date": dates[0].date().isoformat(),
        "end_date": dates[-1].date().isoformat(),
    }
    Path(str(args.output) + ".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
