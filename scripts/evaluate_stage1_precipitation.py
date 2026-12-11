#!/usr/bin/env python3
"""Compare stage-1 rainfall checkpoints on full validation fields.

Works for legacy three-output checkpoints and rainfall-only checkpoints
(output_variables=("prcp",)). Inputs are the true coarse Daymet fields, so this
scores each stage in isolation. Besides MAE/RMSE it measures fine-scale
texture: "detail" is log1p(field) minus the bilinear upsampling of log1p of
its own 5x5 block mean. On wet pixels (block mean of the reference >= 1
mm/day, excluding a border strip) it reports the detail standard-deviation
ratio (model/reference; 1 = as textured as Daymet) and the detail correlation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from refine_downscaling.inference import predict_full_field
from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.stage2_data import Stage2FullFieldDataset
from refine_downscaling.transforms import inverse_numpy


def detail(field: torch.Tensor, factor: int) -> torch.Tensor:
    coarse = F.avg_pool2d(field, factor)
    smooth = F.interpolate(torch.log1p(coarse), scale_factor=factor, mode="bilinear", align_corners=False)
    return torch.log1p(field) - smooth, coarse


def load_model(path: Path, device: torch.device) -> REFINE:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = REFINE(REFINEConfig.from_dict(checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True,
                        help="Repeat to compare several checkpoints")
    parser.add_argument("--label", action="append", help="One per checkpoint")
    parser.add_argument("--split", default="val")
    parser.add_argument("--day-stride", type=int, default=1)
    parser.add_argument("--border", type=int, default=10, help="HR pixels excluded at each edge")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = args.label or [path.parent.name for path in args.checkpoint]
    if len(labels) != len(args.checkpoint):
        raise ValueError("Give one --label per --checkpoint")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_model(path, device) for path in args.checkpoint]
    inputs = models[0].config.variable_names
    if any(model.config.variable_names != inputs for model in models):
        raise ValueError("All checkpoints must read the same input variables")
    dataset = Stage2FullFieldDataset(args.data_dir, split=args.split, variable_names=inputs)
    spec = dataset.specs["prcp"]
    factor = int(dataset.scale_factor)
    channel_in = inputs.index("prcp")
    border = args.border

    names = labels + ["bilinear"]
    sums = {name: dict(abs=0.0, sq=0.0, bias=0.0, n=0, wet_abs=0.0, wet_n=0, heavy_abs=0.0, heavy_n=0,
                       d_pp=0.0, d_rr=0.0, d_pr=0.0, d_n=0, grad=0.0) for name in names}
    ref_grad = 0.0
    days = range(0, len(dataset), args.day_stride)
    with torch.no_grad():
        for count, index in enumerate(days):
            sample = dataset[index]
            batch = {key: value[None].to(device) for key, value in sample.items()}
            truth = batch["target_raw"][:, channel_in:channel_in + 1].double()
            valid = batch["valid_hr"] > 0.5
            fields = {}
            for label, model in zip(labels, models):
                predicted = predict_full_field(
                    model, batch["lr"], batch["static_lr"], batch["static_hr"], batch["season"]
                )
                channel = model.config.outputs.index("prcp")
                normalized = predicted[0, channel].float().cpu().numpy()
                fields[label] = torch.from_numpy(inverse_numpy(normalized, spec))[None, None].to(device).double()
            baseline = F.interpolate(batch["lr"], scale_factor=factor, mode="bilinear", align_corners=False)
            fields["bilinear"] = torch.from_numpy(
                inverse_numpy(baseline[0, channel_in].float().cpu().numpy(), spec)
            )[None, None].to(device).double()

            truth_detail, truth_coarse = detail(truth.clamp_min(0), factor)
            wet_block = F.interpolate(truth_coarse, scale_factor=factor, mode="nearest") >= 1.0
            interior = torch.zeros_like(valid)
            interior[..., border:-border, border:-border] = True
            # Detail needs every pixel of a 5x5 block to be valid.
            block_valid = F.interpolate(
                (F.avg_pool2d(valid.double(), factor) > 0.999).double(), scale_factor=factor, mode="nearest"
            ) > 0.5
            detail_mask = interior & block_valid & wet_block
            pair = valid[..., :, 1:] & valid[..., :, :-1] & interior[..., :, 1:]
            ref_grad += (truth[..., :, 1:] - truth[..., :, :-1]).abs()[pair].sum().item()
            for name, field in fields.items():
                s = sums[name]
                error = (field - truth)[valid]
                s["abs"] += error.abs().sum().item(); s["sq"] += (error ** 2).sum().item()
                s["bias"] += error.sum().item(); s["n"] += error.numel()
                wet = valid & (truth >= 1.0); heavy = valid & (truth >= 10.0)
                s["wet_abs"] += (field - truth)[wet].abs().sum().item(); s["wet_n"] += int(wet.sum())
                s["heavy_abs"] += (field - truth)[heavy].abs().sum().item(); s["heavy_n"] += int(heavy.sum())
                field_detail, _ = detail(field.clamp_min(0), factor)
                p, r = field_detail[detail_mask], truth_detail[detail_mask]
                s["d_pp"] += (p * p).sum().item(); s["d_rr"] += (r * r).sum().item()
                s["d_pr"] += (p * r).sum().item(); s["d_n"] += p.numel()
                s["grad"] += (field[..., :, 1:] - field[..., :, :-1]).abs()[pair].sum().item()
            if count % 50 == 0:
                print(f"day {count + 1}/{len(days)}", flush=True)

    report = {"split": args.split, "days": len(days), "checkpoints": dict(zip(labels, map(str, args.checkpoint))),
              "metrics": {}}
    for name in names:
        s = sums[name]
        report["metrics"][name] = {
            "mae": s["abs"] / s["n"], "rmse": (s["sq"] / s["n"]) ** 0.5, "bias": s["bias"] / s["n"],
            "wet_mae_ge1mm": s["wet_abs"] / max(s["wet_n"], 1),
            "heavy_mae_ge10mm": s["heavy_abs"] / max(s["heavy_n"], 1),
            # Uncentred (detail has ~zero mean by construction within blocks).
            "detail_std_ratio": (s["d_pp"] / max(s["d_rr"], 1e-30)) ** 0.5,
            "detail_correlation": s["d_pr"] / max((s["d_pp"] * s["d_rr"]) ** 0.5, 1e-30),
            "edge_sharpness_ratio": s["grad"] / max(ref_grad, 1e-30),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    header = f"{'model':28s} {'MAE':>7s} {'RMSE':>7s} {'bias':>7s} {'wetMAE':>7s} {'hvyMAE':>7s} {'det.std':>7s} {'det.cor':>7s} {'edge':>6s}"
    print(header)
    for name, m in report["metrics"].items():
        print(f"{name:28s} {m['mae']:7.4f} {m['rmse']:7.4f} {m['bias']:7.4f} {m['wet_mae_ge1mm']:7.4f} "
              f"{m['heavy_mae_ge10mm']:7.4f} {m['detail_std_ratio']:7.3f} {m['detail_correlation']:7.3f} "
              f"{m['edge_sharpness_ratio']:6.3f}")


if __name__ == "__main__":
    main()
