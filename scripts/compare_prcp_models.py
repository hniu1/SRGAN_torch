#!/usr/bin/env python3
"""Compare REFINE model generations on rainfall detail, per stage and in cascade.

Reads raw fields from the long-record prepared data (any split) and feeds every
model inputs normalized with *its own* checkpoint transforms, so models trained
on different year ranges are compared on identical days. Three settings:

  stage1   true 1 degree input        -> 0.25 degree, scored against Daymet 0.25
  stage2   true 0.25 degree input     -> 1/24 degree, scored against Daymet 1/24
  cascade  Stage-1 output of the pair -> Stage 2 of the pair -> 1/24 degree

A Stage-2 checkpoint may be given as TEMPERATURE_CKPT+PRCP_CKPT: rainfall then
comes from the second (e.g. a rainfall-only model) and tmin/tmax from the first.

"Detail" follows the TVA evaluator (scripts/evaluate_stage1_precipitation.py in
gm_water_energy): log1p(field) minus the bilinear upsampling of log1p of its own
block mean (block = the stage's scale factor), scored on wet blocks (reference
block mean >= 1 mm/day) away from a border strip. The detail correlation is
uncentred; the std ratio is model/reference (1 = Daymet-like texture).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.stage2_data import Stage2FullFieldDataset
from refine_downscaling.transforms import (
    inverse_channels_numpy, specs_from_manifest, transform_channels_numpy,
)

VARIABLES = ("tmin", "tmax", "prcp")


class Model:
    def __init__(self, path: Path, device: torch.device) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.config = REFINEConfig.from_dict(checkpoint["model_config"])
        if tuple(self.config.variable_names) != VARIABLES:
            raise ValueError(f"{path}: expected variables {VARIABLES}")
        self.specs = specs_from_manifest(checkpoint["data_manifest"])
        self.network = REFINE(self.config)
        self.network.load_state_dict(checkpoint["model"])
        self.network.to(device).eval()
        self.device = device

    def normalize(self, raw: np.ndarray, valid: np.ndarray) -> torch.Tensor:
        scaled = transform_channels_numpy(np.nan_to_num(raw, nan=0.0), VARIABLES, self.specs)
        scaled[:, ~valid] = 0.0
        return torch.from_numpy(np.ascontiguousarray(scaled, dtype=np.float32))

    @torch.inference_mode()
    def predict_outputs(self, raw_lr: np.ndarray, sample: dict) -> dict[str, np.ndarray]:
        """Physical-unit prediction per predicted variable from physical-unit LR fields."""
        valid_lr = sample["static_lr"][-1].numpy() > 0.5
        inputs = [self.normalize(raw_lr, valid_lr)] + [sample[k] for k in ("static_lr", "static_hr", "season")]
        inputs = [value[None].to(self.device) for value in inputs]
        # Full fields give the cross-variable attention one sequence per LR cell
        # (~118k for Stage 2), beyond the fused CUDA kernels' launch limits.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"), \
                sdpa_kernel(SDPBackend.MATH):
            output = self.network(*inputs)
        outputs = self.config.outputs
        physical = inverse_channels_numpy(output[0].float().cpu().numpy(), outputs, self.specs)
        result = dict(zip(outputs, physical))
        if "prcp" in result:
            result["prcp"] = np.maximum(result["prcp"], 0.0)
        return result

    def predict(self, raw_lr: np.ndarray, sample: dict) -> np.ndarray:
        """Physical-unit prediction (C, H, W) in VARIABLES order."""
        result = self.predict_outputs(raw_lr, sample)
        missing = set(VARIABLES) - set(result)
        if missing:
            raise ValueError(f"Checkpoint does not predict {sorted(missing)}; combine it with '+'")
        return np.stack([result[name] for name in VARIABLES])

    def bilinear(self, raw_lr: np.ndarray, sample: dict, factor: int) -> np.ndarray:
        """The model's own baseline: bilinear upsampling in normalized space."""
        valid_lr = sample["static_lr"][-1].numpy() > 0.5
        scaled = self.normalize(raw_lr, valid_lr)[None]
        up = F.interpolate(scaled, scale_factor=factor, mode="bilinear", align_corners=False)[0].numpy()
        physical = inverse_channels_numpy(up, VARIABLES, self.specs)
        physical[2] = np.maximum(physical[2], 0.0)
        return physical


class Combined:
    """tmin/tmax from one model, prcp from another (e.g. a rainfall-only model)."""

    def __init__(self, temperature: Model, rainfall: Model) -> None:
        if "prcp" not in rainfall.config.outputs:
            raise ValueError("The second checkpoint must predict prcp")
        self.temperature, self.rainfall = temperature, rainfall
        self.config, self.specs = temperature.config, temperature.specs

    def predict(self, raw_lr: np.ndarray, sample: dict) -> np.ndarray:
        fields = self.temperature.predict(raw_lr, sample)
        fields[VARIABLES.index("prcp")] = self.rainfall.predict_outputs(raw_lr, sample)["prcp"]
        return fields

    def bilinear(self, raw_lr: np.ndarray, sample: dict, factor: int) -> np.ndarray:
        return self.temperature.bilinear(raw_lr, sample, factor)


def load(spec: str, device: torch.device):
    parts = spec.split("+")
    if len(parts) == 1:
        return Model(Path(spec), device)
    if len(parts) == 2:
        return Combined(Model(Path(parts[0]), device), Model(Path(parts[1]), device))
    raise ValueError(f"Expected CKPT or TEMPERATURE_CKPT+PRCP_CKPT: {spec}")


class Scores:
    def __init__(self, factor: int, border: int) -> None:
        self.factor, self.border = factor, border
        self.rows: dict[str, dict[str, float]] = {}
        self.reference_gradient = 0.0

    def _detail(self, field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coarse = F.avg_pool2d(field, self.factor)
        smooth = F.interpolate(torch.log1p(coarse), scale_factor=self.factor, mode="bilinear", align_corners=False)
        return torch.log1p(field) - smooth, coarse

    def update(self, fields: dict[str, np.ndarray], target: np.ndarray, valid: np.ndarray) -> None:
        f, b = self.factor, self.border
        valid_t = torch.from_numpy(valid)[None, None]
        truth = torch.from_numpy(target[2].astype(np.float64))[None, None].clamp_min(0) * valid_t
        truth_detail, truth_coarse = self._detail(truth)
        wet = F.interpolate(truth_coarse, scale_factor=f, mode="nearest") >= 1.0
        interior = torch.zeros_like(valid_t); interior[..., b:-b, b:-b] = True
        block_valid = F.interpolate((F.avg_pool2d(valid_t.double(), f) > 0.999).double(),
                                    scale_factor=f, mode="nearest") > 0.5
        mask = interior & block_valid & wet
        pair = valid_t[..., :, 1:] & valid_t[..., :, :-1] & interior[..., :, 1:]
        self.reference_gradient += (truth[..., :, 1:] - truth[..., :, :-1]).abs()[pair].sum().item()
        for name, field in fields.items():
            row = self.rows.setdefault(name, dict(n=0, abs=0.0, sq=0.0, bias=0.0, pp=0.0, rr=0.0, pr=0.0,
                                                  grad=0.0, tmin_abs=0.0, tmax_abs=0.0))
            x = torch.from_numpy(field[2].astype(np.float64))[None, None].clamp_min(0) * valid_t
            error = (x - truth)[valid_t]
            row["n"] += error.numel(); row["abs"] += error.abs().sum().item()
            row["sq"] += (error ** 2).sum().item(); row["bias"] += error.sum().item()
            for channel, key in ((0, "tmin_abs"), (1, "tmax_abs")):
                row[key] += float(np.abs(field[channel] - target[channel])[valid].sum())
            detail, _ = self._detail(x)
            p, r = detail[mask], truth_detail[mask]
            row["pp"] += (p * p).sum().item(); row["rr"] += (r * r).sum().item(); row["pr"] += (p * r).sum().item()
            row["grad"] += (x[..., :, 1:] - x[..., :, :-1]).abs()[pair].sum().item()

    def summary(self) -> dict[str, dict[str, float]]:
        return {name: {
            "prcp_mae": r["abs"] / r["n"], "prcp_rmse": (r["sq"] / r["n"]) ** 0.5, "prcp_bias": r["bias"] / r["n"],
            "detail_std_ratio": (r["pp"] / r["rr"]) ** 0.5,
            "detail_corr": r["pr"] / (r["pp"] * r["rr"]) ** 0.5,
            "edge_sharpness": r["grad"] / self.reference_gradient,
            "tmin_mae": r["tmin_abs"] / r["n"], "tmax_mae": r["tmax_abs"] / r["n"],
        } for name, r in self.rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage1-data", type=Path, required=True)
    parser.add_argument("--stage2-data", type=Path)
    parser.add_argument("--pair", nargs=3, action="append", required=True,
                        metavar=("LABEL", "STAGE1_CKPT", "STAGE2_CKPT"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--day-stride", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage1-only", action="store_true",
                        help="Score only Stage 1; STAGE2_CKPT may then be '-' and --stage2-data is not read")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.stage1_only and args.stage2_data is None:
        parser.error("--stage2-data is required unless --stage1-only")
    pairs = {label: (load(s1, device), None if args.stage1_only else load(s2, device))
             for label, s1, s2 in args.pair}
    # True coarse reference inputs in both stages; the cascade feeds each pair's
    # own Stage-1 output to its Stage 2.
    data1 = Stage2FullFieldDataset(args.stage1_data, args.split, VARIABLES, use_stage1_predictions=False)
    f1 = int(data1.scale_factor)
    scores = {"stage1": Scores(f1, 2)}
    if not args.stage1_only:
        data2 = Stage2FullFieldDataset(args.stage2_data, args.split, VARIABLES, use_stage1_predictions=False)
        if not np.array_equal(data1.time, data2.time):
            raise ValueError("Stage-1 and Stage-2 data cover different days")
        f2 = int(data2.scale_factor)
        scores.update(stage2=Scores(f2, 10), cascade=Scores(f2, 10))
    days = list(range(0, len(data1), args.day_stride))
    first_label = next(iter(pairs))
    for count, index in enumerate(days):
        s1 = data1[index]
        lr1, valid1, target1 = s1["lr_raw"].numpy(), s1["valid_hr"][0].numpy() > 0.5, s1["target_raw"].numpy()
        stage1_fields = {label: m1.predict(lr1, s1) for label, (m1, _) in pairs.items()}
        m1_first, m2_first = pairs[first_label]
        stage1_fields["bilinear"] = m1_first.bilinear(lr1, s1, f1)
        scores["stage1"].update(stage1_fields, target1, valid1)
        if not args.stage1_only:
            s2 = data2[index]
            lr2, valid2, target2 = s2["lr_raw"].numpy(), s2["valid_hr"][0].numpy() > 0.5, s2["target_raw"].numpy()
            stage2_fields, cascade_fields = {}, {}
            for label, (_, m2) in pairs.items():
                stage2_fields[label] = m2.predict(lr2, s2)
                cascade_fields[label] = m2.predict(stage1_fields[label], s2)
            stage2_fields["bilinear"] = m2_first.bilinear(lr2, s2, f2)
            cascade_fields["bilinear"] = m2_first.bilinear(stage1_fields["bilinear"], s2, f2)
            scores["stage2"].update(stage2_fields, target2, valid2)
            scores["cascade"].update(cascade_fields, target2, valid2)
        if count % 10 == 0:
            print(f"day {count + 1}/{len(days)} ({tuple(int(v) for v in data1.time[index])})", flush=True)

    report = {
        "split": args.split, "years": sorted({int(y) for y in data1.time[:, 0]}), "days_scored": len(days),
        "day_stride": args.day_stride, "pairs": {label: [s1, s2] for label, s1, s2 in args.pair},
        "results": {setting: score.summary() for setting, score in scores.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for setting, rows in report["results"].items():
        print(f"\n[{setting}]")
        print(f"{'model':16s} {'MAE':>7s} {'RMSE':>7s} {'bias':>7s} {'det.std':>7s} {'det.cor':>7s} {'edge':>6s} {'tminMAE':>7s} {'tmaxMAE':>7s}")
        for name, m in rows.items():
            print(f"{name:16s} {m['prcp_mae']:7.4f} {m['prcp_rmse']:7.4f} {m['prcp_bias']:7.4f} "
                  f"{m['detail_std_ratio']:7.3f} {m['detail_corr']:7.3f} {m['edge_sharpness']:6.3f} "
                  f"{m['tmin_mae']:7.3f} {m['tmax_mae']:7.3f}")


if __name__ == "__main__":
    main()
