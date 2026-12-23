#!/usr/bin/env python3
"""Evaluate CONUS 2-stage REFINE (prcp, tmean, runoff) with cascade_mirror on held-out splits.

Modes:
  - stage1:          1deg -> 0.25deg (4x) with 8-cell reflected halo
  - stage2_isolated: true 0.25deg -> 1/24deg (6x) with 32-cell reflected halo
  - cascade:         end-to-end 1deg -> 0.25deg -> 1/24deg (24x) with 8 -> 32 reflected halos

Reports per-variable:
  - MAE, RMSE, bias, bilinear improvement %, NSE, and Kling-Gupta Efficiency (KGE, r, alpha, beta)
  - Hydrological regime tails:
      * prcp:   wet (> 1.0 mm/day) and heavy (> 10.0 mm/day)
      * runoff: active (> 0.5 mm/day), high-flow (> 2.0 mm/day ~p90), extreme (> 8.0 mm/day ~p99)
      * tmean:  near-freezing/snowmelt (-5..+5 degC) and sub-freezing (< 0 degC)
  - Spatial detail metrics (std ratio and correlation of residual vs bilinear baseline)
  - Coarse-cell water-balance conservation MAE strictly on interior valid LR & HR cells
Both on each variable's full valid domain and on the common CONUS VIC4 runoff land mask.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from refine_downscaling.model import REFINE, REFINEConfig, count_parameters
from refine_downscaling.stage2_data import Stage2FullFieldDataset
from refine_downscaling.transforms import (
    PRECIPITATION_NAMES,
    RUNOFF_NAMES,
    TEMPERATURE_NAMES,
    inverse_channels_numpy,
    transform_channels_numpy,
)


DEFAULT_WORK_DIR = Path("artifacts/conus_prcp_tmean_runoff_v1")


def mirror_3d(array: np.ndarray, halo: int) -> np.ndarray:
    if halo <= 0:
        return array
    return np.pad(array, ((0, 0), (halo, halo), (halo, halo)), mode="symmetric")


def _kge_stats(
    n: int, p_sum: float, p_sq: float, t_sum: float, t_sq: float, pt_sum: float
) -> dict[str, float]:
    if n <= 1:
        return {"kge": float("nan"), "r": float("nan"), "alpha": float("nan"), "beta": float("nan")}
    p_mean = p_sum / n
    t_mean = t_sum / n
    p_var = max(p_sq / n - p_mean * p_mean, 0.0)
    t_var = max(t_sq / n - t_mean * t_mean, 0.0)
    p_std = float(np.sqrt(p_var))
    t_std = float(np.sqrt(t_var))
    cov = pt_sum / n - p_mean * t_mean
    r = float(np.clip(cov / max(p_std * t_std, 1e-12), -1.0, 1.0)) if (p_std > 0 and t_std > 0) else float("nan")
    alpha = float(p_std / t_std) if t_std > 1e-12 else float("nan")
    beta = float(p_mean / t_mean) if abs(t_mean) > 1e-12 else float("nan")
    if np.isfinite(r) and np.isfinite(alpha) and np.isfinite(beta):
        kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    else:
        kge = float("nan")
    return {"kge": kge, "r": r, "alpha": alpha, "beta": beta}


class HydroMetricAccumulator:
    """Streaming accuracy, KGE, hydrological regime tails, spatial detail, and conservation."""

    def __init__(self, variable_names: tuple[str, ...], scale_factor: int) -> None:
        self.variable_names = variable_names
        self.scale_factor = int(scale_factor)
        n = len(variable_names)
        self.m_sum = np.zeros(n, dtype=np.float64)
        self.m_abs = np.zeros(n, dtype=np.float64)
        self.m_sq = np.zeros(n, dtype=np.float64)
        self.b_sum = np.zeros(n, dtype=np.float64)
        self.b_abs = np.zeros(n, dtype=np.float64)
        self.b_sq = np.zeros(n, dtype=np.float64)
        self.p_sum = np.zeros(n, dtype=np.float64)
        self.p_sq = np.zeros(n, dtype=np.float64)
        self.pt_sum = np.zeros(n, dtype=np.float64)
        self.bp_sum = np.zeros(n, dtype=np.float64)
        self.bp_sq = np.zeros(n, dtype=np.float64)
        self.bpt_sum = np.zeros(n, dtype=np.float64)
        self.t_sum = np.zeros(n, dtype=np.float64)
        self.t_sq = np.zeros(n, dtype=np.float64)
        self.count = np.zeros(n, dtype=np.int64)

        # Spatial detail (residual over bilinear: dp = p - b, dt = t - b)
        self.dp_sum = np.zeros(n, dtype=np.float64)
        self.dp_sq = np.zeros(n, dtype=np.float64)
        self.dt_sum = np.zeros(n, dtype=np.float64)
        self.dt_sq = np.zeros(n, dtype=np.float64)
        self.dpdt_sum = np.zeros(n, dtype=np.float64)

        # Per-variable regime diagnostics
        self.regimes: list[dict[str, dict[str, float | int]]] = [{} for _ in range(n)]

        # Coarse-cell volume conservation on strictly interior valid LR & HR cells
        self.cons_abs = np.zeros(n, dtype=np.float64)
        self.cons_count = np.zeros(n, dtype=np.int64)

    def _accum_regime(
        self, ch: int, label: str, mask_sub: np.ndarray, me: np.ndarray, be: np.ndarray
    ) -> None:
        cnt = int(mask_sub.sum())
        if cnt == 0:
            return
        rec = self.regimes[ch].setdefault(
            label, {"m_abs": 0.0, "m_bias": 0.0, "b_abs": 0.0, "count": 0}
        )
        rec["m_abs"] += float(np.abs(me[mask_sub]).sum())
        rec["m_bias"] += float(me[mask_sub].sum())
        rec["b_abs"] += float(np.abs(be[mask_sub]).sum())
        rec["count"] += cnt

    def update(
        self,
        prediction: np.ndarray,
        baseline: np.ndarray,
        target: np.ndarray,
        lr_raw: np.ndarray,
        valid: np.ndarray,
        valid_lr: np.ndarray | None = None,
    ) -> None:
        sf = self.scale_factor
        for ch, name in enumerate(self.variable_names):
            v = valid[ch] if valid.ndim == 3 and valid.shape[0] > 1 else (
                valid[0] if valid.ndim == 3 else valid
            )
            mask = v & np.isfinite(prediction[ch]) & np.isfinite(target[ch]) & np.isfinite(baseline[ch])
            if not mask.any():
                continue
            p = prediction[ch][mask].astype(np.float64)
            b = baseline[ch][mask].astype(np.float64)
            t = target[ch][mask].astype(np.float64)
            me = p - t
            be = b - t
            self.m_sum[ch] += me.sum()
            self.m_abs[ch] += np.abs(me).sum()
            self.m_sq[ch] += np.square(me).sum()
            self.b_sum[ch] += be.sum()
            self.b_abs[ch] += np.abs(be).sum()
            self.b_sq[ch] += np.square(be).sum()
            self.p_sum[ch] += p.sum()
            self.p_sq[ch] += np.square(p).sum()
            self.pt_sum[ch] += (p * t).sum()
            self.bp_sum[ch] += b.sum()
            self.bp_sq[ch] += np.square(b).sum()
            self.bpt_sum[ch] += (b * t).sum()
            self.t_sum[ch] += t.sum()
            self.t_sq[ch] += np.square(t).sum()
            self.count[ch] += int(mask.sum())

            # Spatial fine-scale detail relative to bilinear baseline
            dp = p - b
            dt = t - b
            self.dp_sum[ch] += dp.sum()
            self.dp_sq[ch] += np.square(dp).sum()
            self.dt_sum[ch] += dt.sum()
            self.dt_sq[ch] += np.square(dt).sum()
            self.dpdt_sum[ch] += (dp * dt).sum()

            lname = name.lower()
            if lname in PRECIPITATION_NAMES:
                self._accum_regime(ch, "wet_gt_1mm", t > 1.0, me, be)
                self._accum_regime(ch, "heavy_gt_10mm", t > 10.0, me, be)
            elif lname in RUNOFF_NAMES:
                self._accum_regime(ch, "active_gt_0p5mm", t > 0.5, me, be)
                self._accum_regime(ch, "high_flow_gt_2mm", t > 2.0, me, be)
                self._accum_regime(ch, "extreme_gt_8mm", t > 8.0, me, be)
            elif lname in TEMPERATURE_NAMES:
                self._accum_regime(ch, "snowmelt_band_m5_to_5C", (t >= -5.0) & (t <= 5.0), me, be)
                self._accum_regime(ch, "freezing_lt_0C", t < 0.0, me, be)

            if lname in PRECIPITATION_NAMES or lname in RUNOFF_NAMES:
                H, W = prediction.shape[-2:]
                h_lr, w_lr = H // sf, W // sf
                m_coarse = mask.reshape(h_lr, sf, w_lr, sf).all(axis=(1, 3))
                if valid_lr is not None:
                    v_lr = valid_lr[ch] if valid_lr.ndim == 3 and valid_lr.shape[0] > 1 else (
                        valid_lr[0] if valid_lr.ndim == 3 else valid_lr
                    )
                    m_coarse = m_coarse & v_lr
                if m_coarse.any():
                    p_coarse = prediction[ch].reshape(h_lr, sf, w_lr, sf).mean(axis=(1, 3))
                    lr_c = lr_raw[ch]
                    ok = m_coarse & np.isfinite(lr_c)
                    if ok.any():
                        self.cons_abs[ch] += np.abs(
                            p_coarse[ok].astype(np.float64) - lr_c[ok].astype(np.float64)
                        ).sum()
                        self.cons_count[ch] += int(ok.sum())

    def summary(self) -> dict:
        out = {}
        for ch, name in enumerate(self.variable_names):
            n = max(int(self.count[ch]), 1)
            t_mean = self.t_sum[ch] / n
            sst = max(self.t_sq[ch] - n * t_mean * t_mean, 1e-12)
            model_kge = _kge_stats(
                int(self.count[ch]), self.p_sum[ch], self.p_sq[ch], self.t_sum[ch], self.t_sq[ch], self.pt_sum[ch]
            )
            base_kge = _kge_stats(
                int(self.count[ch]), self.bp_sum[ch], self.bp_sq[ch], self.t_sum[ch], self.t_sq[ch], self.bpt_sum[ch]
            )
            model = {
                "bias": self.m_sum[ch] / n,
                "mae": self.m_abs[ch] / n,
                "rmse": float(np.sqrt(self.m_sq[ch] / n)),
                "nse": float(1.0 - self.m_sq[ch] / sst),
                **model_kge,
            }
            baseline = {
                "bias": self.b_sum[ch] / n,
                "mae": self.b_abs[ch] / n,
                "rmse": float(np.sqrt(self.b_sq[ch] / n)),
                "nse": float(1.0 - self.b_sq[ch] / sst),
                **base_kge,
            }
            # Fine-scale detail std ratio & correlation vs bilinear baseline
            dp_mean = self.dp_sum[ch] / n
            dt_mean = self.dt_sum[ch] / n
            dp_std = float(np.sqrt(max(self.dp_sq[ch] / n - dp_mean * dp_mean, 0.0)))
            dt_std = float(np.sqrt(max(self.dt_sq[ch] / n - dt_mean * dt_mean, 0.0)))
            detail_cov = self.dpdt_sum[ch] / n - dp_mean * dt_mean
            detail_corr = (
                float(np.clip(detail_cov / max(dp_std * dt_std, 1e-12), -1.0, 1.0))
                if (dp_std > 0 and dt_std > 0)
                else float("nan")
            )
            detail_std_ratio = float(dp_std / dt_std) if dt_std > 1e-12 else float("nan")

            entry = {
                "model": model,
                "bilinear_baseline": baseline,
                "mae_improvement_percent": 100.0 * (baseline["mae"] - model["mae"]) / max(baseline["mae"], 1e-12),
                "rmse_improvement_percent": 100.0 * (baseline["rmse"] - model["rmse"]) / max(baseline["rmse"], 1e-12),
                "spatial_detail": {
                    "detail_corr": detail_corr,
                    "detail_std_ratio": detail_std_ratio,
                },
                "count": int(self.count[ch]),
            }
            if self.regimes[ch]:
                entry["regimes"] = {
                    label: {
                        "model_mae": rec["m_abs"] / rec["count"],
                        "model_bias": rec["m_bias"] / rec["count"],
                        "bilinear_mae": rec["b_abs"] / rec["count"],
                        "count": int(rec["count"]),
                    }
                    for label, rec in self.regimes[ch].items()
                    if rec["count"] > 0
                }
            if self.cons_count[ch] > 0:
                entry["coarse_conservation_mae_mm_day"] = self.cons_abs[ch] / self.cons_count[ch]
                entry["coarse_conservation_count"] = int(self.cons_count[ch])
            out[name] = entry
        return out


def _load_model(checkpoint_path: Path, device: torch.device) -> tuple[REFINE, REFINEConfig]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = REFINEConfig.from_dict(ckpt["model_config"])
    model = REFINE(config).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, config


def _postprocess_physical(physical: np.ndarray, variable_names: tuple[str, ...]) -> np.ndarray:
    result = physical.copy()
    for ch, name in enumerate(variable_names):
        if name.lower() in (PRECIPITATION_NAMES | RUNOFF_NAMES):
            result[ch] = np.maximum(result[ch], np.float32(0.0))
    return result


def evaluate_single_stage(
    data_dir: Path,
    checkpoint_path: Path,
    split: str,
    halo: int,
    use_stage1_predictions: bool,
    max_days: int | None,
    day_stride: int,
    amp: bool,
    device: torch.device,
) -> dict:
    model, config = _load_model(checkpoint_path, device)
    dataset = Stage2FullFieldDataset(
        data_dir,
        split=split,
        variable_names=config.variable_names,
        use_stage1_predictions=use_stage1_predictions,
    )
    runoff_valid_hr = np.load(data_dir / "shared/runoff_valid_hr.npy") > 0.5
    acc_all = HydroMetricAccumulator(config.variable_names, config.scale_factor)
    acc_land = HydroMetricAccumulator(config.variable_names, config.scale_factor)

    indices = list(range(0, len(dataset), day_stride))
    if max_days is not None:
        indices = indices[:max_days]
    if not indices:
        dataset.close()
        raise ValueError(f"No evaluation days selected for split={split!r} (len={len(dataset)})")

    first = dataset[indices[0]]
    static_lr_pad = torch.from_numpy(mirror_3d(first["static_lr"].numpy(), halo))[None].to(device)
    static_hr_pad = torch.from_numpy(
        mirror_3d(first["static_hr"].numpy(), halo * config.scale_factor)
    )[None].to(device)
    crop = halo * config.scale_factor
    amp_ctx = (
        lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if amp and device.type == "cuda"
        else nullcontext()
    )

    try:
        with torch.inference_mode():
            for step, idx in enumerate(indices, 1):
                sample = dataset[idx]
                lr_pad = torch.from_numpy(mirror_3d(sample["lr"].numpy(), halo))[None].to(device)
                season = sample["season"][None].to(device)
                with amp_ctx():
                    pred_norm = model(lr_pad, static_lr_pad, static_hr_pad, season)
                if crop > 0:
                    pred_norm = pred_norm[:, :, crop:-crop, crop:-crop]
                pred_raw = _postprocess_physical(
                    inverse_channels_numpy(pred_norm[0].float().cpu().numpy(), config.variable_names, dataset.specs),
                    config.variable_names,
                )
                lr_raw = sample["lr_raw"].numpy()
                baseline = F.interpolate(
                    sample["lr_raw"][None], scale_factor=config.scale_factor, mode="bilinear", align_corners=False
                )[0].numpy()
                baseline = _postprocess_physical(baseline, config.variable_names)
                target_raw = sample["target_raw"].numpy()
                valid = sample["valid_hr"].numpy() > 0.5
                valid_lr = sample["valid_lr"].numpy() > 0.5
                acc_all.update(pred_raw, baseline, target_raw, lr_raw, valid, valid_lr=valid_lr)
                acc_land.update(
                    pred_raw, baseline, target_raw, lr_raw, valid & runoff_valid_hr[None], valid_lr=valid_lr
                )
                if step % 100 == 0 or step == len(indices):
                    print(f"[eval] Evaluated {step}/{len(indices)} days", flush=True)
    finally:
        dataset.close()

    return {
        "checkpoint": str(checkpoint_path),
        "data_dir": str(data_dir),
        "split": split,
        "days_evaluated": len(indices),
        "day_stride": day_stride,
        "mirror_halo": halo,
        "use_stage1_predictions": use_stage1_predictions,
        "variables": list(config.variable_names),
        "parameters": count_parameters(model),
        "metrics_full_domain": acc_all.summary(),
        "metrics_conus_runoff_land": acc_land.summary(),
    }


def evaluate_end_to_end_cascade(
    work_dir: Path,
    split: str,
    stage1_halo: int,
    max_days: int | None,
    day_stride: int,
    amp: bool,
    device: torch.device,
) -> dict:
    s1_dir = work_dir / "stage1/data"
    s2_dir = work_dir / "stage2/data"
    s1_model, s1_cfg = _load_model(work_dir / "stage1/run/best.pt", device)
    s2_model, s2_cfg = _load_model(work_dir / "stage2/run/best.pt", device)
    if s1_cfg.variable_names != s2_cfg.variable_names:
        raise ValueError("Stage-1 and Stage-2 variable lists differ")
    variables = s1_cfg.variable_names
    stage2_halo = stage1_halo * s1_cfg.scale_factor
    total_scale = s1_cfg.scale_factor * s2_cfg.scale_factor

    ds1 = Stage2FullFieldDataset(s1_dir, split=split, variable_names=variables, use_stage1_predictions=False)
    ds2 = Stage2FullFieldDataset(s2_dir, split=split, variable_names=variables, use_stage1_predictions=False)
    if not np.array_equal(ds1.time, ds2.time):
        ds1.close()
        ds2.close()
        raise ValueError("Stage-1 and Stage-2 split time axes do not match")

    runoff_valid_025 = np.load(s2_dir / "shared/runoff_valid_lr.npy") > 0.5
    runoff_valid_4km = np.load(s2_dir / "shared/runoff_valid_hr.npy") > 0.5
    nearest_025_idx = np.load(s2_dir / "shared/nearest_lr_runoff.npy")
    iy_025, ix_025 = nearest_025_idx[0].astype(np.intp), nearest_025_idx[1].astype(np.intp)
    runoff_ch = next((i for i, v in enumerate(variables) if v.lower() in RUNOFF_NAMES), None)

    acc_all = HydroMetricAccumulator(variables, total_scale)
    acc_land = HydroMetricAccumulator(variables, total_scale)
    indices = list(range(0, len(ds1), day_stride))
    if max_days is not None:
        indices = indices[:max_days]
    if not indices:
        ds1.close()
        ds2.close()
        raise ValueError(f"No evaluation days selected for split={split!r}")

    first1 = ds1[indices[0]]
    first2 = ds2[indices[0]]
    s1_static_lr = torch.from_numpy(mirror_3d(first1["static_lr"].numpy(), stage1_halo))[None].to(device)
    s1_static_hr = torch.from_numpy(mirror_3d(first1["static_hr"].numpy(), stage2_halo))[None].to(device)
    s2_static_lr = torch.from_numpy(mirror_3d(first2["static_lr"].numpy(), stage2_halo))[None].to(device)
    s2_static_hr = torch.from_numpy(
        mirror_3d(first2["static_hr"].numpy(), stage2_halo * s2_cfg.scale_factor)
    )[None].to(device)
    crop_4km = stage2_halo * s2_cfg.scale_factor
    amp_ctx = (
        lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if amp and device.type == "cuda"
        else nullcontext()
    )

    try:
        with torch.inference_mode():
            for step, idx in enumerate(indices, 1):
                s1 = ds1[idx]
                s2 = ds2[idx]
                season = s1["season"][None].to(device)
                lr_1deg_pad = torch.from_numpy(mirror_3d(s1["lr"].numpy(), stage1_halo))[None].to(device)
                with amp_ctx():
                    s1_out_norm = s1_model(lr_1deg_pad, s1_static_lr, s1_static_hr, season)
                if stage2_halo > 0:
                    s1_core_norm = s1_out_norm[0, :, stage2_halo:-stage2_halo, stage2_halo:-stage2_halo]
                else:
                    s1_core_norm = s1_out_norm[0]
                s1_phys = _postprocess_physical(
                    inverse_channels_numpy(s1_core_norm.float().cpu().numpy(), variables, ds1.specs),
                    variables,
                )
                s2_in_norm = transform_channels_numpy(s1_phys, variables, ds2.specs)
                if runoff_ch is not None:
                    r_field = s2_in_norm[runoff_ch]
                    s2_in_norm[runoff_ch] = np.where(runoff_valid_025, r_field, r_field[iy_025, ix_025])
                s2_in_pad = torch.from_numpy(mirror_3d(s2_in_norm, stage2_halo))[None].to(device)
                with amp_ctx():
                    s2_out_norm = s2_model(s2_in_pad, s2_static_lr, s2_static_hr, season)
                if crop_4km > 0:
                    s2_out_norm = s2_out_norm[:, :, crop_4km:-crop_4km, crop_4km:-crop_4km]
                pred_4km = _postprocess_physical(
                    inverse_channels_numpy(s2_out_norm[0].float().cpu().numpy(), variables, ds2.specs),
                    variables,
                )
                lr_1deg_raw = s1["lr_raw"].numpy()
                valid_1deg = s1["valid_lr"].numpy() > 0.5
                baseline_4km = _postprocess_physical(
                    F.interpolate(
                        s1["lr_raw"][None], scale_factor=total_scale, mode="bilinear", align_corners=False
                    )[0].numpy(),
                    variables,
                )
                target_4km = s2["target_raw"].numpy()
                valid_4km = s2["valid_hr"].numpy() > 0.5
                acc_all.update(pred_4km, baseline_4km, target_4km, lr_1deg_raw, valid_4km, valid_lr=valid_1deg)
                acc_land.update(
                    pred_4km, baseline_4km, target_4km, lr_1deg_raw,
                    valid_4km & runoff_valid_4km[None], valid_lr=valid_1deg,
                )
                if step % 100 == 0 or step == len(indices):
                    print(f"[cascade] Evaluated {step}/{len(indices)} days", flush=True)
    finally:
        ds1.close()
        ds2.close()

    return {
        "mode": "cascade_mirror",
        "stage1_checkpoint": str(work_dir / "stage1/run/best.pt"),
        "stage2_checkpoint": str(work_dir / "stage2/run/best.pt"),
        "split": split,
        "days_evaluated": len(indices),
        "day_stride": day_stride,
        "stage1_halo": stage1_halo,
        "stage2_halo": stage2_halo,
        "variables": list(variables),
        "stage1_parameters": count_parameters(s1_model),
        "stage2_parameters": count_parameters(s2_model),
        "metrics_full_domain": acc_all.summary(),
        "metrics_conus_runoff_land": acc_land.summary(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--mode", choices=["stage1", "stage2_isolated", "cascade", "all"], default="all")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--stage1-halo", type=int, default=8)
    parser.add_argument("--max-days", type=int, default=None)
    parser.add_argument("--day-stride", type=int, default=1)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    work_dir = args.work_dir.resolve()
    out_dir = (args.output_dir or (work_dir / "evaluation")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

    modes = ["stage1", "stage2_isolated", "cascade"] if args.mode == "all" else [args.mode]
    combined = {}
    for mode in modes:
        print(f"=== Running CONUS evaluation mode: {mode} (split={args.split}) ===", flush=True)
        if mode == "stage1":
            result = evaluate_single_stage(
                work_dir / "stage1/data",
                work_dir / "stage1/run/best.pt",
                args.split,
                halo=args.stage1_halo,
                use_stage1_predictions=False,
                max_days=args.max_days,
                day_stride=args.day_stride,
                amp=args.amp,
                device=device,
            )
        elif mode == "stage2_isolated":
            result = evaluate_single_stage(
                work_dir / "stage2/data",
                work_dir / "stage2/run/best.pt",
                args.split,
                halo=args.stage1_halo * 4,
                use_stage1_predictions=False,
                max_days=args.max_days,
                day_stride=args.day_stride,
                amp=args.amp,
                device=device,
            )
        else:
            result = evaluate_end_to_end_cascade(
                work_dir,
                args.split,
                stage1_halo=args.stage1_halo,
                max_days=args.max_days,
                day_stride=args.day_stride,
                amp=args.amp,
                device=device,
            )
        out_path = out_dir / f"{mode}_{args.split}_summary.json"
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(tmp, out_path)
        combined[mode] = result
        print(json.dumps(result["metrics_conus_runoff_land"], indent=2), flush=True)

    if len(modes) > 1:
        summary_path = out_dir / f"all_{args.split}_summary.json"
        tmp = summary_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(combined, indent=2) + "\n")
        os.replace(tmp, summary_path)


if __name__ == "__main__":
    main()
