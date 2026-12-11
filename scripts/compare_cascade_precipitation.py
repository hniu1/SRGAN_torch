#!/usr/bin/env python3
"""Compare two full-year 1 km cascade rainfall predictions against Daymet.

Daily metrics over every valid pixel-day: MAE, RMSE, bias, wet (>=1 mm/day)
and heavy (>=10 mm/day) MAE. Texture metrics use the same definition as
scripts/evaluate_stage1_precipitation.py: detail = log1p(field) minus the
bilinear upsampling of log1p of its own 5x5 block mean, on wet blocks
(reference block mean >= 1 mm/day) away from the domain edge; reported as the
detail std ratio (prediction/Daymet) and detail correlation. Also writes, for
the four selected weeks, side-by-side weekly-mean maps (old | new | Daymet)
for the full domain and a mountain zoom, plus per-week metrics.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_pdf import PdfPages
from netCDF4 import Dataset

from refine_downscaling.daymet_prepare import check_grid, read_dates, read_grid

WEEKS = [(dt.date(2019, month, 16), dt.date(2019, month, 22)) for month in (1, 4, 7, 11)]
ZOOM = {"lat": (35.0, 36.4), "lon": (-84.9, -82.7), "name": "southern Appalachians"}


def detail(field: torch.Tensor, factor: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    coarse = F.avg_pool2d(field, factor)
    smooth = F.interpolate(torch.log1p(coarse), scale_factor=factor, mode="bilinear", align_corners=False)
    return torch.log1p(field) - smooth, coarse


class Accumulator:
    def __init__(self) -> None:
        self.s = dict(abs=0.0, sq=0.0, bias=0.0, n=0, wet_abs=0.0, wet_n=0, heavy_abs=0.0, heavy_n=0,
                      d_pp=0.0, d_rr=0.0, d_pr=0.0, grad=0.0, ref_grad=0.0)

    def add(self, pred: np.ndarray, truth: np.ndarray, border: int = 10) -> None:
        valid = np.isfinite(pred) & np.isfinite(truth)
        p = torch.from_numpy(np.where(valid, pred, 0.0).astype(np.float64))[None, None]
        t = torch.from_numpy(np.where(valid, truth, 0.0).astype(np.float64))[None, None]
        v = torch.from_numpy(valid)[None, None]
        s = self.s
        error = (p - t)[v]
        s["abs"] += error.abs().sum().item(); s["sq"] += (error ** 2).sum().item()
        s["bias"] += error.sum().item(); s["n"] += error.numel()
        wet, heavy = v & (t >= 1.0), v & (t >= 10.0)
        s["wet_abs"] += (p - t)[wet].abs().sum().item(); s["wet_n"] += int(wet.sum())
        s["heavy_abs"] += (p - t)[heavy].abs().sum().item(); s["heavy_n"] += int(heavy.sum())
        td, tc = detail(t.clamp_min(0)); pd_, _ = detail(p.clamp_min(0))
        interior = torch.zeros_like(v); interior[..., border:-border, border:-border] = True
        block = F.interpolate((F.avg_pool2d(v.double(), 5) > 0.999).double(), scale_factor=5, mode="nearest") > 0.5
        mask = interior & block & (F.interpolate(tc, scale_factor=5, mode="nearest") >= 1.0)
        a, b = pd_[mask], td[mask]
        s["d_pp"] += (a * a).sum().item(); s["d_rr"] += (b * b).sum().item(); s["d_pr"] += (a * b).sum().item()
        pair = v[..., :, 1:] & v[..., :, :-1] & interior[..., :, 1:]
        s["grad"] += (p[..., :, 1:] - p[..., :, :-1]).abs()[pair].sum().item()
        s["ref_grad"] += (t[..., :, 1:] - t[..., :, :-1]).abs()[pair].sum().item()

    def result(self) -> dict:
        s = self.s
        return {
            "mae": s["abs"] / s["n"], "rmse": (s["sq"] / s["n"]) ** 0.5, "bias": s["bias"] / s["n"],
            "wet_mae_ge1mm": s["wet_abs"] / max(s["wet_n"], 1),
            "heavy_mae_ge10mm": s["heavy_abs"] / max(s["heavy_n"], 1),
            "detail_std_ratio": (s["d_pp"] / max(s["d_rr"], 1e-30)) ** 0.5,
            "detail_correlation": s["d_pr"] / max((s["d_pp"] * s["d_rr"]) ** 0.5, 1e-30),
            "edge_sharpness_ratio": s["grad"] / max(s["ref_grad"], 1e-30),
            "valid_pixel_days": s["n"],
        }


def boundary_lines(path: Path) -> list[np.ndarray]:
    geometry = json.loads(path.read_text())
    lines = []

    def walk(item):
        if isinstance(item, dict):
            if item.get("type") in ("Polygon", "MultiPolygon"):
                polygons = item["coordinates"] if item["type"] == "MultiPolygon" else [item["coordinates"]]
                for polygon in polygons:
                    for ring in polygon:
                        lines.append(np.asarray(ring)[:, :2])
            for value in item.values():
                walk(value)
        elif isinstance(item, list):
            for value in item:
                walk(value)

    walk(geometry)
    return lines


def plot_week(fields, labels, lat, lon, start, end, lines, output, bundle) -> None:
    vmax = float(np.nanpercentile(np.concatenate([f[np.isfinite(f)] for f in fields]), 99.5))
    extent = (lon.min(), lon.max(), lat.min(), lat.max())
    origin = "lower" if lat[0] < lat[-1] else "upper"
    figure, axes = plt.subplots(2, 3, figsize=(19, 10.5), constrained_layout=True)
    for row, zoom in enumerate((False, True)):
        for column, (field, label) in enumerate(zip(fields, labels)):
            axis = axes[row, column]
            image = axis.imshow(field, extent=extent, origin=origin, cmap="YlGnBu", vmin=0, vmax=vmax,
                                interpolation="nearest", aspect="auto")
            for line in lines:
                axis.plot(line[:, 0], line[:, 1], color="white", lw=2.4)
                axis.plot(line[:, 0], line[:, 1], color="#111111", lw=1.1)
            if zoom:
                axis.set_xlim(*ZOOM["lon"]); axis.set_ylim(*ZOOM["lat"])
            else:
                axis.set_xlim(extent[0], extent[1]); axis.set_ylim(extent[2], extent[3])
                axis.add_patch(plt.Rectangle((ZOOM["lon"][0], ZOOM["lat"][0]), ZOOM["lon"][1] - ZOOM["lon"][0],
                                             ZOOM["lat"][1] - ZOOM["lat"][0], fill=False, color="red", lw=1.4))
            axis.set_title(f"{label}" + (f" · zoom: {ZOOM['name']}" if zoom else ""), fontsize=13, weight="bold")
            axis.set_xlabel("Longitude (°E)"); axis.set_ylabel("Latitude (°N)")
    figure.colorbar(image, ax=axes, shrink=0.6, label="Weekly mean precipitation (mm/day)", extend="max")
    figure.suptitle(f"{start:%B %-d}–{end:%-d}, %d · Weekly mean precipitation, 1 km" % start.year
                    + "\nprevious cascade vs. new rainfall-only Stage 2 vs. Daymet", fontsize=16, weight="bold")
    figure.savefig(output.with_suffix(".png"), dpi=150)
    figure.savefig(output.with_suffix(".pdf"))
    bundle.savefig(figure)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--tva-boundary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = args.reference_root / "001deg" / "prcp" / "daymet_TVA_prcp_2019_001deg.nc"
    lines = boundary_lines(args.tva_boundary)

    with Dataset(args.old) as old, Dataset(args.new) as new, Dataset(reference_path) as ref:
        grid = read_grid(ref)
        for name, dataset in (("old", old), ("new", new)):
            check_grid(read_grid(dataset), grid, name)
        dates = [d.date() for d in read_dates(ref)]
        assert [d.date() for d in read_dates(old)] == dates == [d.date() for d in read_dates(new)]
        lat, lon = np.asarray(grid[0]), np.asarray(grid[1])
        annual = {"old": Accumulator(), "new": Accumulator()}
        weekly = {}
        week_of = {}
        for index, (start, end) in enumerate(WEEKS):
            weekly[index] = {"old": Accumulator(), "new": Accumulator(), "sums": None}
            for offset in range((end - start).days + 1):
                week_of[dates.index(start + dt.timedelta(days=offset))] = index
        for day in range(len(dates)):
            o = np.asarray(np.ma.filled(old["prcp"][day], np.nan), dtype=np.float64)
            n = np.asarray(np.ma.filled(new["prcp"][day], np.nan), dtype=np.float64)
            t = np.asarray(np.ma.filled(ref["prcp"][day], np.nan), dtype=np.float64)
            annual["old"].add(o, t); annual["new"].add(n, t)
            if day in week_of:
                w = weekly[week_of[day]]
                w["old"].add(o, t); w["new"].add(n, t)
                stack = np.stack([o, n, t])
                w["sums"] = stack if w["sums"] is None else w["sums"] + stack
            if day % 30 == 0:
                print(f"day {day + 1}/{len(dates)}", flush=True)

    report = {"old": str(args.old), "new": str(args.new), "reference": str(reference_path),
              "annual_daily": {k: v.result() for k, v in annual.items()}, "weeks": {}}
    with PdfPages(args.output_dir / "prcp_selected_weeks_2019_comparison.pdf") as bundle:
        for index, (start, end) in enumerate(WEEKS):
            w = weekly[index]
            means = w["sums"] / 7.0
            valid = np.isfinite(means).all(axis=0)
            spatial = {}
            for label, field in (("old", means[0]), ("new", means[1])):
                a, b = field[valid], means[2][valid]
                spatial[label] = {"weekly_mean_mae": float(np.abs(a - b).mean()),
                                  "weekly_mean_rmse": float(np.sqrt(((a - b) ** 2).mean())),
                                  "weekly_mean_pattern_correlation": float(np.corrcoef(a, b)[0, 1]),
                                  "weekly_mean_max": float(a.max())}
            spatial["reference_weekly_mean_max"] = float(means[2][valid].max())
            name = f"{start:%Y_%m_%d}_{end:%d}"
            report["weeks"][name] = {"daily": {k: w[k].result() for k in ("old", "new")}, "weekly_mean": spatial}
            plot_week([means[0], means[1], means[2]],
                      ["Previous cascade (adapter Stage 2)", "New rainfall-only Stage 2", "Daymet reference"],
                      lat, lon, start, end, lines, args.output_dir / f"prcp_{name}_comparison", bundle)
    (args.output_dir / "comparison_metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    def row(label, m):
        return (f"{label:24s} {m['mae']:7.4f} {m['rmse']:7.4f} {m['bias']:8.4f} {m['wet_mae_ge1mm']:7.4f} "
                f"{m['heavy_mae_ge10mm']:7.4f} {m['detail_std_ratio']:7.3f} {m['detail_correlation']:7.3f} "
                f"{m['edge_sharpness_ratio']:6.3f}")
    print(f"{'2019 daily':24s} {'MAE':>7s} {'RMSE':>7s} {'bias':>8s} {'wetMAE':>7s} {'hvyMAE':>7s} {'det.std':>7s} {'det.cor':>7s} {'edge':>6s}")
    for k, m in report["annual_daily"].items():
        print(row(k, m))
    for name, week in report["weeks"].items():
        print(f"-- week {name}")
        for k in ("old", "new"):
            print(row(k, week["daily"][k]) + f"  | weekly-mean MAE {week['weekly_mean'][k]['weekly_mean_mae']:.3f}"
                  f" r {week['weekly_mean'][k]['weekly_mean_pattern_correlation']:.3f}")


if __name__ == "__main__":
    main()
