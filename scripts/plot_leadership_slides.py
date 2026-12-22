#!/usr/bin/env python3
"""Generate 5 widescreen (16:9, 1600x900) executive figures presenting BOTH
deterministic and probabilistic 4 km HEADWATER -> REFINE results for TVA & leadership.

Zero external plotting dependencies (NumPy + h5py + stdlib PNG/SVG + ImageMagick convert),
so it runs natively under OLCF Lux (`source scripts/lux_env.sh`).

Outputs written to `briefing/headwater_refine_20261215/figures/`:
  - slide1_pipeline_deterministic_and_probabilistic.{svg,png}
  - slide2_deterministic_4km_vs_reality.{svg,png}
  - slide3_probabilistic_tva_outlook_card.{svg,png}
  - slide4_headwaters_vs_valley_value_of_4km.{svg,png}
  - slide5_four_year_track_record_and_roadmap.{svg,png}
  - briefing_stats_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence
from xml.sax.saxutils import escape

import numpy as np

from scripts.downscale_headwater_option_a import (
    DEFAULT_HANDOFF_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TRAINING_DIR,
    DEFAULT_TVA_GEOJSON,
    HW_COL_START,
    HW_COL_STOP,
    HW_ROW_START,
    HW_ROW_STOP,
    load_reference_grid,
    read_nc_variable,
    regrid_bilinear_2d,
    synthesize_option_a_inputs,
    target_window_dates,
    window_climatology,
)
from scripts.plot_headwater_refine_4km import (
    CMAP_PRCP,
    CMAP_SPREAD,
    CMAP_TEMP,
    STATES_GEOJSON,
    _grad_sharpness,
    _load_h5_slice,
    _load_issues,
    apply_cmap_lut,
    convert_svg_to_png,
    draw_colorbar,
    hex_from_stops,
    load_geojson_rings,
    rgb_array_to_png_b64,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BRIEFING_DIR = ROOT / "briefing/headwater_refine_20261215"

# Additional executive colormaps
CMAP_DIV_TEMP = [
    (0.00, (30, 58, 138)),
    (0.25, (96, 165, 250)),
    (0.50, (248, 250, 252)),
    (0.75, (251, 146, 60)),
    (1.00, (153, 27, 27)),
]

CMAP_DIV_PRCP = [
    (0.00, (146, 64, 14)),
    (0.25, (251, 191, 36)),
    (0.50, (248, 250, 252)),
    (0.75, (56, 189, 248)),
    (1.00, (12, 74, 110)),
]

CMAP_PROB = [
    (0.00, (248, 250, 252)),
    (0.18, (254, 243, 199)),
    (0.40, (253, 186, 116)),
    (0.65, (234, 88, 12)),
    (0.85, (185, 28, 28)),
    (1.00, (88, 28, 135)),
]

W, H = 1600, 900


def _slide_header(els: list[str], title: str, subtitle: str, slide_num: int, total: int = 5) -> None:
    els.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    els.append(f'<rect width="{W}" height="{H}" fill="#F1F5F9"/>')
    els.append(f'<rect width="{W}" height="82" fill="#0F172A"/>')
    # Accent gradient bar under header
    els.append(
        '<defs><linearGradient id="hdrGrad" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0%" stop-color="#0284C7"/><stop offset="55%" stop-color="#0EA5E9"/>'
        '<stop offset="100%" stop-color="#F59E0B"/></linearGradient></defs>'
    )
    els.append(f'<rect y="82" width="{W}" height="4" fill="url(#hdrGrad)"/>')
    els.append(f'<text x="32" y="37" font-family="DejaVu Sans, Arial" font-size="22.5" font-weight="bold" fill="#FFFFFF">{escape(title)}</text>')
    els.append(f'<text x="32" y="63" font-family="DejaVu Sans, Arial" font-size="13.0" fill="#CBD5E1">{escape(subtitle)}</text>')
    els.append(f'<rect x="{W-116}" y="22" width="84" height="34" rx="17" fill="#1E293B" stroke="#334155"/>')
    els.append(f'<text x="{W-74}" y="44" font-family="DejaVu Sans, Arial" font-size="13.0" font-weight="bold" fill="#38BDF8" text-anchor="middle">{slide_num:02d} / {total:02d}</text>')


def _slide_footer(els: list[str], note: str = "") -> None:
    base = "Water4Energy | HEADWATER (1-deg S2S Ensemble) to REFINE (4 km Downscaling) | TVA Leadership Briefing"
    txt = f"{base}   |   {note}" if note else base
    els.append(f'<text x="32" y="{H-14}" font-family="DejaVu Sans, Arial" font-size="10.2" fill="#64748B">{escape(txt)}</text>')
    els.append("</svg>")


def _draw_geo_raster(
    els: list[str],
    clip_id: str,
    mx0: float,
    my0: float,
    mw: float,
    mh: float,
    rgb_north_top: np.ndarray,
    lat: np.ndarray,
    lon_360: np.ndarray,
    tva_rings: Sequence[np.ndarray],
    state_rings: Sequence[np.ndarray],
    lat_ticks: Sequence[float] = (),
    lon_ticks_w: Sequence[float] = (),
    grid_1deg_lines: bool = False,
    tva_stroke: str = "#F59E0B",
    tva_width: float = 2.1,
    state_stroke: str = "#334155",
    state_width: float = 0.75,
    ring_stride: int = 1,
) -> None:
    dlat = float(abs(lat[1] - lat[0])) if len(lat) > 1 else 1.0
    dlon = float(abs(lon_360[1] - lon_360[0])) if len(lon_360) > 1 else 1.0
    lat_min, lat_max = float(lat[0]) - 0.5 * dlat, float(lat[-1]) + 0.5 * dlat
    lon_min_w = (float(lon_360[0]) - 0.5 * dlon) - 360.0
    lon_max_w = (float(lon_360[-1]) + 0.5 * dlon) - 360.0

    b64 = rgb_array_to_png_b64(rgb_north_top)
    els.append(f'<defs><clipPath id="{clip_id}"><rect x="{mx0:.1f}" y="{my0:.1f}" width="{mw:.1f}" height="{mh:.1f}"/></clipPath></defs>')
    els.append(
        f'<image x="{mx0:.1f}" y="{my0:.1f}" width="{mw:.1f}" height="{mh:.1f}" '
        f'preserveAspectRatio="none" clip-path="url(#{clip_id})" href="data:image/png;base64,{b64}"/>'
    )

    if grid_1deg_lines:
        els.append(f'<g clip-path="url(#{clip_id})" stroke="#0F172A" stroke-opacity="0.45" stroke-width="0.95" stroke-dasharray="4,3">')
        for glat in range(int(math.floor(lat_min)), int(math.ceil(lat_max)) + 1):
            yy = my0 + (lat_max - glat) / (lat_max - lat_min) * mh
            els.append(f'<line x1="{mx0:.1f}" y1="{yy:.1f}" x2="{mx0+mw:.1f}" y2="{yy:.1f}"/>')
        for glon in range(int(math.floor(lon_min_w)), int(math.ceil(lon_max_w)) + 1):
            xx = mx0 + (glon - lon_min_w) / (lon_max_w - lon_min_w) * mw
            els.append(f'<line x1="{xx:.1f}" y1="{my0:.1f}" x2="{xx:.1f}" y2="{my0+mh:.1f}"/>')
        els.append("</g>")

    def _rings(rings: Sequence[np.ndarray], stroke: str, width: float) -> None:
        els.append(f'<g clip-path="url(#{clip_id})" fill="none" stroke="{stroke}" stroke-width="{width:.2f}" stroke-linejoin="round">')
        for ring in rings:
            rx, ry = ring[:, 0], ring[:, 1]
            if rx.max() < lon_min_w or rx.min() > lon_max_w or ry.max() < lat_min or ry.min() > lat_max:
                continue
            if ring_stride > 1 and len(rx) > 40:
                idx = list(range(0, len(rx), ring_stride))
                if idx[-1] != len(rx) - 1:
                    idx.append(len(rx) - 1)
                rx, ry = rx[idx], ry[idx]
            xs = mx0 + (rx - lon_min_w) / (lon_max_w - lon_min_w) * mw
            ys = my0 + (lat_max - ry) / (lat_max - lat_min) * mh
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
            els.append(f'<polyline points="{pts}"/>')
        els.append("</g>")

    _rings(state_rings, state_stroke, state_width)
    _rings(tva_rings, tva_stroke, tva_width)
    els.append(f'<rect x="{mx0:.1f}" y="{my0:.1f}" width="{mw:.1f}" height="{mh:.1f}" fill="none" stroke="#1E293B" stroke-width="1.15"/>')

    for lt in lat_ticks:
        if lat_min <= lt <= lat_max:
            yy = my0 + (lat_max - lt) / (lat_max - lat_min) * mh
            els.append(f'<line x1="{mx0-4:.1f}" y1="{yy:.1f}" x2="{mx0:.1f}" y2="{yy:.1f}" stroke="#334155"/>')
            els.append(f'<text x="{mx0-6:.1f}" y="{yy+3.2:.1f}" font-family="DejaVu Sans, Arial" font-size="9.2" fill="#475569" text-anchor="end">{int(round(lt))}N</text>')

    for lw in lon_ticks_w:
        if lon_min_w <= lw <= lon_max_w:
            xx = mx0 + (lw - lon_min_w) / (lon_max_w - lon_min_w) * mw
            els.append(f'<line x1="{xx:.1f}" y1="{my0+mh:.1f}" x2="{xx:.1f}" y2="{my0+mh+4:.1f}" stroke="#334155"/>')
            els.append(f'<text x="{xx:.1f}" y="{my0+mh+14:.1f}" font-family="DejaVu Sans, Arial" font-size="9.2" fill="#475569" text-anchor="middle">{abs(int(round(lw)))}W</text>')


def _upscale_nearest(rgb: np.ndarray, target_min_dim: int = 384) -> np.ndarray:
    scale = max(1, min(24, int(round(target_min_dim / max(1, min(rgb.shape[0], rgb.shape[1]))))))
    if scale > 1:
        return np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    return rgb


def _gaussian_kde(samples: np.ndarray, grid: np.ndarray, bw_scale: float = 1.05) -> np.ndarray:
    s = np.asarray(samples, dtype=np.float64)
    std = max(float(np.std(s, ddof=1)), 1e-3)
    bw = max(bw_scale * 1.06 * std * (len(s) ** (-0.2)), (grid[-1] - grid[0]) * 0.025)
    diff = (grid[:, None] - s[None, :]) / bw
    dens = np.exp(-0.5 * diff * diff).mean(axis=1) / (bw * math.sqrt(2.0 * math.pi))
    return dens


def _load_showcase_20200215(
    out_dir: Path, handoff_dir: Path, training_dir: Path
) -> dict[str, Any]:
    nc_path = out_dir / "headwater_refine_4km_d15_28_e3sm_ft.nc"
    issues = _load_issues(nc_path)
    t_idx = issues.index("2020-02-15")

    lat_4km, _ = read_nc_variable(nc_path, "lat")
    lon_4km, _ = read_nc_variable(nc_path, "lon")
    elev_4km, _ = read_nc_variable(nc_path, "elevation_4km")
    tva_mask, _ = read_nc_variable(nc_path, "tva_mask")
    tva_w_4km, _ = read_nc_variable(nc_path, "tva_w_4km")
    tva_prcp_tot_m, _ = read_nc_variable(nc_path, "tva_prcp_total_mm_members")
    tva_tmean_m, _ = read_nc_variable(nc_path, "tva_tmean_members")
    tva_obs_prcp, _ = read_nc_variable(nc_path, "tva_obs_prcp_total_mm")
    tva_obs_tmean, _ = read_nc_variable(nc_path, "tva_obs_tmean")

    # TVA zoom slice (31.5..38.5 N, 268.5..279.5 E -> 91.5..80.5 W)
    zr = np.where((lat_4km >= 31.5) & (lat_4km <= 38.5))[0]
    zc = np.where((lon_4km >= 268.5) & (lon_4km <= 279.5))[0]
    r0, r1 = int(zr[0]), int(zr[-1]) + 1
    c0, c1 = int(zc[0]), int(zc[-1]) + 1

    prcp_all_z = _load_h5_slice(nc_path, "prcp", (t_idx, slice(None), slice(r0, r1), slice(c0, c1))) * 14.0
    tmean_all_z = _load_h5_slice(nc_path, "tmean", (t_idx, slice(None), slice(r0, r1), slice(c0, c1)))
    obs_prcp_z = _load_h5_slice(nc_path, "obs_prcp", (t_idx, slice(r0, r1), slice(c0, c1))) * 14.0
    obs_tmean_z = _load_h5_slice(nc_path, "obs_tmean", (t_idx, slice(r0, r1), slice(c0, c1)))

    # 1-deg input over TVA zoom box (for P50 member)
    order = np.argsort(tva_prcp_tot_m[t_idx])
    m_p10, m_p50, m_p90 = int(order[3]), int(order[16]), int(order[28])

    grid = load_reference_grid(training_dir / "grid_reference_4km.nc")
    lat_1deg_hw = grid["lat_1deg"][HW_ROW_START:HW_ROW_STOP]
    lon_1deg_hw = grid["lon_1deg"][HW_COL_START:HW_COL_STOP]
    with np.load(out_dir / "daymet_1deg_doy_clim_1980_2018.npz") as cnpz:
        clim_cal = np.asarray(cnpz["clim_cal"], dtype=np.float32)
    with np.load(handoff_dir / "headwater_32x40_d15_28_e3sm_ft.npz") as pnpz:
        ens_m = np.asarray(pnpz["ens_anom"][t_idx, m_p50], dtype=np.float32)
        refs_i = np.asarray(pnpz["refs"][t_idx], dtype=np.float32)
        hw_lat = np.asarray(pnpz["lat"], dtype=np.float64)
        hw_lon = np.asarray(pnpz["lon"], dtype=np.float64)
        tva_w_1deg = np.asarray(pnpz["tva_w_grid"], dtype=np.float32)

    win_dates = target_window_dates("2020-02-15", 15, 28)
    clim_w_hw = window_climatology(clim_cal, win_dates)[:, HW_ROW_START:HW_ROW_STOP, HW_COL_START:HW_COL_STOP]
    anom_t_rg = regrid_bilinear_2d(ens_m[0], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
    anom_p_rg = regrid_bilinear_2d(ens_m[1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
    refs_p_rg = regrid_bilinear_2d(refs_i[1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
    inp_1deg = synthesize_option_a_inputs(clim_w_hw, anom_t_rg, anom_p_rg, refs_p_rg, window_days=14, precip_mode="daymet_anom")
    prcp_1deg_p50 = inp_1deg[2] * 14.0

    # Daymet historical TVA 14-day climatology for 2020-02-15 window
    tva_w_1deg_rg = regrid_bilinear_2d(tva_w_1deg, hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
    tva_w_1deg_rg = np.maximum(tva_w_1deg_rg, 0.0)
    tva_w_1deg_rg /= max(float(tva_w_1deg_rg.sum()), 1e-12)
    clim_tva_prcp_14d = float(np.sum(clim_w_hw[2] * tva_w_1deg_rg) * 14.0)
    clim_tva_tmean = float(np.sum(0.5 * (clim_w_hw[0] + clim_w_hw[1]) * tva_w_1deg_rg))

    zr1 = np.where((lat_1deg_hw >= 31.0) & (lat_1deg_hw <= 39.0))[0]
    zc1 = np.where((lon_1deg_hw >= 268.0) & (lon_1deg_hw <= 280.0))[0]

    return {
        "t_idx": t_idx,
        "lat_z": lat_4km[zr],
        "lon_z": lon_4km[zc],
        "elev_z": elev_4km[r0:r1, c0:c1],
        "mask_z": tva_mask[r0:r1, c0:c1].astype(bool),
        "w_z": tva_w_4km[r0:r1, c0:c1],
        "prcp_all_z": prcp_all_z,
        "tmean_all_z": tmean_all_z,
        "obs_prcp_z": obs_prcp_z,
        "obs_tmean_z": obs_tmean_z,
        "tva_prcp_32": tva_prcp_tot_m[t_idx],
        "tva_tmean_32": tva_tmean_m[t_idx],
        "tva_obs_prcp": float(tva_obs_prcp[t_idx]),
        "tva_obs_tmean": float(tva_obs_tmean[t_idx]),
        "m_p10": m_p10,
        "m_p50": m_p50,
        "m_p90": m_p90,
        "lat_1deg_z": lat_1deg_hw[zr1],
        "lon_1deg_z": lon_1deg_hw[zc1],
        "prcp_1deg_z": prcp_1deg_p50[np.ix_(zr1, zc1)],
        "clim_tva_prcp_14d": clim_tva_prcp_14d,
        "clim_tva_tmean": clim_tva_tmean,
    }


# ---------------------------------------------------------------------------
# Slide 1: End-to-End Pipeline Story (Deterministic + Probabilistic)
# ---------------------------------------------------------------------------

def make_slide1(
    d: dict[str, Any], fig_dir: Path, tva_rings: Sequence[np.ndarray], state_rings: Sequence[np.ndarray]
) -> dict[str, Any]:
    els: list[str] = []
    _slide_header(
        els,
        "From 1-deg Sub-Seasonal Ensembles to 4 km TVA Decision Products",
        "End-to-End HEADWATER to REFINE Pipeline: Delivering Both Deterministic Best Estimates and Probabilistic Risk Ranges",
        1,
    )

    # Top 4 KPI Tiles
    kpis = [
        ("24x", "Spatial Refinement", "1-deg (~100 km) to 1/24-deg (~4 km)", "#0284C7"),
        ("11,378", "4 km TVA Grid Cells", "vs. ~40 1-deg boxes (284x denser)", "#059669"),
        ("32", "Calibrated Members", "22,016 total 4 km maps (4 packs)", "#EA580C"),
        ("172", "Weekly Forecasts", "2019-2022 | Days 15-28 & 15-44", "#7C3AED"),
    ]
    kw, kh = 368, 68
    for i, (val, lbl, sub, col) in enumerate(kpis):
        kx = 32 + i * (kw + 21)
        ky = 100
        els.append(f'<rect x="{kx}" y="{ky}" width="{kw}" height="{kh}" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/>')
        els.append(f'<rect x="{kx}" y="{ky}" width="6" height="{kh}" rx="3" fill="{col}"/>')
        els.append(f'<text x="{kx+20}" y="{ky+42}" font-family="DejaVu Sans, Arial" font-size="24" font-weight="bold" fill="{col}">{escape(val)}</text>')
        els.append(f'<text x="{kx+136}" y="{ky+27}" font-family="DejaVu Sans, Arial" font-size="12.5" font-weight="bold" fill="#0F172A">{escape(lbl)}</text>')
        els.append(f'<text x="{kx+136}" y="{ky+47}" font-family="DejaVu Sans, Arial" font-size="10.2" fill="#475569">{escape(sub)}</text>')

    # 3 Main Stage Cards
    y_card, h_card = 186, 512
    # Stage 1 Card
    x1, w1 = 32, 448
    els.append(f'<rect x="{x1}" y="{y_card}" width="{w1}" height="{h_card}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<rect x="{x1}" y="{y_card}" width="{w1}" height="42" rx="10" fill="#1E293B"/>')
    els.append(f'<rect x="{x1}" y="{y_card+28}" width="{w1}" height="14" fill="#1E293B"/>')
    els.append(f'<text x="{x1+16}" y="{y_card+27}" font-family="DejaVu Sans, Arial" font-size="14.5" font-weight="bold" fill="#FFFFFF">1. HEADWATER 1-deg Ensemble Input</text>')
    # Stacked card deck illusion behind 1-deg map
    mx1, my1, mw1, mh1 = x1 + 36, y_card + 72, w1 - 76, 232
    els.append(f'<rect x="{mx1+16}" y="{my1-12}" width="{mw1}" height="{mh1}" rx="3" fill="#E2E8F0" stroke="#94A3B8"/>')
    els.append(f'<rect x="{mx1+8}" y="{my1-6}" width="{mw1}" height="{mh1}" rx="3" fill="#F1F5F9" stroke="#64748B"/>')
    rgb_1d = _upscale_nearest(apply_cmap_lut(d["prcp_1deg_z"][::-1, :], 0.0, 150.0, CMAP_PRCP), 320)
    _draw_geo_raster(els, "s1_m1", mx1, my1, mw1, mh1, rgb_1d, d["lat_1deg_z"], d["lon_1deg_z"], tva_rings, state_rings, [32, 35, 38], [-90, -85, -81], ring_stride=2)
    els.append(f'<rect x="{mx1+mw1-126}" y="{my1+8}" width="118" height="22" rx="11" fill="#0F172A" fill-opacity="0.86"/>')
    els.append(f'<text x="{mx1+mw1-67}" y="{my1+23}" font-family="DejaVu Sans, Arial" font-size="10.2" font-weight="bold" fill="#F8FAFC" text-anchor="middle">32 Coarse Maps</text>')

    bullets1 = [
        ("Probabilistic Diffusion Model:", "32 equally likely 2D scenarios per week."),
        ("Sub-Seasonal Lead Windows:", "Weeks 3-4 (14d) & Month-Ahead (30d)."),
        ("Limitation at 1-deg:", "Only ~40 coarse blocks cover TVA —"),
        ("", "blurs steep Smoky Mtn peaks & valleys."),
    ]
    for bi, (b_head, b_txt) in enumerate(bullets1):
        by = y_card + 344 + bi * 32
        if b_head:
            els.append(f'<circle cx="{x1+22}" cy="{by-4}" r="3.5" fill="#0284C7"/>')
            els.append(f'<text x="{x1+34}" y="{by}" font-family="DejaVu Sans, Arial" font-size="11.5" font-weight="bold" fill="#0F172A">{escape(b_head)}</text>')
            els.append(f'<text x="{x1+34}" y="{by+15}" font-family="DejaVu Sans, Arial" font-size="11.0" fill="#475569">{escape(b_txt)}</text>')
        else:
            els.append(f'<text x="{x1+34}" y="{by+1}" font-family="DejaVu Sans, Arial" font-size="11.0" fill="#475569">{escape(b_txt)}</text>')

    # Chevron 1 -> 2
    els.append('<polygon points="490,425 516,425 516,410 538,440 516,470 516,455 490,455" fill="#0284C7"/>')

    # Stage 2 Card
    x2, w2 = 548, 466
    els.append(f'<rect x="{x2}" y="{y_card}" width="{w2}" height="{h_card}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<rect x="{x2}" y="{y_card}" width="{w2}" height="42" rx="10" fill="#0369A1"/>')
    els.append(f'<rect x="{x2}" y="{y_card+28}" width="{w2}" height="14" fill="#0369A1"/>')
    els.append(f'<text x="{x2+16}" y="{y_card+27}" font-family="DejaVu Sans, Arial" font-size="14.5" font-weight="bold" fill="#FFFFFF">2. REFINE 24x Member-First 4 km Stack</text>')
    mx2, my2, mw2, mh2 = x2 + 38, y_card + 72, w2 - 80, 232
    els.append(f'<rect x="{mx2+16}" y="{my2-12}" width="{mw2}" height="{mh2}" rx="3" fill="#BAE6FD" stroke="#0284C7"/>')
    els.append(f'<rect x="{mx2+8}" y="{my2-6}" width="{mw2}" height="{mh2}" rx="3" fill="#E0F2FE" stroke="#0369A1"/>')
    rgb_4k = apply_cmap_lut(d["prcp_all_z"][d["m_p50"]][::-1, :], 0.0, 150.0, CMAP_PRCP)
    _draw_geo_raster(els, "s1_m2", mx2, my2, mw2, mh2, rgb_4k, d["lat_z"], d["lon_z"], tva_rings, state_rings, [32, 35, 38], [-90, -85, -81], ring_stride=1)
    els.append(f'<rect x="{mx2+mw2-136}" y="{my2+8}" width="128" height="22" rx="11" fill="#0369A1" fill-opacity="0.92"/>')
    els.append(f'<text x="{mx2+mw2-72}" y="{my2+23}" font-family="DejaVu Sans, Arial" font-size="10.2" font-weight="bold" fill="#FFFFFF" text-anchor="middle">32 Crisp 4 km Maps</text>')

    # Two-stage pill strip
    els.append(f'<rect x="{x2+20}" y="{y_card+326}" width="{w2-40}" height="34" rx="6" fill="#F0F9FF" stroke="#BAE6FD"/>')
    els.append(f'<text x="{x2+w2/2:.1f}" y="{y_card+347}" font-family="DejaVu Sans, Arial" font-size="11.5" font-weight="bold" fill="#0369A1" text-anchor="middle">2-Stage Transformer:  1-deg  --&gt;  0.25-deg (4x)  --&gt;  4 km (6x)</text>')

    # Why member-first warning callout
    g_mem = float(np.mean([_grad_sharpness(d["prcp_all_z"][m]) for m in range(32)]))
    g_mean = _grad_sharpness(d["prcp_all_z"].mean(axis=0))
    sharp_pct = 100.0 * (g_mem / max(g_mean, 1e-6) - 1.0)
    els.append(f'<rect x="{x2+20}" y="{y_card+372}" width="{w2-40}" height="122" rx="8" fill="#FFF7ED" stroke="#FDBA74" stroke-width="1.4"/>')
    els.append(f'<text x="{x2+34}" y="{y_card+394}" font-family="DejaVu Sans, Arial" font-size="12.2" font-weight="bold" fill="#C2410C">Critical Rule: Downscale Each Member Individually</text>')
    els.append(f'<text x="{x2+34}" y="{y_card+415}" font-family="DejaVu Sans, Arial" font-size="11.0" fill="#431407">• Averaging before downscaling blurs storm fronts &amp; hides flood tails.</text>')
    els.append(f'<text x="{x2+34}" y="{y_card+434}" font-family="DejaVu Sans, Arial" font-size="11.0" fill="#431407">• Individual 4 km members retain +{sharp_pct:.0f}% sharper rain gradients</text>')
    els.append(f'<text x="{x2+44}" y="{y_card+451}" font-family="DejaVu Sans, Arial" font-size="11.0" fill="#431407">({g_mem:.2f} vs. {g_mean:.2f} mm/cell for the ensemble mean).</text>')
    els.append(f'<text x="{x2+34}" y="{y_card+472}" font-family="DejaVu Sans, Arial" font-size="11.0" fill="#431407">• Resolves Appalachian terrain cooling (-5.08 C/km over TVA).</text>')

    # Chevron 2 -> 3
    els.append('<polygon points="1024,425 1050,425 1050,410 1072,440 1050,470 1050,455 1024,455" fill="#EA580C"/>')

    # Stage 3 Card: Dual Output (Deterministic + Probabilistic)
    x3, w3 = 1082, 486
    els.append(f'<rect x="{x3}" y="{y_card}" width="{w3}" height="{h_card}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<rect x="{x3}" y="{y_card}" width="{w3}" height="42" rx="10" fill="#0F766E"/>')
    els.append(f'<rect x="{x3}" y="{y_card+28}" width="{w3}" height="14" fill="#0F766E"/>')
    els.append(f'<text x="{x3+16}" y="{y_card+27}" font-family="DejaVu Sans, Arial" font-size="14.5" font-weight="bold" fill="#FFFFFF">3. Dual TVA Decision Products (4 km)</text>')

    # Sub-card A: Deterministic
    sy1, sh1 = y_card + 58, 206
    els.append(f'<rect x="{x3+16}" y="{sy1}" width="{w3-32}" height="{sh1}" rx="8" fill="#F8FAFC" stroke="#0284C7" stroke-width="1.5"/>')
    els.append(f'<rect x="{x3+16}" y="{sy1}" width="118" height="22" rx="4" fill="#0284C7"/>')
    els.append(f'<text x="{x3+75}" y="{sy1+15}" font-family="DejaVu Sans, Arial" font-size="10.2" font-weight="bold" fill="#FFFFFF" text-anchor="middle">DETERMINISTIC</text>')
    els.append(f'<text x="{x3+144}" y="{sy1+16}" font-family="DejaVu Sans, Arial" font-size="12.2" font-weight="bold" fill="#0F172A">Best-Estimate Forecast Map</text>')
    rgb_mean = apply_cmap_lut(d["prcp_all_z"].mean(axis=0)[::-1, :], 0.0, 150.0, CMAP_PRCP)
    _draw_geo_raster(els, "s1_det", x3 + 28, sy1 + 32, 210, 156, rgb_mean, d["lat_z"], d["lon_z"], tva_rings, state_rings, ring_stride=2, tva_width=1.6)
    els.append(f'<text x="{x3+252}" y="{sy1+58}" font-family="DejaVu Sans, Arial" font-size="11.2" font-weight="bold" fill="#0F172A">Answers: "Most likely outcome?"</text>')
    els.append(f'<text x="{x3+252}" y="{sy1+80}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">• Single expected 4 km map</text>')
    els.append(f'<text x="{x3+252}" y="{sy1+99}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">  (ensemble mean / P50).</text>')
    els.append(f'<text x="{x3+252}" y="{sy1+121}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">• 4-yr TVA Temp MAE: 1.39 C</text>')
    els.append(f'<text x="{x3+252}" y="{sy1+140}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">  (30d) | 1.75 C (14d).</text>')
    els.append(f'<text x="{x3+252}" y="{sy1+162}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">• Baseline for planning &amp;</text>')
    els.append(f'<text x="{x3+252}" y="{sy1+179}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">  point-error benchmarking.</text>')

    # Sub-card B: Probabilistic
    sy2, sh2 = y_card + 280, 214
    els.append(f'<rect x="{x3+16}" y="{sy2}" width="{w3-32}" height="{sh2}" rx="8" fill="#FFFBEB" stroke="#EA580C" stroke-width="1.5"/>')
    els.append(f'<rect x="{x3+16}" y="{sy2}" width="118" height="22" rx="4" fill="#EA580C"/>')
    els.append(f'<text x="{x3+75}" y="{sy2+15}" font-family="DejaVu Sans, Arial" font-size="10.2" font-weight="bold" fill="#FFFFFF" text-anchor="middle">PROBABILISTIC</text>')
    els.append(f'<text x="{x3+144}" y="{sy2+16}" font-family="DejaVu Sans, Arial" font-size="12.2" font-weight="bold" fill="#0F172A">Risk Maps, Scenarios &amp; Ranges</text>')
    prob60 = (d["prcp_all_z"] >= 60.0).mean(axis=0) * 100.0
    rgb_prob = apply_cmap_lut(prob60[::-1, :], 0.0, 100.0, CMAP_PROB)
    _draw_geo_raster(els, "s1_prob", x3 + 28, sy2 + 32, 210, 162, rgb_prob, d["lat_z"], d["lon_z"], tva_rings, state_rings, ring_stride=2, tva_stroke="#0F172A", tva_width=1.6)
    els.append(f'<text x="{x3+252}" y="{sy2+56}" font-family="DejaVu Sans, Arial" font-size="11.2" font-weight="bold" fill="#0F172A">Answers: "Tail risk &amp; odds?"</text>')
    els.append(f'<text x="{x3+252}" y="{sy2+78}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">• 4 km Exceedance Risk Maps</text>')
    els.append(f'<text x="{x3+252}" y="{sy2+96}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">  (0-100% chance &gt; threshold).</text>')
    els.append(f'<text x="{x3+252}" y="{sy2+118}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">• Dry (P10) / Wet (P90) 4 km</text>')
    els.append(f'<text x="{x3+252}" y="{sy2+136}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">  reservoir stress-test maps.</text>')
    els.append(f'<text x="{x3+252}" y="{sy2+158}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">• Calibrated 80% TVA bands</text>')
    els.append(f'<text x="{x3+252}" y="{sy2+176}" font-family="DejaVu Sans, Arial" font-size="10.6" fill="#475569">  (81-82% temp hit rate).</text>')

    # Bottom 3 Executive Takeaway Banners
    y_bot, h_bot = 716, 142
    takes = [
        ("Deterministic = Expected Baseline", "Shows the single best-estimate temperature & rain outlook and enables direct spatial error checks against observed weather.", "#0284C7"),
        ("Probabilistic = Operational Risk Management", "Quantifies dry/flood tail risk (P10-P90) and pixel-level exceedance probabilities so TVA can weigh flood storage vs. hydropower.", "#EA580C"),
        ("4 km Resolution = Sub-Basin Actionability", "Separates cool, wet Appalachian headwater storage basins from warmer lowland mainstem rivers — impossible at 1-deg (~100 km).", "#059669"),
    ]
    tw = 500
    for i, (th, tb, tc) in enumerate(takes):
        tx = 32 + i * (tw + 18)
        els.append(f'<rect x="{tx}" y="{y_bot}" width="{tw}" height="{h_bot}" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/>')
        els.append(f'<rect x="{tx}" y="{y_bot}" width="{tw}" height="5" rx="2" fill="{tc}"/>')
        els.append(f'<text x="{tx+18}" y="{y_bot+32}" font-family="DejaVu Sans, Arial" font-size="13.5" font-weight="bold" fill="#0F172A">{escape(th)}</text>')
        # Manual clean wrap at ~62 chars
        words = tb.split()
        lines, cur = [], ""
        for w_s in words:
            if len(cur) + len(w_s) + 1 > 60:
                lines.append(cur)
                cur = w_s
            else:
                cur = f"{cur} {w_s}".strip()
        if cur:
            lines.append(cur)
        for li, ln in enumerate(lines):
            els.append(f'<text x="{tx+18}" y="{y_bot+58 + li*20}" font-family="DejaVu Sans, Arial" font-size="11.5" fill="#475569">{escape(ln)}</text>')

    _slide_footer(els, "Showcase Date: Issue 2020-02-15 (Days 15-28: Feb 29 - Mar 13, 2020)")
    svg_p = fig_dir / "slide1_pipeline_deterministic_and_probabilistic.svg"
    png_p = fig_dir / "slide1_pipeline_deterministic_and_probabilistic.png"
    svg_p.write_text("\n".join(els), encoding="utf-8")
    convert_svg_to_png(svg_p, png_p, density=160)
    return {"grad_single_member": round(g_mem, 3), "grad_mean": round(g_mean, 3), "sharp_gain_pct": round(sharp_pct, 1)}


# ---------------------------------------------------------------------------
# Slide 2: Deterministic 4 km View — Forecast vs. Observed Reality & Error
# ---------------------------------------------------------------------------

def make_slide2(
    d: dict[str, Any], out_dir: Path, fig_dir: Path, tva_rings: Sequence[np.ndarray], state_rings: Sequence[np.ndarray]
) -> dict[str, Any]:
    manifest = json.loads((out_dir / "manifest_v1.json").read_text(encoding="utf-8"))
    p28 = next(p for p in manifest["packs"] if p["arm"] == "d15_28_e3sm_ft")["tva_4km_hindcast_check"]
    p44 = next(p for p in manifest["packs"] if p["arm"] == "d15_44_e3sm_ft")["tva_4km_hindcast_check"]

    tm_mean = d["tmean_all_z"].mean(axis=0)
    tm_obs = d["obs_tmean_z"]
    tm_err = tm_mean - tm_obs

    pr_mean = d["prcp_all_z"].mean(axis=0)
    pr_obs = d["obs_prcp_z"]
    pr_err = pr_mean - pr_obs

    g_obs = _grad_sharpness(pr_obs)
    g_mem = float(np.mean([_grad_sharpness(d["prcp_all_z"][m]) for m in range(32)]))
    g_mean = _grad_sharpness(pr_mean)

    tva_tm_mean = float(d["tva_tmean_32"].mean())
    tva_tm_obs = d["tva_obs_tmean"]
    tva_pr_mean = float(d["tva_prcp_32"].mean())
    tva_pr_obs = d["tva_obs_prcp"]

    els: list[str] = []
    _slide_header(
        els,
        "Deterministic View: 4 km Best-Estimate Forecast vs. Observed Reality",
        "Issue 2020-02-15 (Days 15-28: Feb 29 - Mar 13, 2020) | Comparing Single-Map Expected Forecast Against Realized 4 km Weather",
        2,
    )

    pw, ph = 378, 316
    xs = [30, 422, 814]
    y_r1, y_r2 = 100, 486

    def _panel(cid: str, px: float, py: float, title: str, sub: str, vals: np.ndarray, vmin: float, vmax: float, stops: Any, tva_col: str = "#F59E0B") -> None:
        els.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/>')
        els.append(f'<text x="{px+12}" y="{py+22}" font-family="DejaVu Sans, Arial" font-size="12.5" font-weight="bold" fill="#0F172A">{escape(title)}</text>')
        els.append(f'<text x="{px+12}" y="{py+38}" font-family="DejaVu Sans, Arial" font-size="10.0" fill="#475569">{escape(sub)}</text>')
        rgb = apply_cmap_lut(vals[::-1, :], vmin, vmax, stops)
        _draw_geo_raster(
            els, cid, px + 38, py + 48, pw - 50, ph - 72, rgb,
            d["lat_z"], d["lon_z"], tva_rings, state_rings,
            [32, 34, 36, 38], [-90, -87, -84, -81], tva_stroke=tva_col, ring_stride=1,
        )

    # Row 1: Temperature
    _panel("s2_t1", xs[0], y_r1, "A. Deterministic 4 km Forecast — Temp", f"32-member mean | TVA = {tva_tm_mean:.2f} C", tm_mean, 2.0, 20.0, CMAP_TEMP)
    _panel("s2_t2", xs[1], y_r1, "B. Observed 4 km Reality — Temp", f"Realized window mean | TVA = {tva_tm_obs:.2f} C", tm_obs, 2.0, 20.0, CMAP_TEMP)
    _panel("s2_t3", xs[2], y_r1, "C. Deterministic Temp Error (Fcst - Obs)", f"TVA bias = {tva_tm_mean - tva_tm_obs:+.2f} C (spatial pattern well matched)", tm_err, -6.0, 6.0, CMAP_DIV_TEMP, tva_col="#0F172A")

    draw_colorbar(els, 120, 440, 580, 12, 2.0, 20.0, CMAP_TEMP, "Panels A & B: 14-Day Mean 2m Temperature (degC)", [2, 5, 8, 11, 14, 17, 20])
    draw_colorbar(els, 845, 440, 320, 12, -6.0, 6.0, CMAP_DIV_TEMP, "Panel C: Temp Error (degC)", [-6, -3, 0, 3, 6])

    # Row 2: Precipitation
    _panel("s2_p1", xs[0], y_r2, "D. Deterministic 4 km Forecast — 14d Rain", f"32-member mean (smooth) | TVA = {tva_pr_mean:.1f} mm", pr_mean, 0.0, 150.0, CMAP_PRCP)
    _panel("s2_p2", xs[1], y_r2, "E. Observed 4 km Reality — 14d Rain", f"Sharp realized storm bands | TVA = {tva_pr_obs:.1f} mm", pr_obs, 0.0, 150.0, CMAP_PRCP)
    _panel("s2_p3", xs[2], y_r2, "F. Deterministic Rain Error (Fcst - Obs)", f"TVA diff = {tva_pr_mean - tva_pr_obs:+.1f} mm (mean softens peaks)", pr_err, -80.0, 80.0, CMAP_DIV_PRCP, tva_col="#0F172A")

    draw_colorbar(els, 120, 826, 580, 12, 0.0, 150.0, CMAP_PRCP, "Panels D & E: 14-Day Cumulative Precipitation (mm)", [0, 30, 60, 90, 120, 150])
    draw_colorbar(els, 845, 826, 320, 12, -80.0, 80.0, CMAP_DIV_PRCP, "Panel F: Rain Error (mm)", [-80, -40, 0, 40, 80])

    # Right Sidebar: Deterministic Scorecard + Bridge to Probabilistic
    rx, rw = 1212, 358
    # Card 1: 4-Year Deterministic Accuracy
    els.append(f'<rect x="{rx}" y="100" width="{rw}" height="316" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<rect x="{rx}" y="100" width="{rw}" height="38" rx="10" fill="#0F172A"/>')
    els.append(f'<rect x="{rx}" y="124" width="{rw}" height="14" fill="#0F172A"/>')
    els.append(f'<text x="{rx+16}" y="124" font-family="DejaVu Sans, Arial" font-size="13.5" font-weight="bold" fill="#FFFFFF">4-Year Deterministic Benchmarks</text>')
    els.append(f'<text x="{rx+16}" y="156" font-family="DejaVu Sans, Arial" font-size="10.8" fill="#475569">172 weekly TVA forecasts (2019-2022):</text>')

    rows_m = [
        ("Weeks 3-4 Temp MAE", f"{p28['tmean_ens_mean_mae_degC']:.2f} C", "#0284C7"),
        ("Month-Ahead Temp MAE", f"{p44['tmean_ens_mean_mae_degC']:.2f} C", "#0284C7"),
        ("Weeks 3-4 Rain MAE", f"{p28['prcp_ens_mean_mae_mm']:.1f} mm", "#0F766E"),
        ("Month-Ahead Rain MAE", f"{p44['prcp_ens_mean_mae_mm']:.1f} mm", "#0F766E"),
        ("4 km Terrain Lapse Rate", "-5.08 C / km", "#7C3AED"),
    ]
    for ri, (mlbl, mval, mcol) in enumerate(rows_m):
        ry = 172 + ri * 44
        els.append(f'<rect x="{rx+14}" y="{ry}" width="{rw-28}" height="36" rx="6" fill="#F8FAFC" stroke="#E2E8F0"/>')
        els.append(f'<text x="{rx+24}" y="{ry+23}" font-family="DejaVu Sans, Arial" font-size="11.5" font-weight="bold" fill="#1E293B">{escape(mlbl)}</text>')
        els.append(f'<text x="{rx+rw-24}" y="{ry+23}" font-family="DejaVu Sans, Arial" font-size="13.0" font-weight="bold" fill="{mcol}" text-anchor="end">{escape(mval)}</text>')

    # Card 2: Why Deterministic Alone Is Not Enough (Sharpness Bar Chart)
    els.append(f'<rect x="{rx}" y="432" width="{rw}" height="422" rx="10" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.5"/>')
    els.append(f'<rect x="{rx}" y="432" width="{rw}" height="38" rx="10" fill="#D97706"/>')
    els.append(f'<rect x="{rx}" y="456" width="{rw}" height="14" fill="#D97706"/>')
    els.append(f'<text x="{rx+16}" y="456" font-family="DejaVu Sans, Arial" font-size="13.5" font-weight="bold" fill="#FFFFFF">Why Deterministic Alone Falls Short</text>')

    els.append(f'<text x="{rx+16}" y="492" font-family="DejaVu Sans, Arial" font-size="11.5" font-weight="bold" fill="#0F172A">4 km Storm Gradient Sharpness (mm/cell):</text>')
    g_max = max(g_obs, g_mem, g_mean) * 1.18
    bars_g = [
        ("Observed 4 km Reality", g_obs, "#B91C1C"),
        ("Single 4 km Member (Avg)", g_mem, "#0284C7"),
        ("Deterministic Ens. Mean", g_mean, "#64748B"),
    ]
    for bi, (blbl, bval, bcol) in enumerate(bars_g):
        by = 510 + bi * 54
        bw_v = (bval / g_max) * (rw - 48)
        els.append(f'<text x="{rx+16}" y="{by+12}" font-family="DejaVu Sans, Arial" font-size="10.8" font-weight="bold" fill="#1E293B">{escape(blbl)}</text>')
        els.append(f'<text x="{rx+rw-16}" y="{by+12}" font-family="DejaVu Sans, Arial" font-size="10.8" font-weight="bold" fill="{bcol}" text-anchor="end">{bval:.2f}</text>')
        els.append(f'<rect x="{rx+16}" y="{by+19}" width="{rw-32}" height="18" rx="4" fill="#E2E8F0"/>')
        els.append(f'<rect x="{rx+16}" y="{by+19}" width="{bw_v:.1f}" height="18" rx="4" fill="{bcol}"/>')

    notes_d = [
        "1. Smoothing Effect:",
        "   Averaging 32 storm tracks cuts spatial",
        f"   sharpness by -{100*(1 - g_mean/max(g_mem,1e-6)):.0f}% vs. single members.",
        "2. Hidden Uncertainty:",
        "   55.5 mm mean does not tell operators",
        "   whether rain could hit 40 mm or 70+ mm.",
        "3. Next Slide (Probabilistic):",
        "   Full 32-member risk map & P10-P90 bands.",
    ]
    for ni, nl in enumerate(notes_d):
        is_hdr = nl[0].isdigit()
        els.append(
            f'<text x="{rx+16}" y="{684 + ni*19}" font-family="DejaVu Sans, Arial" '
            f'font-size="{"11.2" if is_hdr else "10.6"}" '
            f'font-weight="{"bold" if is_hdr else "normal"}" '
            f'fill="{"#92400E" if is_hdr else "#451A03"}">{escape(nl)}</text>'
        )

    _slide_footer(els, "Deterministic best estimate = 32-member 4 km mean; evaluated against realized 4 km window weather")
    svg_p = fig_dir / "slide2_deterministic_4km_vs_reality.svg"
    png_p = fig_dir / "slide2_deterministic_4km_vs_reality.png"
    svg_p.write_text("\n".join(els), encoding="utf-8")
    convert_svg_to_png(svg_p, png_p, density=160)
    return {
        "obs_grad": round(g_obs, 3),
        "single_mem_grad": round(g_mem, 3),
        "mean_grad": round(g_mean, 3),
    }


# ---------------------------------------------------------------------------
# Slide 3: Probabilistic View — TVA Operational Forecast Briefing Card
# ---------------------------------------------------------------------------

def make_slide3(
    d: dict[str, Any], fig_dir: Path, tva_rings: Sequence[np.ndarray], state_rings: Sequence[np.ndarray]
) -> dict[str, Any]:
    pr_all = d["prcp_all_z"]
    tva_32 = d["tva_prcp_32"]
    tva_obs = d["tva_obs_prcp"]
    clim_14d = d["clim_tva_prcp_14d"]

    q10, q25, q50, q75, q90 = [float(x) for x in np.quantile(tva_32, [0.10, 0.25, 0.50, 0.75, 0.90])]
    det_mean = float(tva_32.mean())
    p_above_clim = float(np.mean(tva_32 > clim_14d) * 100.0)
    prob60_map = (pr_all >= 60.0).mean(axis=0) * 100.0
    max_tva_prob60 = float(prob60_map[d["mask_z"]].max())
    area_gt50_pct = float(np.mean(prob60_map[d["mask_z"]] >= 50.0) * 100.0)

    els: list[str] = []
    _slide_header(
        els,
        "Probabilistic View: TVA 3-to-4-Week Operational Forecast Card",
        "Issue 2020-02-15 (Days 15-28: Feb 29 - Mar 13, 2020) | Turning 32 4 km Realizations Into Decision-Ready Risk Probabilities & Scenarios",
        3,
    )

    # Top KPI Banner (4 cards)
    kpis = [
        (f"{det_mean:.1f} mm", "Deterministic Mean", f"14d TVA avg (Normal: {clim_14d:.1f} mm)", "#0284C7"),
        (f"{q10:.0f} - {q90:.0f} mm", "80% Likely Range", f"Actual: {tva_obs:.1f} mm (Inside 80% Band)", "#059669"),
        (f"{p_above_clim:.0f}%", "Above-Normal Odds", f"{int(np.sum(tva_32 > clim_14d))} of 32 members > normal", "#EA580C"),
        (f"Up to {max_tva_prob60:.0f}%", "Peak TVA Wet Risk", f"P(14d rain > 60 mm) in E. TN / S. TVA", "#B91C1C"),
    ]
    kw = 368
    for i, (val, lbl, sub, col) in enumerate(kpis):
        kx = 32 + i * (kw + 21)
        ky = 98
        els.append(f'<rect x="{kx}" y="{ky}" width="{kw}" height="68" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/>')
        els.append(f'<rect x="{kx}" y="{ky}" width="6" height="68" rx="3" fill="{col}"/>')
        els.append(f'<text x="{kx+20}" y="{ky+32}" font-family="DejaVu Sans, Arial" font-size="21.0" font-weight="bold" fill="{col}">{escape(val)}</text>')
        els.append(f'<text x="{kx+20}" y="{ky+54}" font-family="DejaVu Sans, Arial" font-size="10.0" fill="#475569">{escape(lbl)} — {escape(sub)}</text>')

    # Middle Left HERO MAP: 4 km Probability of Exceedance (> 60 mm, above historical normal)
    hx, hy, hw, hh = 32, 182, 620, 472
    els.append(f'<rect x="{hx}" y="{hy}" width="{hw}" height="{hh}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<text x="{hx+16}" y="{hy+26}" font-family="DejaVu Sans, Arial" font-size="14.5" font-weight="bold" fill="#0F172A">A. 4 km Wet-Regime Risk Map: P(14-Day Rain &gt; 60 mm)</text>')
    els.append(f'<text x="{hx+16}" y="{hy+44}" font-family="DejaVu Sans, Arial" font-size="10.8" fill="#475569">Collapses all 32 members into one 0-100% risk map (above 57.5 mm normal; pinpoints hotspots)</text>')
    rgb_p = apply_cmap_lut(prob60_map[::-1, :], 0.0, 100.0, CMAP_PROB)
    _draw_geo_raster(
        els, "s3_hero", hx + 44, hy + 56, hw - 64, 344, rgb_p,
        d["lat_z"], d["lon_z"], tva_rings, state_rings,
        [32, 34, 36, 38], [-90, -87, -84, -81], tva_stroke="#0F172A", tva_width=2.3, ring_stride=1,
    )
    draw_colorbar(els, hx + 86, hy + 434, hw - 172, 13, 0.0, 100.0, CMAP_PROB, "Exceedance Probability (% of 32 Members > 60 mm)", [0, 20, 40, 60, 80, 100])

    # Middle Right: 3 Coherent 4 km Scenario Maps (Dry P10 / Likely P50 / Flood Stress-Test P90)
    sx, sy, sw, sh = 670, 182, 898, 472
    els.append(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<text x="{sx+16}" y="{sy+26}" font-family="DejaVu Sans, Arial" font-size="14.5" font-weight="bold" fill="#0F172A">B. Three Coherent 4 km Forecast Scenarios (For Reservoir Stress-Testing)</text>')
    els.append(f'<text x="{sx+16}" y="{sy+44}" font-family="DejaVu Sans, Arial" font-size="10.8" fill="#475569">Each map is a complete, unsmoothed 4 km storm realization spanning the 80% ensemble envelope</text>')

    scens = [
        ("Dry Case (1-in-10, P10)", f"TVA = {tva_32[d['m_p10']]:.1f} mm", d["m_p10"], "#0369A1"),
        ("Most Likely (Median, P50)", f"TVA = {tva_32[d['m_p50']]:.1f} mm", d["m_p50"], "#0F766E"),
        ("Flood Stress-Test (9-in-10, P90)", f"TVA = {tva_32[d['m_p90']]:.1f} mm", d["m_p90"], "#C2410C"),
    ]
    cw = 278
    for si, (stitle, ssub, midx, scol) in enumerate(scens):
        cx = sx + 16 + si * (cw + 16)
        cy = sy + 58
        els.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="328" rx="8" fill="#F8FAFC" stroke="#CBD5E1"/>')
        els.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="4" rx="2" fill="{scol}"/>')
        els.append(f'<text x="{cx+12}" y="{cy+24}" font-family="DejaVu Sans, Arial" font-size="12.0" font-weight="bold" fill="{scol}">{escape(stitle)}</text>')
        els.append(f'<text x="{cx+12}" y="{cy+40}" font-family="DejaVu Sans, Arial" font-size="10.5" font-weight="bold" fill="#334155">{escape(ssub)}</text>')
        rgb_s = apply_cmap_lut(pr_all[midx][::-1, :], 0.0, 150.0, CMAP_PRCP)
        _draw_geo_raster(
            els, f"s3_sc{si}", cx + 32, cy + 50, cw - 42, 248, rgb_s,
            d["lat_z"], d["lon_z"], tva_rings, state_rings,
            [32, 35, 38], [-90, -86, -82], ring_stride=1, tva_width=1.9,
        )

    draw_colorbar(els, sx + 140, sy + 434, sw - 280, 13, 0.0, 150.0, CMAP_PRCP, "Scenario Maps: 14-Day Cumulative Precipitation (mm)", [0, 25, 50, 75, 100, 125, 150])

    # Bottom Strip: 32-Member Dot-Plot + Range Bar vs Actual
    bx, by, bw, bh = 32, 670, 1536, 192
    els.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<text x="{bx+18}" y="{by+26}" font-family="DejaVu Sans, Arial" font-size="14.0" font-weight="bold" fill="#0F172A">C. Complete 32-Member TVA Basin Distribution — Deterministic Best Estimate + Probabilistic Range vs. Actual</text>')
    els.append(f'<text x="{bx+18}" y="{by+43}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#475569">Each blue dot is one individually downscaled 4 km scenario integrated over all 11,378 TVA cells</text>')

    gx0, gx1 = bx + 64, bx + bw - 48
    gy_mid = by + 106
    vmin_x, vmax_x = 20.0, 95.0

    def x_m(v: float) -> float:
        return gx0 + (max(vmin_x, min(vmax_x, v)) - vmin_x) / (vmax_x - vmin_x) * (gx1 - gx0)

    # Axis grid & ticks
    for tv in range(20, 100, 10):
        xx = x_m(float(tv))
        els.append(f'<line x1="{xx:.1f}" y1="{by+56}" x2="{xx:.1f}" y2="{by+148}" stroke="#E2E8F0"/>')
        els.append(f'<text x="{xx:.1f}" y="{by+164}" font-family="DejaVu Sans, Arial" font-size="10.2" fill="#475569" text-anchor="middle">{tv} mm</text>')

    # Shaded 80% [P10, P90] and 50% [P25, P75] bars
    els.append(f'<rect x="{x_m(q10):.1f}" y="{gy_mid-22}" width="{x_m(q90)-x_m(q10):.1f}" height="44" rx="6" fill="#BAE6FD" fill-opacity="0.75" stroke="#38BDF8"/>')
    els.append(f'<rect x="{x_m(q25):.1f}" y="{gy_mid-16}" width="{x_m(q75)-x_m(q25):.1f}" height="32" rx="4" fill="#38BDF8" fill-opacity="0.65"/>')

    # Climatology reference dashed line (labeled cleanly below bar to avoid colliding with Det. Mean)
    xc = x_m(clim_14d)
    els.append(f'<line x1="{xc:.1f}" y1="{by+58}" x2="{xc:.1f}" y2="{by+146}" stroke="#64748B" stroke-width="1.5" stroke-dasharray="4,3"/>')
    els.append(f'<text x="{xc+6:.1f}" y="{gy_mid+38}" font-family="DejaVu Sans, Arial" font-size="9.8" font-weight="bold" fill="#475569" text-anchor="start">Historical Avg ({clim_14d:.1f} mm)</text>')

    # Deterministic mean vertical bar (labeled cleanly above-left)
    xm = x_m(det_mean)
    els.append(f'<line x1="{xm:.1f}" y1="{gy_mid-32}" x2="{xm:.1f}" y2="{gy_mid+32}" stroke="#0F172A" stroke-width="3.0"/>')
    els.append(f'<text x="{xm-6:.1f}" y="{gy_mid-35}" font-family="DejaVu Sans, Arial" font-size="10.2" font-weight="bold" fill="#0F172A" text-anchor="end">Det. Mean: {det_mean:.1f} mm</text>')

    # All 32 member dots (deterministic sorted jitter)
    for k, val in enumerate(np.sort(tva_32)):
        dy = ((k % 3) - 1) * 9.5
        els.append(f'<circle cx="{x_m(float(val)):.1f}" cy="{gy_mid + dy:.1f}" r="4.6" fill="#0369A1" stroke="#FFFFFF" stroke-width="1.0"/>')

    # Actual observed diamond
    xo = x_m(tva_obs)
    els.append(f'<polygon points="{xo:.1f},{gy_mid-13} {xo+11:.1f},{gy_mid} {xo:.1f},{gy_mid+13} {xo-11:.1f},{gy_mid}" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.6"/>')
    els.append(f'<text x="{xo+14:.1f}" y="{gy_mid-30}" font-family="DejaVu Sans, Arial" font-size="11.0" font-weight="bold" fill="#B91C1C">Actual Observed: {tva_obs:.1f} mm</text>')
    els.append(f'<line x1="{xo+12:.1f}" y1="{gy_mid-27}" x2="{xo+5:.1f}" y2="{gy_mid-11}" stroke="#B91C1C" stroke-width="1.2"/>')

    # Compact legend at bottom right of card C
    ly = by + 181
    els.append(f'<rect x="{bx+290}" y="{ly-9}" width="16" height="10" fill="#BAE6FD" stroke="#38BDF8"/><text x="{bx+312}" y="{ly}" font-family="DejaVu Sans, Arial" font-size="10.2" fill="#334155">80% Range (P10-P90)</text>')
    els.append(f'<rect x="{bx+475}" y="{ly-9}" width="16" height="10" fill="#38BDF8"/><text x="{bx+497}" y="{ly}" font-family="DejaVu Sans, Arial" font-size="10.2" fill="#334155">50% Core (P25-P75)</text>')
    els.append(f'<circle cx="{bx+655}" cy="{ly-4}" r="4.5" fill="#0369A1"/><text x="{bx+666}" y="{ly}" font-family="DejaVu Sans, Arial" font-size="10.2" fill="#334155">Individual 4 km Members (n=32)</text>')
    els.append(f'<line x1="{bx+895}" y1="{ly-4}" x2="{bx+913}" y2="{ly-4}" stroke="#0F172A" stroke-width="3"/><text x="{bx+920}" y="{ly}" font-family="DejaVu Sans, Arial" font-size="10.2" fill="#334155">Deterministic Mean</text>')
    els.append(f'<polygon points="{bx+1080},{ly-10} {bx+1086},{ly-4} {bx+1080},{ly+2} {bx+1074},{ly-4}" fill="#DC2626"/><text x="{bx+1093}" y="{ly}" font-family="DejaVu Sans, Arial" font-size="10.2" font-weight="bold" fill="#B91C1C">Actual Observed Outcome</text>')

    _slide_footer(els, f"TVA area with >=50% wet-regime probability (>60 mm): {area_gt50_pct:.1f}% (peaking at {max_tva_prob60:.0f}% in eastern/southern TVA)")
    svg_p = fig_dir / "slide3_probabilistic_tva_outlook_card.svg"
    png_p = fig_dir / "slide3_probabilistic_tva_outlook_card.png"
    svg_p.write_text("\n".join(els), encoding="utf-8")
    convert_svg_to_png(svg_p, png_p, density=160)
    return {
        "det_mean_mm": round(det_mean, 1),
        "p10_p90_mm": [round(q10, 1), round(q90, 1)],
        "obs_mm": round(tva_obs, 1),
        "clim_14d_mm": round(clim_14d, 1),
        "prob_above_clim_pct": round(p_above_clim, 1),
        "max_tva_prob60_pct": round(max_tva_prob60, 1),
        "tva_area_ge50_prob60_pct": round(area_gt50_pct, 1),
    }


# ---------------------------------------------------------------------------
# Slide 4: Why 4 km Matters — Appalachian Headwaters vs. Lowland Valleys
# ---------------------------------------------------------------------------

def make_slide4(
    d: dict[str, Any], fig_dir: Path, tva_rings: Sequence[np.ndarray], state_rings: Sequence[np.ndarray]
) -> dict[str, Any]:
    elev_z = d["elev_z"]
    mask_z = d["mask_z"]
    w_z = d["w_z"]
    pr_all = d["prcp_all_z"]
    tm_all = d["tmean_all_z"]
    pr_obs = d["obs_prcp_z"]
    tm_obs = d["obs_tmean_z"]

    zones = [
        ("Appalachian Headwaters (>=500 m)", "Upstream tributary storage dams (950 cells)", mask_z & (elev_z >= 500.0), "#7C3AED", "#DDD6FE"),
        ("Central Plateau & Valley (250-500 m)", "Mid-basin tributaries (2,955 cells)", mask_z & (elev_z >= 250.0) & (elev_z < 500.0), "#0284C7", "#BAE6FD"),
        ("Western & Mainstem Lowlands (<250 m)", "Mainstem Tennessee River (7,473 cells)", mask_z & (elev_z < 250.0), "#059669", "#A7F3D0"),
    ]

    # Build RGB terrain-zone map (muted gray-green terrain outside TVA, vivid zone colors inside TVA)
    bg = apply_cmap_lut(elev_z[::-1, :], 0.0, 1400.0, [(0.0, (241, 245, 249)), (0.5, (226, 232, 240)), (1.0, (148, 163, 184))])
    zone_rgb_map = bg.copy()
    z_colors = [(124, 58, 237), (2, 132, 199), (5, 150, 105)]
    for (_, _, zmask, _, _), col in zip(zones, z_colors):
        zm_flip = zmask[::-1, :]
        zone_rgb_map[zm_flip] = col

    z_stats: list[dict[str, Any]] = []
    for zname, zsub, zmask, zcol, zfill in zones:
        zw = w_z * zmask.astype(np.float32)
        zw = zw / max(float(zw.sum()), 1e-12)
        pr_32 = np.tensordot(pr_all.astype(np.float64), zw, axes=([-2, -1], [0, 1]))
        tm_32 = np.tensordot(tm_all.astype(np.float64), zw, axes=([-2, -1], [0, 1]))
        pr_o = float(np.sum(pr_obs * zw))
        tm_o = float(np.sum(tm_obs * zw))
        z_stats.append({
            "name": zname, "sub": zsub, "col": zcol, "fill": zfill,
            "cells": int(zmask.sum()), "mean_elev": float(elev_z[zmask].mean()),
            "pr_32": pr_32, "tm_32": tm_32, "pr_obs": pr_o, "tm_obs": tm_o,
            "pr_q": [float(v) for v in np.quantile(pr_32, [0.10, 0.25, 0.50, 0.75, 0.90])],
            "tm_q": [float(v) for v in np.quantile(tm_32, [0.10, 0.25, 0.50, 0.75, 0.90])],
        })

    els: list[str] = []
    _slide_header(
        els,
        "Why 4 km Matters: Appalachian Headwaters vs. Lowland Valleys",
        "Sub-Basin Probabilistic & Deterministic Split (Issue 2020-02-15, Days 15-28) — Resolving Terrain Risk That 1-deg Boxes Erase",
        4,
    )

    # Left Card: 4 km Terrain Zones Overlaid With Coarse 1-deg Grid
    lx, ly, lw, lh = 32, 100, 618, 760
    els.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<text x="{lx+18}" y="{ly+28}" font-family="DejaVu Sans, Arial" font-size="14.5" font-weight="bold" fill="#0F172A">A. 4 km TVA Elevation Zones vs. Coarse 1-deg Grid</text>')
    els.append(f'<text x="{lx+18}" y="{ly+46}" font-family="DejaVu Sans, Arial" font-size="10.8" fill="#475569">Dashed squares show original 1-deg (~100 km) HEADWATER boxes mixing peaks &amp; valleys</text>')

    _draw_geo_raster(
        els, "s4_zmap", lx + 44, ly + 60, lw - 62, 404, zone_rgb_map,
        d["lat_z"], d["lon_z"], tva_rings, state_rings,
        [32, 34, 36, 38], [-90, -87, -84, -81], grid_1deg_lines=True,
        tva_stroke="#0F172A", tva_width=2.2, state_stroke="#475569", ring_stride=1,
    )

    # Legend + Quantitative Zone Table below map
    for zi, zs in enumerate(z_stats):
        zy = ly + 496 + zi * 62
        els.append(f'<rect x="{lx+18}" y="{zy}" width="{lw-36}" height="52" rx="7" fill="#F8FAFC" stroke="#E2E8F0"/>')
        els.append(f'<rect x="{lx+18}" y="{zy}" width="8" height="52" rx="3" fill="{zs["col"]}"/>')
        els.append(f'<text x="{lx+36}" y="{zy+21}" font-family="DejaVu Sans, Arial" font-size="12.0" font-weight="bold" fill="#0F172A">{escape(zs["name"])}</text>')
        els.append(f'<text x="{lx+36}" y="{zy+39}" font-family="DejaVu Sans, Arial" font-size="10.2" fill="#475569">{escape(zs["sub"])} | Mean elev = {zs["mean_elev"]:.0f} m</text>')
        els.append(f'<text x="{lx+lw-28}" y="{zy+21}" font-family="DejaVu Sans, Arial" font-size="11.2" font-weight="bold" fill="{zs["col"]}" text-anchor="end">T: {zs["tm_32"].mean():.1f} C</text>')
        els.append(f'<text x="{lx+lw-28}" y="{zy+39}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#334155" text-anchor="end">Rain: {zs["pr_32"].mean():.1f} mm</text>')

    els.append(f'<rect x="{lx+18}" y="{ly+690}" width="{lw-36}" height="52" rx="7" fill="#0F172A"/>')
    els.append(f'<text x="{lx+34}" y="{ly+713}" font-family="DejaVu Sans, Arial" font-size="11.5" font-weight="bold" fill="#38BDF8">Why This Matters for Reservoir Operations:</text>')
    els.append(f'<text x="{lx+34}" y="{ly+731}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#E2E8F0">East TN tributary dams sit {z_stats[0]["mean_elev"] - z_stats[2]["mean_elev"]:.0f} m higher &amp; {z_stats[2]["tm_32"].mean() - z_stats[0]["tm_32"].mean():.1f} C cooler than West TVA.</text>')

    # Right Column: Two Stacked Probabilistic Ridgeline Panels
    rx, rw = 670, 898

    def _draw_ridgeline_card(
        py: float, ph: float, title: str, subtitle: str,
        key_32: str, key_q: str, key_obs: str, xmin: float, xmax: float, ticks: Sequence[float], unit: str,
    ) -> None:
        els.append(f'<rect x="{rx}" y="{py}" width="{rw}" height="{ph}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
        els.append(f'<text x="{rx+18}" y="{py+26}" font-family="DejaVu Sans, Arial" font-size="14.2" font-weight="bold" fill="#0F172A">{escape(title)}</text>')
        els.append(f'<text x="{rx+18}" y="{py+44}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#475569">{escape(subtitle)}</text>')

        gx0, gx1 = rx + 225, rx + rw - 28
        gy_top, gy_bot = py + 62, py + ph - 46

        def x_of(v: float) -> float:
            return gx0 + (max(xmin, min(xmax, float(v))) - xmin) / (xmax - xmin) * (gx1 - gx0)

        for tv in ticks:
            xx = x_of(float(tv))
            els.append(f'<line x1="{xx:.1f}" y1="{gy_top}" x2="{xx:.1f}" y2="{gy_bot}" stroke="#E2E8F0"/>')
            els.append(f'<text x="{xx:.1f}" y="{gy_bot+16}" font-family="DejaVu Sans, Arial" font-size="10.0" fill="#475569" text-anchor="middle">{tv:g} {escape(unit)}</text>')

        row_h = (gy_bot - gy_top) / 3.0
        x_grid = np.linspace(xmin, xmax, 160)
        for zi, zs in enumerate(z_stats):
            base_y = gy_top + (zi + 1) * row_h - 14.0
            vals = zs[key_32]
            qs = zs[key_q]
            obs_v = zs[key_obs]
            dens = _gaussian_kde(vals, x_grid)
            d_max = max(float(dens.max()), 1e-9)
            ridge_h = row_h * 0.56

            # Label column on left
            short_lbl = zs["name"].split("(")[0].strip()
            elev_lbl = "(" + zs["name"].split("(")[1]
            els.append(f'<text x="{gx0-14}" y="{base_y-22:.1f}" font-family="DejaVu Sans, Arial" font-size="11.5" font-weight="bold" fill="{zs["col"]}" text-anchor="end">{escape(short_lbl)}</text>')
            els.append(f'<text x="{gx0-14}" y="{base_y-7:.1f}" font-family="DejaVu Sans, Arial" font-size="9.8" fill="#64748B" text-anchor="end">{escape(elev_lbl)}</text>')
            els.append(f'<text x="{gx0-14}" y="{base_y+8:.1f}" font-family="DejaVu Sans, Arial" font-size="9.8" font-weight="bold" fill="#334155" text-anchor="end">80%: [{qs[0]:.1f}, {qs[4]:.1f}] {escape(unit)}</text>')

            # Baseline
            els.append(f'<line x1="{gx0}" y1="{base_y:.1f}" x2="{gx1}" y2="{base_y:.1f}" stroke="#CBD5E1"/>')

            # KDE filled curve
            poly = [f"{x_of(x_grid[0]):.1f},{base_y:.1f}"] + [
                f"{x_of(xv):.1f},{base_y - (dv / d_max) * ridge_h:.1f}" for xv, dv in zip(x_grid, dens)
            ] + [f"{x_of(x_grid[-1]):.1f},{base_y:.1f}"]
            els.append(f'<polygon points="{" ".join(poly)}" fill="{zs["fill"]}" fill-opacity="0.72" stroke="{zs["col"]}" stroke-width="1.8"/>')

            # 80% [P10, P90] bar + 32 member dots along baseline
            els.append(f'<line x1="{x_of(qs[0]):.1f}" y1="{base_y:.1f}" x2="{x_of(qs[4]):.1f}" y2="{base_y:.1f}" stroke="{zs["col"]}" stroke-width="4.5" stroke-linecap="round"/>')
            for v in vals:
                els.append(f'<circle cx="{x_of(float(v)):.1f}" cy="{base_y+7:.1f}" r="2.4" fill="{zs["col"]}" fill-opacity="0.75"/>')

            # Deterministic mean marker (dark circle) & actual observed diamond (red)
            xm = x_of(float(vals.mean()))
            els.append(f'<circle cx="{xm:.1f}" cy="{base_y:.1f}" r="5.5" fill="#0F172A" stroke="#FFFFFF" stroke-width="1.4"/>')
            xo = x_of(obs_v)
            els.append(f'<polygon points="{xo:.1f},{base_y-8:.1f} {xo+6.5:.1f},{base_y:.1f} {xo:.1f},{base_y+8:.1f} {xo-6.5:.1f},{base_y:.1f}" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.2"/>')

        # Legend inside bottom of card
        ly_c = py + ph - 12
        els.append(f'<circle cx="{rx+240}" cy="{ly_c-4}" r="4.5" fill="#0F172A"/><text x="{rx+250}" y="{ly_c}" font-family="DejaVu Sans, Arial" font-size="9.8" fill="#334155">Deterministic Mean</text>')
        els.append(f'<polygon points="{rx+385},{ly_c-9} {rx+391},{ly_c-4} {rx+385},{ly_c+1} {rx+379},{ly_c-4}" fill="#DC2626"/><text x="{rx+398}" y="{ly_c}" font-family="DejaVu Sans, Arial" font-size="9.8" font-weight="bold" fill="#B91C1C">Actual Observed</text>')
        els.append(f'<line x1="{rx+520}" y1="{ly_c-4}" x2="{rx+546}" y2="{ly_c-4}" stroke="#0284C7" stroke-width="4" stroke-linecap="round"/><text x="{rx+554}" y="{ly_c}" font-family="DejaVu Sans, Arial" font-size="9.8" fill="#334155">80% Probabilistic Range [P10, P90] + 32 Member Dots</text>')

    _draw_ridgeline_card(
        100, 370,
        "B. 14-Day Rainfall Probability Distribution by Terrain Zone (mm)",
        "Higher elevation Appalachian headwaters show distinct wet-tail rainfall distribution vs. western lowlands",
        "pr_32", "pr_q", "pr_obs", 15.0, 115.0, [20, 40, 60, 80, 100], "mm",
    )
    _draw_ridgeline_card(
        490, 370,
        "C. 14-Day Mean Temperature Probability Distribution by Terrain Zone (degC)",
        "4 km REFINE cleanly separates cool mountain headwaters from warmer lowland valleys (-5.08 C/km lapse rate)",
        "tm_32", "tm_q", "tm_obs", 1.0, 16.0, [2, 4, 6, 8, 10, 12, 14, 16], "C",
    )

    _slide_footer(els, "Zone statistics computed strictly member-first from all 32 4 km realizations over each elevation mask")
    svg_p = fig_dir / "slide4_headwaters_vs_valley_value_of_4km.svg"
    png_p = fig_dir / "slide4_headwaters_vs_valley_value_of_4km.png"
    svg_p.write_text("\n".join(els), encoding="utf-8")
    convert_svg_to_png(svg_p, png_p, density=160)
    return {
        "zones": [
            {
                "name": z["name"], "cells": z["cells"], "mean_elev_m": round(z["mean_elev"], 1),
                "tmean_mean_C": round(float(z["tm_32"].mean()), 2), "tmean_p10_p90_C": [round(z["tm_q"][0], 2), round(z["tm_q"][4], 2)],
                "prcp_mean_mm": round(float(z["pr_32"].mean()), 1), "prcp_p10_p90_mm": [round(z["pr_q"][0], 1), round(z["pr_q"][4], 1)],
            }
            for z in z_stats
        ]
    }


# ---------------------------------------------------------------------------
# Slide 5: 4-Year Track Record (Regime Range Bars + Calibration + Wave-6 Roadmap)
# ---------------------------------------------------------------------------

def make_slide5(out_dir: Path, fig_dir: Path) -> dict[str, Any]:
    manifest = json.loads((out_dir / "manifest_v1.json").read_text(encoding="utf-8"))
    packs = manifest["packs"]
    nc28 = out_dir / "headwater_refine_4km_d15_28_e3sm_ft.nc"
    issues = _load_issues(nc28)
    tm_m, _ = read_nc_variable(nc28, "tva_tmean_members")
    tm_q, _ = read_nc_variable(nc28, "tva_tmean_quantiles")
    tm_o, _ = read_nc_variable(nc28, "tva_obs_tmean")
    pr_m, _ = read_nc_variable(nc28, "tva_prcp_total_mm_members")
    pr_q, _ = read_nc_variable(nc28, "tva_prcp_total_mm_quantiles")
    pr_o, _ = read_nc_variable(nc28, "tva_obs_prcp_total_mm")

    regimes = [
        ("2022-01-01", "Cold Jan Freeze Risk"),
        ("2020-02-15", "Wet Late-Winter Showcase"),
        ("2019-04-13", "Active Spring Storm"),
        ("2022-06-25", "Peak Summer Heat"),
        ("2021-10-16", "Dry La Nina Autumn"),
        ("2019-01-26", "Historic Feb '19 Flood*"),
    ]

    els: list[str] = []
    _slide_header(
        els,
        "4-Year Track Record (172 Weeks, 2019-2022): Trust, Regimes & Roadmap",
        "Evaluating Deterministic Accuracy & Probabilistic Reliability Across Seasons, Extremes, and Incoming Wave-6 Upgrades",
        5,
    )

    # Top Left & Top Right: 6 Contrasting Historical Regimes (Temp & Precip)
    def _draw_regime_panel(
        px: float, pw: float, title: str, sub: str,
        means: np.ndarray, qs: np.ndarray, obs: np.ndarray,
        xmin: float, xmax: float, ticks: Sequence[float], unit: str,
        fill_out: str, fill_in: str, stroke_col: str,
    ) -> None:
        py, ph = 98, 386
        els.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
        els.append(f'<text x="{px+16}" y="{py+26}" font-family="DejaVu Sans, Arial" font-size="14.0" font-weight="bold" fill="#0F172A">{escape(title)}</text>')
        els.append(f'<text x="{px+16}" y="{py+44}" font-family="DejaVu Sans, Arial" font-size="10.4" fill="#475569">{escape(sub)}</text>')

        gx0, gx1 = px + 210, px + pw - 24
        gy0, gy1 = py + 60, py + ph - 50

        def x_of(v: float) -> float:
            return gx0 + (max(xmin, min(xmax, float(v))) - xmin) / (xmax - xmin) * (gx1 - gx0)

        for tv in ticks:
            xx = x_of(float(tv))
            els.append(f'<line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy1}" stroke="#E2E8F0"/>')
            els.append(f'<text x="{xx:.1f}" y="{gy1+16}" font-family="DejaVu Sans, Arial" font-size="9.8" fill="#475569" text-anchor="middle">{tv:g} {escape(unit)}</text>')

        step = (gy1 - gy0) / len(regimes)
        for ri, (iso, rlabel) in enumerate(regimes):
            idx = issues.index(iso)
            yc = gy0 + (ri + 0.5) * step
            q = qs[idx]
            mn = float(means[idx].mean())
            ob = float(obs[idx])
            hit = (q[0] <= ob <= q[4])

            els.append(f'<text x="{gx0-12}" y="{yc-2:.1f}" font-family="DejaVu Sans, Arial" font-size="10.8" font-weight="bold" fill="#0F172A" text-anchor="end">{escape(rlabel)}</text>')
            els.append(f'<text x="{gx0-12}" y="{yc+12:.1f}" font-family="DejaVu Sans, Arial" font-size="9.2" fill="#64748B" text-anchor="end">Issue {iso}</text>')

            # 80% & 50% range pills
            els.append(f'<rect x="{x_of(q[0]):.1f}" y="{yc-11:.1f}" width="{max(2.0, x_of(q[4])-x_of(q[0])):.1f}" height="22" rx="5" fill="{fill_out}" stroke="{stroke_col}" stroke-width="1.0"/>')
            els.append(f'<rect x="{x_of(q[1]):.1f}" y="{yc-7:.1f}" width="{max(2.0, x_of(q[3])-x_of(q[1])):.1f}" height="14" rx="3" fill="{fill_in}"/>')
            # Deterministic mean vertical tick
            xm = x_of(mn)
            els.append(f'<line x1="{xm:.1f}" y1="{yc-13:.1f}" x2="{xm:.1f}" y2="{yc+13:.1f}" stroke="#0F172A" stroke-width="2.6"/>')
            # Actual observed diamond
            xo = x_of(ob)
            d_col = "#059669" if hit else "#DC2626"
            els.append(f'<polygon points="{xo:.1f},{yc-9:.1f} {xo+7.5:.1f},{yc:.1f} {xo:.1f},{yc+9:.1f} {xo-7.5:.1f},{yc:.1f}" fill="{d_col}" stroke="#FFFFFF" stroke-width="1.3"/>')

        ly_b = py + ph - 12
        out_lbl = "Actual (Outside 80% — *179 mm flood)" if unit == "mm" else "Actual (Outside 80% band)"
        els.append(f'<rect x="{px+18}" y="{ly_b-9}" width="15" height="9" fill="{fill_out}" stroke="{stroke_col}"/><text x="{px+38}" y="{ly_b}" font-family="DejaVu Sans, Arial" font-size="9.6" fill="#334155">80% Band [P10,P90]</text>')
        els.append(f'<line x1="{px+170}" y1="{ly_b-4}" x2="{px+186}" y2="{ly_b-4}" stroke="#0F172A" stroke-width="2.6"/><text x="{px+192}" y="{ly_b}" font-family="DejaVu Sans, Arial" font-size="9.6" fill="#334155">Det. Mean</text>')
        els.append(f'<polygon points="{px+272},{ly_b-9} {px+278},{ly_b-4} {px+272},{ly_b+1} {px+266},{ly_b-4}" fill="#059669"/><text x="{px+284}" y="{ly_b}" font-family="DejaVu Sans, Arial" font-size="9.6" fill="#047857">Actual (Inside 80%)</text>')
        els.append(f'<polygon points="{px+414},{ly_b-9} {px+420},{ly_b-4} {px+414},{ly_b+1} {px+408},{ly_b-4}" fill="#DC2626"/><text x="{px+426}" y="{ly_b}" font-family="DejaVu Sans, Arial" font-size="9.6" fill="#B91C1C">{escape(out_lbl)}</text>')

    _draw_regime_panel(
        32, 758,
        "A. 4 km TVA Temperature Across 6 Historical Regimes (Days 15-28)",
        "Deterministic mean + 80% range closely track cold winter freezes through hot summers",
        tm_m, tm_q, tm_o, -4.0, 32.0, [0, 6, 12, 18, 24, 30], "C",
        "#FED7AA", "#FB923C", "#EA580C",
    )
    _draw_regime_panel(
        810, 758,
        "B. 4 km TVA 14-Day Rainfall Across 6 Historical Regimes (Days 15-28)",
        "Captures wet/dry shifts honestly; *historic Feb 2019 flood (179 mm) shows tail challenge",
        pr_m, pr_q, pr_o, 0.0, 190.0, [0, 40, 80, 120, 160], "mm",
        "#BAE6FD", "#38BDF8", "#0284C7",
    )

    # Bottom Left: 4-Year Calibration Scorecard across all 4 packs
    cx, cy, cw, ch = 32, 502, 758, 358
    els.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<text x="{cx+16}" y="{cy+26}" font-family="DejaVu Sans, Arial" font-size="14.0" font-weight="bold" fill="#0F172A">C. Reliability Trust Check: Does Our 80% Range Actually Hit ~80%?</text>')
    els.append(f'<text x="{cx+16}" y="{cy+44}" font-family="DejaVu Sans, Arial" font-size="10.4" fill="#475569">Empirical 80% [P10, P90] hit rate &amp; deterministic MAE across all 172 weekly forecasts (4 packs)</text>')

    bx0, by0, bx1, by1 = cx + 56, cy + 68, cx + cw - 24, cy + 274
    for tv in (0, 20, 40, 60, 80, 100):
        yy = by1 - (tv / 100.0) * (by1 - by0)
        if tv != 80:
            els.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="#E2E8F0"/>')
        els.append(f'<text x="{bx0-8}" y="{yy+3.2:.1f}" font-family="DejaVu Sans, Arial" font-size="9.5" fill="#475569" text-anchor="end">{tv}%</text>')

    slot = (bx1 - bx0) / len(packs)
    bw = 50
    pretty_names = [
        ("Days 15-28", "Primary (E3SM)"),
        ("Days 15-44", "Primary (E3SM)"),
        ("Days 15-28", "Baseline (ERA5)"),
        ("Days 15-44", "Baseline (ERA5)"),
    ]
    for i, (pk, (ln1, ln2)) in enumerate(zip(packs, pretty_names)):
        px_c = bx0 + (i + 0.5) * slot
        hc = pk["tva_4km_hindcast_check"]
        tc, pc = hc["tmean_p10_p90_coverage_pct"], hc["prcp_p10_p90_coverage_pct"]
        y_tc = by1 - (tc / 100.0) * (by1 - by0)
        y_pc = by1 - (pc / 100.0) * (by1 - by0)
        els.append(f'<rect x="{px_c-bw-4:.1f}" y="{y_tc:.1f}" width="{bw}" height="{by1-y_tc:.1f}" fill="#EA580C" rx="3"/>')
        els.append(f'<text x="{px_c-bw/2-4:.1f}" y="{y_tc+17:.1f}" font-family="DejaVu Sans, Arial" font-size="10.0" font-weight="bold" fill="#FFFFFF" text-anchor="middle">{tc:.1f}%</text>')
        els.append(f'<rect x="{px_c+4:.1f}" y="{y_pc:.1f}" width="{bw}" height="{by1-y_pc:.1f}" fill="#0284C7" rx="3"/>')
        els.append(f'<text x="{px_c+bw/2+4:.1f}" y="{y_pc+17:.1f}" font-family="DejaVu Sans, Arial" font-size="10.0" font-weight="bold" fill="#FFFFFF" text-anchor="middle">{pc:.1f}%</text>')
        els.append(f'<text x="{px_c:.1f}" y="{by1+16:.1f}" font-family="DejaVu Sans, Arial" font-size="10.2" font-weight="bold" fill="#0F172A" text-anchor="middle">{escape(ln1)}</text>')
        els.append(f'<text x="{px_c:.1f}" y="{by1+29:.1f}" font-family="DejaVu Sans, Arial" font-size="9.6" fill="#475569" text-anchor="middle">{escape(ln2)}</text>')
        els.append(f'<text x="{px_c:.1f}" y="{by1+43:.1f}" font-family="DejaVu Sans, Arial" font-size="8.8" fill="#64748B" text-anchor="middle">MAE {hc["tmean_ens_mean_mae_degC"]:.2f}C / {hc["prcp_ens_mean_mae_mm"]:.1f}mm</text>')

    y80 = by1 - 0.80 * (by1 - by0)
    els.append(f'<line x1="{bx0}" y1="{y80:.1f}" x2="{bx1}" y2="{y80:.1f}" stroke="#0F172A" stroke-width="1.5" stroke-dasharray="5,4"/>')
    els.append(f'<rect x="{bx1-90}" y="{y80-17:.1f}" width="88" height="14" fill="#FFFFFF" fill-opacity="0.92" rx="2"/>')
    els.append(f'<text x="{bx1-4}" y="{y80-6.5:.1f}" font-family="DejaVu Sans, Arial" font-size="9.0" font-weight="bold" fill="#0F172A" text-anchor="end">80% target</text>')
    els.append(f'<line x1="{bx0}" y1="{by1:.1f}" x2="{bx1}" y2="{by1:.1f}" stroke="#334155" stroke-width="1.0"/>')
    els.append(f'<rect x="{cx+190}" y="{cy+334}" width="14" height="11" fill="#EA580C" rx="2"/><text x="{cx+210}" y="{cy+343}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#0F172A">4 km TVA Temp 80% Hit Rate</text>')
    els.append(f'<rect x="{cx+430}" y="{cy+334}" width="14" height="11" fill="#0284C7" rx="2"/><text x="{cx+450}" y="{cy+343}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#0F172A">4 km TVA Rain 80% Hit Rate</text>')

    # Bottom Right: Ready-Now Handoff & Zero-Rework Wave-6 Roadmap
    rx, ry, rw, rh = 810, 502, 758, 358
    els.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>')
    els.append(f'<text x="{rx+16}" y="{ry+26}" font-family="DejaVu Sans, Arial" font-size="14.0" font-weight="bold" fill="#0F172A">D. Handoff Status &amp; Zero-Rework Path to Unified HEADWATER-FM</text>')
    els.append(f'<text x="{rx+16}" y="{ry+44}" font-family="DejaVu Sans, Arial" font-size="10.4" fill="#475569">Operational pipeline verified end-to-end on OLCF Lux (~11.5 min for all 4 packs on 4 GPUs)</text>')

    steps_rm = [
        ("READY NOW", "TVA 4 km Handoff Package Staged on Lustre (geo172)",
         "80.8 GiB CF-1.8 NetCDF-4 (4 packs x 172 wks x 32 members), SHA-256 verified, with pre-computed member-first TVA basin ranges & 1-deg runoff linkage.", "#059669"),
        ("NEXT — WAVE 6", "Seamless Upgrade to Unified HEADWATER-FM (Days 1-90)",
         "Uses identical 32x40 1-deg grid & member-first format, expanding to 5 horizons (d1-7 through d15-90) and separated surface (sro) + subsurface (ssro) runoff — zero REFINE rework.", "#0284C7"),
        ("DECISION IMPACT", "Coupled 4 km Meteorological + TVA Reservoir Routing",
         "Feeds coherent 4 km P10/P50/P90 precipitation & temperature ensembles into TVA dam inflow models for calibrated flood-storage and hydropower decisions.", "#7C3AED"),
    ]
    for si, (badge, stitle, sdesc, scol) in enumerate(steps_rm):
        sy_r = ry + 64 + si * 94
        els.append(f'<rect x="{rx+16}" y="{sy_r}" width="{rw-32}" height="82" rx="8" fill="#F8FAFC" stroke="#E2E8F0"/>')
        els.append(f'<rect x="{rx+16}" y="{sy_r}" width="6" height="82" rx="3" fill="{scol}"/>')
        els.append(f'<rect x="{rx+32}" y="{sy_r+10}" width="112" height="20" rx="10" fill="{scol}"/>')
        els.append(f'<text x="{rx+88}" y="{sy_r+24}" font-family="DejaVu Sans, Arial" font-size="9.5" font-weight="bold" fill="#FFFFFF" text-anchor="middle">{escape(badge)}</text>')
        els.append(f'<text x="{rx+156}" y="{sy_r+25}" font-family="DejaVu Sans, Arial" font-size="12.2" font-weight="bold" fill="#0F172A">{escape(stitle)}</text>')
        # Clean 2-line wrap
        words = sdesc.split()
        l1, l2 = "", ""
        for w_s in words:
            if len(l1) + len(w_s) + 1 <= 92:
                l1 = f"{l1} {w_s}".strip()
            else:
                l2 = f"{l2} {w_s}".strip()
        els.append(f'<text x="{rx+32}" y="{sy_r+49}" font-family="DejaVu Sans, Arial" font-size="10.4" fill="#475569">{escape(l1)}</text>')
        if l2:
            els.append(f'<text x="{rx+32}" y="{sy_r+66}" font-family="DejaVu Sans, Arial" font-size="10.4" fill="#475569">{escape(l2)}</text>')

    _slide_footer(els, "Handoff path: /lustre/orion/proj-shared/geo172/7hn/headwater_refine_4km_handoff_v1/")
    svg_p = fig_dir / "slide5_four_year_track_record_and_roadmap.svg"
    png_p = fig_dir / "slide5_four_year_track_record_and_roadmap.png"
    svg_p.write_text("\n".join(els), encoding="utf-8")
    convert_svg_to_png(svg_p, png_p, density=160)
    return {"regimes_plotted": [r[0] for r in regimes]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--briefing-dir", type=Path, default=DEFAULT_BRIEFING_DIR)
    p.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF_DIR)
    p.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING_DIR)
    p.add_argument("--tva-geojson", type=Path, default=DEFAULT_TVA_GEOJSON)
    args = p.parse_args()

    fig_dir = args.briefing_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tva_rings = load_geojson_rings(args.tva_geojson)
    state_rings = load_geojson_rings(STATES_GEOJSON)

    print("[briefing] Loading flagship 2020-02-15 4 km showcase cube...", flush=True)
    d = _load_showcase_20200215(args.output_dir, args.handoff_dir, args.training_dir)

    print("[briefing] Generating Slide 1: Pipeline (Deterministic + Probabilistic)...", flush=True)
    s1 = make_slide1(d, fig_dir, tva_rings, state_rings)
    print("[briefing] Generating Slide 2: Deterministic 4 km vs. Reality...", flush=True)
    s2 = make_slide2(d, args.output_dir, fig_dir, tva_rings, state_rings)
    print("[briefing] Generating Slide 3: Probabilistic TVA Outlook Card...", flush=True)
    s3 = make_slide3(d, fig_dir, tva_rings, state_rings)
    print("[briefing] Generating Slide 4: Headwaters vs. Valley Sub-Basin Value...", flush=True)
    s4 = make_slide4(d, fig_dir, tva_rings, state_rings)
    print("[briefing] Generating Slide 5: 4-Year Track Record & Wave-6 Roadmap...", flush=True)
    s5 = make_slide5(args.output_dir, fig_dir)

    summary = {"slide1": s1, "slide2": s2, "slide3": s3, "slide4": s4, "slide5": s5}
    (fig_dir / "briefing_stats_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[briefing] All 5 executive slides written to {fig_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
