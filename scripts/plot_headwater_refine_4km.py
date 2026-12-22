#!/usr/bin/env python3
"""Generate publication-grade 4 km illustrations for HEADWATER -> REFINE (Option A) outputs.

Zero external plotting dependencies (uses NumPy + h5py/netCDF4 + stdlib PNG/SVG + ImageMagick convert)
so it runs natively on OLCF Lux (`source scripts/lux_env.sh`).

Outputs written to `figures/headwater_refine_20261215/`:
  - fig1_1deg_to_4km_spatial_comparison_20200215.{svg,png}
  - fig2_ensemble_members_and_spread_20200215.{svg,png}
  - fig3_tva_172wk_4km_fan_charts.{svg,png}
  - fig4_all_4_packs_calibration_and_orography.{svg,png}
  - plot_stats_summary.json
"""

from __future__ import annotations

import argparse
import base64
from datetime import date
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any, Callable, Sequence
import zlib
from xml.sax.saxutils import escape

import numpy as np

from scripts.downscale_headwater_option_a import (
    ALL_ARMS,
    DEFAULT_HANDOFF_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TRAINING_DIR,
    DEFAULT_TVA_GEOJSON,
    HORIZON_WINDOWS,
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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIG_DIR = ROOT / "figures/headwater_refine_20261215"
STATES_GEOJSON = ROOT / "assets/boundaries/ne_50m_admin_1_states_provinces.geojson"


# ---------------------------------------------------------------------------
# Pure-Python lossless PNG encoder + colormaps
# ---------------------------------------------------------------------------

def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def rgb_array_to_png_b64(rgb: np.ndarray) -> str:
    """Encode (H, W, 3) uint8 RGB image to base64 PNG string."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = rgb.shape
    if c != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got {rgb.shape}")
    # Prepend filter byte 0 to each scanline
    rows = np.concatenate([np.zeros((h, 1), dtype=np.uint8), rgb.reshape(h, w * 3)], axis=1)
    compressed = zlib.compress(rows.tobytes(), level=6)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def apply_cmap_lut(
    values: np.ndarray,
    vmin: float,
    vmax: float,
    stops: Sequence[tuple[float, tuple[int, int, int]]],
) -> np.ndarray:
    """Vectorized piecewise-linear colormap -> (H, W, 3) uint8 RGB."""
    u = np.clip((np.asarray(values, dtype=np.float32) - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    s_pos = np.array([s[0] for s in stops], dtype=np.float32)
    s_rgb = np.array([s[1] for s in stops], dtype=np.float32)
    out = np.empty((*u.shape, 3), dtype=np.uint8)
    for ch in range(3):
        out[..., ch] = np.clip(np.round(np.interp(u, s_pos, s_rgb[:, ch])), 0, 255).astype(np.uint8)
    return out


CMAP_TEMP = [
    (0.00, (23, 37, 84)),
    (0.18, (37, 99, 235)),
    (0.36, (125, 211, 252)),
    (0.52, (248, 250, 252)),
    (0.68, (253, 224, 71)),
    (0.84, (249, 115, 22)),
    (1.00, (153, 27, 27)),
]

CMAP_PRCP = [
    (0.00, (248, 250, 252)),
    (0.16, (219, 234, 254)),
    (0.34, (125, 211, 252)),
    (0.55, (14, 165, 233)),
    (0.76, (29, 78, 216)),
    (0.90, (49, 46, 129)),
    (1.00, (15, 23, 42)),
]

CMAP_SPREAD = [
    (0.00, (255, 251, 235)),
    (0.28, (253, 224, 71)),
    (0.56, (249, 115, 22)),
    (0.82, (220, 38, 38)),
    (1.00, (88, 28, 135)),
]


def hex_from_stops(val: float, vmin: float, vmax: float, stops: Sequence[tuple[float, tuple[int, int, int]]]) -> str:
    rgb = apply_cmap_lut(np.array([[val]], dtype=np.float32), vmin, vmax, stops)[0, 0]
    return f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"


def convert_svg_to_png(svg_path: Path, png_path: Path, density: int = 160) -> None:
    if shutil.which("convert"):
        subprocess.run(
            ["convert", "-density", str(density), str(svg_path), "-background", "white", "-alpha", "remove", str(png_path)],
            check=True,
        )


# ---------------------------------------------------------------------------
# GeoJSON vector overlay loader
# ---------------------------------------------------------------------------

def load_geojson_rings(path: Path) -> list[np.ndarray]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    features = data["features"] if data.get("type") == "FeatureCollection" else [data]
    rings: list[np.ndarray] = []
    for feat in features:
        geom = feat.get("geometry", feat)
        gtype = geom["type"]
        if gtype == "Polygon":
            for ring in geom["coordinates"]:
                rings.append(np.asarray(ring, dtype=np.float64))
        elif gtype == "MultiPolygon":
            for poly in geom["coordinates"]:
                for ring in poly:
                    rings.append(np.asarray(ring, dtype=np.float64))
    return rings


def draw_map_panel(
    els: list[str],
    clip_id: str,
    px: float,
    py: float,
    pw: float,
    ph: float,
    grid_vals: np.ndarray,
    lat: np.ndarray,
    lon_360: np.ndarray,
    title: str,
    subtitle: str,
    vmin: float,
    vmax: float,
    stops: Sequence[tuple[float, tuple[int, int, int]]],
    tva_rings: Sequence[np.ndarray],
    state_rings: Sequence[np.ndarray],
    lat_ticks: Sequence[float],
    lon_ticks_w: Sequence[float],
    pixelated: bool = False,
    ring_stride: int = 2,
) -> None:
    els.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#F8FAFC" stroke="#CBD5E1" rx="8"/>')
    els.append(f'<text x="{px+12:.1f}" y="{py+22:.1f}" font-family="DejaVu Sans, Arial" font-size="12.0" font-weight="bold" fill="#0F172A">{escape(title)}</text>')
    els.append(f'<text x="{px+12:.1f}" y="{py+38:.1f}" font-family="DejaVu Sans, Arial" font-size="9.8" fill="#475569">{escape(subtitle)}</text>')

    mx0, my0 = px + 44, py + 48
    mw, mh = pw - 58, ph - 72

    # Cell outer edges from centers
    dlat = float(abs(lat[1] - lat[0])) if len(lat) > 1 else 1.0
    dlon = float(abs(lon_360[1] - lon_360[0])) if len(lon_360) > 1 else 1.0
    lat_min, lat_max = float(lat[0]) - 0.5 * dlat, float(lat[-1]) + 0.5 * dlat
    lon_min_w = (float(lon_360[0]) - 0.5 * dlon) - 360.0
    lon_max_w = (float(lon_360[-1]) + 0.5 * dlon) - 360.0

    # North-at-top raster encoded as lossless base64 PNG
    rgb = apply_cmap_lut(grid_vals[::-1, :], vmin, vmax, stops)
    if pixelated:
        # Upscale coarse grids via exact nearest-neighbor block repeat so PNG rasterizers
        # (e.g. ImageMagick convert) keep crisp 1-deg cell edges without anti-aliasing blur.
        scale = max(1, min(12, int(round(384 / max(1, min(rgb.shape[0], rgb.shape[1]))))))
        if scale > 1:
            rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    b64 = rgb_array_to_png_b64(rgb)
    render_attr = ' style="image-rendering:pixelated"' if pixelated else ""
    els.append(f'<defs><clipPath id="{clip_id}"><rect x="{mx0:.1f}" y="{my0:.1f}" width="{mw:.1f}" height="{mh:.1f}"/></clipPath></defs>')
    els.append(
        f'<image x="{mx0:.1f}" y="{my0:.1f}" width="{mw:.1f}" height="{mh:.1f}" '
        f'preserveAspectRatio="none"{render_attr} clip-path="url(#{clip_id})" '
        f'href="data:image/png;base64,{b64}"/>'
    )

    def _draw_rings(rings: Sequence[np.ndarray], stroke: str, width: float, stride: int) -> None:
        els.append(f'<g clip-path="url(#{clip_id})" fill="none" stroke="{stroke}" stroke-width="{width:.2f}" stroke-linejoin="round">')
        for ring in rings:
            rx = ring[:, 0]
            ry = ring[:, 1]
            if rx.max() < lon_min_w or rx.min() > lon_max_w or ry.max() < lat_min or ry.min() > lat_max:
                continue
            if stride > 1 and len(rx) > 40:
                idx = list(range(0, len(rx), stride))
                if idx[-1] != len(rx) - 1:
                    idx.append(len(rx) - 1)
                rx = rx[idx]
                ry = ry[idx]
            xs = mx0 + (rx - lon_min_w) / (lon_max_w - lon_min_w) * mw
            ys = my0 + (lat_max - ry) / (lat_max - lat_min) * mh
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
            els.append(f'<polyline points="{pts}"/>')
        els.append("</g>")

    _draw_rings(state_rings, "#334155", 0.75, max(1, ring_stride))
    _draw_rings(tva_rings, "#F59E0B", 2.0, max(1, ring_stride))

    els.append(f'<rect x="{mx0:.1f}" y="{my0:.1f}" width="{mw:.1f}" height="{mh:.1f}" fill="none" stroke="#1E293B" stroke-width="1.1"/>')

    for lt in lat_ticks:
        if lat_min <= lt <= lat_max:
            yy = my0 + (lat_max - lt) / (lat_max - lat_min) * mh
            els.append(f'<line x1="{mx0-4:.1f}" y1="{yy:.1f}" x2="{mx0:.1f}" y2="{yy:.1f}" stroke="#334155"/>')
            els.append(f'<text x="{mx0-6:.1f}" y="{yy+3.2:.1f}" font-family="DejaVu Sans, Arial" font-size="9.0" fill="#475569" text-anchor="end">{int(round(lt))}N</text>')

    for lw in lon_ticks_w:
        if lon_min_w <= lw <= lon_max_w:
            xx = mx0 + (lw - lon_min_w) / (lon_max_w - lon_min_w) * mw
            els.append(f'<line x1="{xx:.1f}" y1="{my0+mh:.1f}" x2="{xx:.1f}" y2="{my0+mh+4:.1f}" stroke="#334155"/>')
            els.append(f'<text x="{xx:.1f}" y="{my0+mh+14:.1f}" font-family="DejaVu Sans, Arial" font-size="9.0" fill="#475569" text-anchor="middle">{abs(int(round(lw)))}W</text>')


def draw_colorbar(
    els: list[str],
    x: float,
    y: float,
    w: float,
    h: float,
    vmin: float,
    vmax: float,
    stops: Sequence[tuple[float, tuple[int, int, int]]],
    label: str,
    ticks: Sequence[float],
) -> None:
    n_steps = 100
    sw = w / n_steps
    for i in range(n_steps):
        v = vmin + (i + 0.5) / n_steps * (vmax - vmin)
        col = hex_from_stops(v, vmin, vmax, stops)
        els.append(f'<rect x="{x + i*sw:.2f}" y="{y:.1f}" width="{sw+0.4:.2f}" height="{h:.1f}" fill="{col}"/>')
    els.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="#334155" stroke-width="0.9"/>')
    for tv in ticks:
        tx = x + ((tv - vmin) / max(vmax - vmin, 1e-9)) * w
        els.append(f'<line x1="{tx:.1f}" y1="{y+h:.1f}" x2="{tx:.1f}" y2="{y+h+4:.1f}" stroke="#334155"/>')
        els.append(f'<text x="{tx:.1f}" y="{y+h+15:.1f}" font-family="DejaVu Sans, Arial" font-size="9.5" fill="#334155" text-anchor="middle">{tv:g}</text>')
    els.append(f'<text x="{x + w/2:.1f}" y="{y-6:.1f}" font-family="DejaVu Sans, Arial" font-size="10.5" font-weight="bold" fill="#0F172A" text-anchor="middle">{escape(label)}</text>')


def _grad_sharpness(field: np.ndarray) -> float:
    dx = np.abs(np.diff(field, axis=1)).mean()
    dy = np.abs(np.diff(field, axis=0)).mean()
    return float(0.5 * (dx + dy))


def _load_h5_slice(nc_path: Path, var: str, slc: Any) -> np.ndarray:
    try:
        from netCDF4 import Dataset  # type: ignore

        with Dataset(nc_path, "r") as ds:
            return np.asarray(ds.variables[var][slc], dtype=np.float32)
    except ImportError:
        import h5py  # type: ignore

        with h5py.File(nc_path, "r") as f:
            return np.asarray(f[var][slc], dtype=np.float32)


def _load_issues(nc_path: Path) -> list[str]:
    raw, _ = read_nc_variable(nc_path, "issue_date")
    return [b"".join(row.tolist()).decode("ascii").strip() for row in raw]


# ---------------------------------------------------------------------------
# Figure 1: 1-deg HEADWATER -> 4 km REFINE (2020-02-15, Days 15-28)
# ---------------------------------------------------------------------------

def make_fig1(
    out_dir: Path,
    fig_dir: Path,
    handoff_dir: Path,
    training_dir: Path,
    tva_rings: Sequence[np.ndarray],
    state_rings: Sequence[np.ndarray],
) -> dict[str, Any]:
    nc_path = out_dir / "headwater_refine_4km_d15_28_e3sm_ft.nc"
    issues = _load_issues(nc_path)
    t_idx = issues.index("2020-02-15")

    lat_4km, _ = read_nc_variable(nc_path, "lat")
    lon_4km, _ = read_nc_variable(nc_path, "lon")
    tva_w_4km, _ = read_nc_variable(nc_path, "tva_w_4km")
    tva_prcp_tot_m, _ = read_nc_variable(nc_path, "tva_prcp_total_mm_members")
    order = np.argsort(tva_prcp_tot_m[t_idx])
    m_p50 = int(order[16])

    tmean_4km_p50 = _load_h5_slice(nc_path, "tmean", (t_idx, m_p50))
    prcp_4km_p50 = _load_h5_slice(nc_path, "prcp", (t_idx, m_p50)) * 14.0  # 14-day cumulative mm

    # Reconstruct exact Option-A 1-deg input for m_p50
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

    win_dates = target_window_dates("2020-02-15", 15, 28)
    clim_w_hw = window_climatology(clim_cal, win_dates)[:, HW_ROW_START:HW_ROW_STOP, HW_COL_START:HW_COL_STOP]
    anom_t_rg = regrid_bilinear_2d(ens_m[0], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
    anom_p_rg = regrid_bilinear_2d(ens_m[1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
    refs_p_rg = regrid_bilinear_2d(refs_i[1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
    inp_1deg = synthesize_option_a_inputs(clim_w_hw, anom_t_rg, anom_p_rg, refs_p_rg, window_days=14, precip_mode="daymet_anom")
    tmean_1deg_p50 = 0.5 * (inp_1deg[0] + inp_1deg[1])
    prcp_1deg_p50 = inp_1deg[2] * 14.0

    # TVA zoom slice (31.5..38.5 N, -91.5..-80.5 W -> 268.5..279.5 E)
    zr = np.where((lat_4km >= 31.5) & (lat_4km <= 38.5))[0]
    zc = np.where((lon_4km >= 268.5) & (lon_4km <= 279.5))[0]
    lat_z, lon_z = lat_4km[zr], lon_4km[zc]
    tmean_z = tmean_4km_p50[np.ix_(zr, zc)]
    prcp_z = prcp_4km_p50[np.ix_(zr, zc)]

    tva_tmean_val = float(np.sum(tmean_4km_p50 * tva_w_4km))
    tva_prcp_val = float(np.sum(prcp_4km_p50 * tva_w_4km))

    W, H = 1380, 820
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<rect width="{W}" height="74" fill="#0F172A"/>',
        '<text x="26" y="30" font-family="DejaVu Sans, Arial" font-size="19" font-weight="bold" fill="#FFFFFF">HEADWATER (1 deg) to REFINE (1/24 deg, ~4 km) Downscaling — Issue 2020-02-15 (Days 15-28)</text>',
        f'<text x="26" y="53" font-family="DejaVu Sans, Arial" font-size="12" fill="#CBD5E1">Pack: headwater_refine_4km_d15_28_e3sm_ft.nc | P50 Representative Member #{m_p50:02d} (Option A) | Gold Outline = TVA Power Service Area (11,378 4 km cells)</text>',
    ]

    pw, ph = 432, 300
    xs = [24, 474, 924]
    y_t, y_p = 92, 454

    draw_map_panel(
        els, "f1_t1", xs[0], y_t, pw, ph, tmean_1deg_p50, lat_1deg_hw, lon_1deg_hw,
        "A. Input 1-deg HEADWATER (Option A) — tmean",
        f"Coarse 32x40 grid (|grad| = {_grad_sharpness(tmean_1deg_p50):.2f} C/cell)",
        -12.0, 26.0, CMAP_TEMP, tva_rings, state_rings, [25, 35, 45], [-100, -85, -70],
        pixelated=True, ring_stride=4,
    )
    draw_map_panel(
        els, "f1_t2", xs[1], y_t, pw, ph, tmean_4km_p50, lat_4km, lon_4km,
        "B. Downscaled 4 km REFINE — Eastern US tmean",
        f"768x960 grid (24x cascade) | TVA mean = {tva_tmean_val:.2f} C",
        -12.0, 26.0, CMAP_TEMP, tva_rings, state_rings, [25, 35, 45], [-100, -85, -70],
        pixelated=False, ring_stride=4,
    )
    draw_map_panel(
        els, "f1_t3", xs[2], y_t, pw, ph, tmean_z, lat_z, lon_z,
        "C. TVA & Appalachian Zoom (4 km) — tmean",
        f"Resolves Blue Ridge / Smoky Mtn cooling ({tmean_z.min():.1f} to {tmean_z.max():.1f} C)",
        2.0, 20.0, CMAP_TEMP, tva_rings, state_rings, [32, 34, 36, 38], [-90, -87, -84, -81],
        pixelated=False, ring_stride=1,
    )

    draw_colorbar(els, 150, 412, 620, 13, -12.0, 26.0, CMAP_TEMP, "Panels A & B: 14-Day Mean 2m Temperature (degC)", [-10, -5, 0, 5, 10, 15, 20, 25])
    draw_colorbar(els, 955, 412, 370, 13, 2.0, 20.0, CMAP_TEMP, "Panel C (TVA Zoom): tmean (degC)", [2, 5, 8, 11, 14, 17, 20])

    draw_map_panel(
        els, "f1_p1", xs[0], y_p, pw, ph, prcp_1deg_p50, lat_1deg_hw, lon_1deg_hw,
        "D. Input 1-deg HEADWATER (Option A) — 14d Precip",
        f"Coarse 32x40 grid (14-day cumulative total, mm)",
        0.0, 140.0, CMAP_PRCP, tva_rings, state_rings, [25, 35, 45], [-100, -85, -70],
        pixelated=True, ring_stride=4,
    )
    draw_map_panel(
        els, "f1_p2", xs[1], y_p, pw, ph, prcp_4km_p50, lat_4km, lon_4km,
        "E. Downscaled 4 km REFINE — Eastern US 14d Precip",
        f"768x960 grid | TVA area-weighted mean = {tva_prcp_val:.1f} mm",
        0.0, 140.0, CMAP_PRCP, tva_rings, state_rings, [25, 35, 45], [-100, -85, -70],
        pixelated=False, ring_stride=4,
    )
    draw_map_panel(
        els, "f1_p3", xs[2], y_p, pw, ph, prcp_z, lat_z, lon_z,
        "F. TVA & Appalachian Zoom (4 km) — 14d Precip",
        f"Orographic enhancement over S. Appalachians (max {prcp_z.max():.0f} mm)",
        0.0, 140.0, CMAP_PRCP, tva_rings, state_rings, [32, 34, 36, 38], [-90, -87, -84, -81],
        pixelated=False, ring_stride=1,
    )

    draw_colorbar(els, 360, 774, 660, 13, 0.0, 140.0, CMAP_PRCP, "Panels D, E & F: 14-Day Cumulative Precipitation (mm)", [0, 20, 40, 60, 80, 100, 120, 140])

    els.append("</svg>")
    svg_p = fig_dir / "fig1_1deg_to_4km_spatial_comparison_20200215.svg"
    png_p = fig_dir / "fig1_1deg_to_4km_spatial_comparison_20200215.png"
    svg_p.write_text("\n".join(els), encoding="utf-8")
    convert_svg_to_png(svg_p, png_p)
    return {
        "issue": "2020-02-15",
        "member_p50": m_p50,
        "tva_tmean_degC": round(tva_tmean_val, 2),
        "tva_prcp_14d_mm": round(tva_prcp_val, 1),
        "tva_zoom_tmean_range_degC": [round(float(tmean_z.min()), 2), round(float(tmean_z.max()), 2)],
        "tva_zoom_prcp_14d_max_mm": round(float(prcp_z.max()), 1),
    }


# ---------------------------------------------------------------------------
# Figure 2: 4 km Member-First Ensemble Scenarios & Spatial Spread (TVA Zoom)
# ---------------------------------------------------------------------------

def make_fig2(
    out_dir: Path,
    fig_dir: Path,
    tva_rings: Sequence[np.ndarray],
    state_rings: Sequence[np.ndarray],
) -> dict[str, Any]:
    nc_path = out_dir / "headwater_refine_4km_d15_28_e3sm_ft.nc"
    issues = _load_issues(nc_path)
    t_idx = issues.index("2020-02-15")

    lat_4km, _ = read_nc_variable(nc_path, "lat")
    lon_4km, _ = read_nc_variable(nc_path, "lon")
    tva_prcp_tot_m, _ = read_nc_variable(nc_path, "tva_prcp_total_mm_members")
    order = np.argsort(tva_prcp_tot_m[t_idx])
    m_p10, m_p50, m_p90 = int(order[3]), int(order[16]), int(order[28])

    zr = np.where((lat_4km >= 31.5) & (lat_4km <= 38.5))[0]
    zc = np.where((lon_4km >= 268.5) & (lon_4km <= 279.5))[0]
    lat_z, lon_z = lat_4km[zr], lon_4km[zc]
    r0, r1 = int(zr[0]), int(zr[-1]) + 1
    c0, c1 = int(zc[0]), int(zc[-1]) + 1

    # Load all 32 members only over the TVA zoom box (fast!)
    prcp_all_z = _load_h5_slice(nc_path, "prcp", (t_idx, slice(None), slice(r0, r1), slice(c0, c1))) * 14.0
    tmean_all_z = _load_h5_slice(nc_path, "tmean", (t_idx, slice(None), slice(r0, r1), slice(c0, c1)))

    prcp_mean_z = prcp_all_z.mean(axis=0)
    prcp_spread_z = np.quantile(prcp_all_z, 0.90, axis=0) - np.quantile(prcp_all_z, 0.10, axis=0)
    tmean_spread_z = np.quantile(tmean_all_z, 0.90, axis=0) - np.quantile(tmean_all_z, 0.10, axis=0)

    g_mem = float(np.mean([_grad_sharpness(prcp_all_z[m]) for m in range(32)]))
    g_mean = _grad_sharpness(prcp_mean_z)

    W, H = 1380, 820
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<rect width="{W}" height="74" fill="#0F172A"/>',
        '<text x="26" y="30" font-family="DejaVu Sans, Arial" font-size="19" font-weight="bold" fill="#FFFFFF">4 km Member-First Ensemble Scenarios &amp; Uncertainty Maps Over TVA (Issue 2020-02-15, Days 15-28)</text>',
        f'<text x="26" y="53" font-family="DejaVu Sans, Arial" font-size="12" fill="#CBD5E1">All M=32 Members Downscaled Individually | Single-Member 4 km Precip Sharpness = {g_mem:.2f} vs Ensemble Mean = {g_mean:.2f} mm/cell (+{100*(g_mem/max(g_mean,1e-6)-1):.0f}% sharper)</text>',
    ]

    pw, ph = 432, 300
    xs = [24, 474, 924]
    y1, y2 = 92, 454

    draw_map_panel(
        els, "f2_a", xs[0], y1, pw, ph, prcp_all_z[m_p10], lat_z, lon_z,
        f"A. Member #{m_p10:02d} — P10 Dry Scenario (TVA = {tva_prcp_tot_m[t_idx, m_p10]:.1f} mm)",
        "Coherent 4 km realization (modest rain band)",
        0.0, 160.0, CMAP_PRCP, tva_rings, state_rings, [32, 34, 36, 38], [-90, -87, -84, -81], ring_stride=1,
    )
    draw_map_panel(
        els, "f2_b", xs[1], y1, pw, ph, prcp_all_z[m_p50], lat_z, lon_z,
        f"B. Member #{m_p50:02d} — P50 Median Scenario (TVA = {tva_prcp_tot_m[t_idx, m_p50]:.1f} mm)",
        "Coherent 4 km realization (typical wet late-winter flow)",
        0.0, 160.0, CMAP_PRCP, tva_rings, state_rings, [32, 34, 36, 38], [-90, -87, -84, -81], ring_stride=1,
    )
    draw_map_panel(
        els, "f2_c", xs[2], y1, pw, ph, prcp_all_z[m_p90], lat_z, lon_z,
        f"C. Member #{m_p90:02d} — P90 Wet Scenario (TVA = {tva_prcp_tot_m[t_idx, m_p90]:.1f} mm)",
        "Heavy Appalachian storm tail for reservoir flood stress test",
        0.0, 160.0, CMAP_PRCP, tva_rings, state_rings, [32, 34, 36, 38], [-90, -87, -84, -81], ring_stride=1,
    )

    draw_colorbar(els, 340, 412, 700, 13, 0.0, 160.0, CMAP_PRCP, "Panels A, B, C & D: 4 km 14-Day Cumulative Precipitation (mm)", [0, 20, 40, 60, 80, 100, 120, 140, 160])

    draw_map_panel(
        els, "f2_d", xs[0], y2, pw, ph, prcp_mean_z, lat_z, lon_z,
        f"D. 32-Member Ensemble Mean 4 km Precip (TVA = {tva_prcp_tot_m[t_idx].mean():.1f} mm)",
        f"Smooths storm extremes (|grad| = {g_mean:.2f} vs {g_mem:.2f} single-member)",
        0.0, 160.0, CMAP_PRCP, tva_rings, state_rings, [32, 34, 36, 38], [-90, -87, -84, -81], ring_stride=1,
    )
    draw_map_panel(
        els, "f2_e", xs[1], y2, pw, ph, prcp_spread_z, lat_z, lon_z,
        "E. 4 km Precip Uncertainty Range (P90 - P10, mm)",
        f"Highlights storm placement spread along S. Appalachians (max {prcp_spread_z.max():.0f} mm)",
        0.0, 130.0, CMAP_SPREAD, tva_rings, state_rings, [32, 34, 36, 38], [-90, -87, -84, -81], ring_stride=1,
    )
    draw_map_panel(
        els, "f2_f", xs[2], y2, pw, ph, tmean_spread_z, lat_z, lon_z,
        "F. 4 km Temperature Uncertainty Range (P90 - P10, degC)",
        f"Mean spread across TVA zoom = {tmean_spread_z.mean():.2f} C (range {tmean_spread_z.min():.1f}-{tmean_spread_z.max():.1f} C)",
        2.0, 7.5, CMAP_SPREAD, tva_rings, state_rings, [32, 34, 36, 38], [-90, -87, -84, -81], ring_stride=1,
    )

    draw_colorbar(els, 495, 774, 390, 13, 0.0, 130.0, CMAP_SPREAD, "Panel E: Precip P90 - P10 (mm)", [0, 30, 60, 90, 120])
    draw_colorbar(els, 955, 774, 370, 13, 2.0, 7.5, CMAP_SPREAD, "Panel F: tmean P90 - P10 (degC)", [2, 3, 4, 5, 6, 7])

    els.append("</svg>")
    svg_p = fig_dir / "fig2_ensemble_members_and_spread_20200215.svg"
    png_p = fig_dir / "fig2_ensemble_members_and_spread_20200215.png"
    svg_p.write_text("\n".join(els), encoding="utf-8")
    convert_svg_to_png(svg_p, png_p)
    return {
        "m_p10": m_p10,
        "m_p50": m_p50,
        "m_p90": m_p90,
        "tva_p10_prcp_mm": round(float(tva_prcp_tot_m[t_idx, m_p10]), 1),
        "tva_p50_prcp_mm": round(float(tva_prcp_tot_m[t_idx, m_p50]), 1),
        "tva_p90_prcp_mm": round(float(tva_prcp_tot_m[t_idx, m_p90]), 1),
        "grad_single_member_4km": round(g_mem, 3),
        "grad_ens_mean_4km": round(g_mean, 3),
    }


# ---------------------------------------------------------------------------
# Figure 3: 172-Week (2019-2022) 4 km TVA Member-First Fan Charts
# ---------------------------------------------------------------------------

def _draw_fan_panel(
    els: list[str],
    px: float,
    py: float,
    pw: float,
    ph: float,
    issues: Sequence[str],
    q: np.ndarray,
    mean_s: np.ndarray,
    obs_s: np.ndarray,
    ymin: float,
    ymax: float,
    ystep: float,
    ylabel: str,
    title: str,
    subtitle: str,
    fill_outer: str,
    fill_inner: str,
    line_mean: str,
) -> None:
    els.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#F8FAFC" stroke="#CBD5E1" rx="8"/>')
    els.append(f'<text x="{px+16:.1f}" y="{py+24:.1f}" font-family="DejaVu Sans, Arial" font-size="13.0" font-weight="bold" fill="#0F172A">{escape(title)}</text>')
    els.append(f'<text x="{px+16:.1f}" y="{py+41:.1f}" font-family="DejaVu Sans, Arial" font-size="10.2" fill="#475569">{escape(subtitle)}</text>')

    gx0, gy0 = px + 56, py + 54
    gx1, gy1 = px + pw - 20, py + ph - 32
    gw, gh = gx1 - gx0, gy1 - gy0
    dates = [date.fromisoformat(s) for s in issues]
    n = len(dates)
    d_start = date(2019, 1, 1)
    d_end = date(2022, 12, 1)
    total_days = float((d_end - d_start).days)

    def x_of_date(d: date) -> float:
        return gx0 + ((d - d_start).days / total_days) * gw

    def x_of(i: int) -> float:
        return x_of_date(dates[i])

    def y_of(v: float) -> float:
        vc = max(ymin, min(ymax, float(v)))
        return gy1 - ((vc - ymin) / max(ymax - ymin, 1e-9)) * gh

    # Identify contiguous weekly segments and archive gaps (> 14 days between consecutive issues)
    segments: list[list[int]] = [[0]]
    gaps: list[tuple[date, date]] = []
    for i in range(1, n):
        if (dates[i] - dates[i - 1]).days > 14:
            gaps.append((dates[i - 1], dates[i]))
            segments.append([i])
        else:
            segments[-1].append(i)

    # Shade HEADWATER source archive gaps subtly behind grid/data
    for g0, g1 in gaps:
        xg0, xg1 = x_of_date(g0), x_of_date(g1)
        els.append(f'<rect x="{xg0:.1f}" y="{gy0:.1f}" width="{max(1.0, xg1 - xg0):.1f}" height="{gh:.1f}" fill="#E2E8F0" fill-opacity="0.55"/>')
        if (xg1 - xg0) >= 48.0:
            xm = 0.5 * (xg0 + xg1)
            els.append(f'<text x="{xm:.1f}" y="{gy0 + gh/2 - 5:.1f}" font-family="DejaVu Sans, Arial" font-size="8.8" font-weight="bold" fill="#64748B" text-anchor="middle">Archive</text>')
            els.append(f'<text x="{xm:.1f}" y="{gy0 + gh/2 + 7:.1f}" font-family="DejaVu Sans, Arial" font-size="8.8" font-weight="bold" fill="#64748B" text-anchor="middle">gap</text>')

    tv = ymin
    while tv <= ymax + 1e-6:
        yy = y_of(tv)
        els.append(f'<line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx1:.1f}" y2="{yy:.1f}" stroke="#E2E8F0"/>')
        els.append(f'<text x="{gx0-7:.1f}" y="{yy+3.2:.1f}" font-family="DejaVu Sans, Arial" font-size="9.2" fill="#475569" text-anchor="end">{tv:g}</text>')
        tv += ystep

    for yr in (2019, 2020, 2021, 2022):
        xx = x_of_date(date(yr, 1, 1))
        els.append(f'<line x1="{xx:.1f}" y1="{gy0:.1f}" x2="{xx:.1f}" y2="{gy1:.1f}" stroke="#CBD5E1" stroke-dasharray="3,3"/>')
        els.append(f'<text x="{xx+5:.1f}" y="{gy1+15:.1f}" font-family="DejaVu Sans, Arial" font-size="9.8" font-weight="bold" fill="#334155">{yr}</text>')

    for seg in segments:
        if len(seg) < 2:
            continue
        pts_out = [f"{x_of(i):.1f},{y_of(q[i, 4]):.1f}" for i in seg] + [
            f"{x_of(i):.1f},{y_of(q[i, 0]):.1f}" for i in reversed(seg)
        ]
        els.append(f'<polygon points="{" ".join(pts_out)}" fill="{fill_outer}" fill-opacity="0.72"/>')

        pts_in = [f"{x_of(i):.1f},{y_of(q[i, 3]):.1f}" for i in seg] + [
            f"{x_of(i):.1f},{y_of(q[i, 1]):.1f}" for i in reversed(seg)
        ]
        els.append(f'<polygon points="{" ".join(pts_in)}" fill="{fill_inner}" fill-opacity="0.58"/>')

        m_pts = " ".join(f"{x_of(i):.1f},{y_of(mean_s[i]):.1f}" for i in seg)
        els.append(f'<polyline points="{m_pts}" fill="none" stroke="{line_mean}" stroke-width="2.0"/>')

        o_pts = " ".join(f"{x_of(i):.1f},{y_of(obs_s[i]):.1f}" for i in seg)
        els.append(f'<polyline points="{o_pts}" fill="none" stroke="#B91C1C" stroke-width="1.4"/>')

    els.append(f'<rect x="{gx0:.1f}" y="{gy0:.1f}" width="{gw:.1f}" height="{gh:.1f}" fill="none" stroke="#334155" stroke-width="1"/>')
    els.append(f'<text x="{px+15:.1f}" y="{gy0+gh/2:.1f}" font-family="DejaVu Sans, Arial" font-size="9.8" fill="#334155" transform="rotate(-90 {px+15:.1f} {gy0+gh/2:.1f})" text-anchor="middle">{escape(ylabel)}</text>')


def make_fig3(out_dir: Path, fig_dir: Path) -> None:
    nc28 = out_dir / "headwater_refine_4km_d15_28_e3sm_ft.nc"
    nc44 = out_dir / "headwater_refine_4km_d15_44_e3sm_ft.nc"
    iss28 = _load_issues(nc28)
    iss44 = _load_issues(nc44)

    def _read_pack(ncp: Path) -> dict[str, np.ndarray]:
        tm_m, _ = read_nc_variable(ncp, "tva_tmean_members")
        tm_q, _ = read_nc_variable(ncp, "tva_tmean_quantiles")
        tm_o, _ = read_nc_variable(ncp, "tva_obs_tmean")
        pr_m, _ = read_nc_variable(ncp, "tva_prcp_total_mm_members")
        pr_q, _ = read_nc_variable(ncp, "tva_prcp_total_mm_quantiles")
        pr_o, _ = read_nc_variable(ncp, "tva_obs_prcp_total_mm")
        return {
            "tm_mean": tm_m.mean(axis=1), "tm_q": tm_q, "tm_obs": tm_o,
            "pr_mean": pr_m.mean(axis=1), "pr_q": pr_q, "pr_obs": pr_o,
            "tm_cov": float(np.mean((tm_o >= tm_q[:, 0]) & (tm_o <= tm_q[:, 4])) * 100.0),
            "pr_cov": float(np.mean((pr_o >= pr_q[:, 0]) & (pr_o <= pr_q[:, 4])) * 100.0),
            "tm_mae": float(np.mean(np.abs(tm_m.mean(axis=1) - tm_o))),
            "pr_mae": float(np.mean(np.abs(pr_m.mean(axis=1) - pr_o))),
        }

    s28 = _read_pack(nc28)
    s44 = _read_pack(nc44)

    W, H = 1380, 720
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<rect width="{W}" height="72" fill="#0F172A"/>',
        '<text x="26" y="30" font-family="DejaVu Sans, Arial" font-size="19" font-weight="bold" fill="#FFFFFF">4 km TVA Basin-Integrated Forecast Ranges Across 172 Weekly Issues (2019-2022, E3SM-FT)</text>',
        '<text x="26" y="52" font-family="DejaVu Sans, Arial" font-size="12" fill="#CBD5E1">Member-First Integration Over All 11,378 4 km TVA Cells Before Computing [P10, P25, P75, P90] Bands (Red = Option-A Downscaled ERA5 Obs)</text>',
    ]

    pw, ph = 656, 276
    _draw_fan_panel(
        els, 24, 88, pw, ph, iss28, s28["tm_q"], s28["tm_mean"], s28["tm_obs"],
        -2.0, 30.0, 6.0, "TVA tmean (degC)",
        "A. Days 15-28 (14-Day) TVA 4 km Temperature (tmean)",
        f"80% [P10, P90] Coverage = {s28['tm_cov']:.1f}% (Nominal 80%) | Ens-Mean MAE = {s28['tm_mae']:.2f} C",
        "#FED7AA", "#FB923C", "#C2410C",
    )
    _draw_fan_panel(
        els, 700, 88, pw, ph, iss44, s44["tm_q"], s44["tm_mean"], s44["tm_obs"],
        -2.0, 30.0, 6.0, "TVA tmean (degC)",
        "B. Days 15-44 (30-Day) TVA 4 km Temperature (tmean)",
        f"80% [P10, P90] Coverage = {s44['tm_cov']:.1f}% (Nominal 80%) | Ens-Mean MAE = {s44['tm_mae']:.2f} C",
        "#FED7AA", "#FB923C", "#C2410C",
    )
    _draw_fan_panel(
        els, 24, 382, pw, ph, iss28, s28["pr_q"], s28["pr_mean"], s28["pr_obs"],
        0.0, 180.0, 40.0, "TVA 14d Precip (mm)",
        "C. Days 15-28 (14-Day) TVA 4 km Cumulative Precipitation",
        f"80% [P10, P90] Coverage = {s28['pr_cov']:.1f}% | Ens-Mean MAE = {s28['pr_mae']:.1f} mm",
        "#BAE6FD", "#38BDF8", "#0369A1",
    )
    _draw_fan_panel(
        els, 700, 382, pw, ph, iss44, s44["pr_q"], s44["pr_mean"], s44["pr_obs"],
        0.0, 320.0, 60.0, "TVA 30d Precip (mm)",
        "D. Days 15-44 (30-Day) TVA 4 km Cumulative Precipitation",
        f"80% [P10, P90] Coverage = {s44['pr_cov']:.1f}% | Ens-Mean MAE = {s44['pr_mae']:.1f} mm",
        "#BAE6FD", "#38BDF8", "#0369A1",
    )

    ly = 692
    els.append(f'<rect x="75" y="{ly-11}" width="20" height="12" fill="#FED7AA" stroke="#FDBA74"/><text x="101" y="{ly-1}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#0F172A">tmean P10-P90 / P25-P75</text>')
    els.append(f'<rect x="285" y="{ly-11}" width="20" height="12" fill="#BAE6FD" stroke="#7DD3FC"/><text x="311" y="{ly-1}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#0F172A">prcp P10-P90 / P25-P75</text>')
    els.append(f'<line x1="485" y1="{ly-5}" x2="513" y2="{ly-5}" stroke="#0369A1" stroke-width="2.4"/><text x="521" y="{ly-1}" font-family="DejaVu Sans, Arial" font-size="10.5" font-weight="bold" fill="#0F172A">32-Member Ensemble Mean</text>')
    els.append(f'<line x1="720" y1="{ly-5}" x2="748" y2="{ly-5}" stroke="#B91C1C" stroke-width="2.0"/><text x="756" y="{ly-1}" font-family="DejaVu Sans, Arial" font-size="10.5" font-weight="bold" fill="#B91C1C">Option-A Downscaled ERA5 Obs</text>')
    els.append(f'<rect x="995" y="{ly-11}" width="20" height="12" fill="#E2E8F0" stroke="#CBD5E1"/><text x="1021" y="{ly-1}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#475569">HEADWATER source archive gap</text>')

    els.append("</svg>")
    svg_p = fig_dir / "fig3_tva_172wk_4km_fan_charts.svg"
    png_p = fig_dir / "fig3_tva_172wk_4km_fan_charts.png"
    svg_p.write_text("\n".join(els), encoding="utf-8")
    convert_svg_to_png(svg_p, png_p)


# ---------------------------------------------------------------------------
# Figure 4: All 4 Packs Calibration Summary + 4 km Terrain Lapse-Rate Check
# ---------------------------------------------------------------------------

def make_fig4(out_dir: Path, fig_dir: Path) -> dict[str, Any]:
    manifest = json.loads((out_dir / "manifest_v1.json").read_text(encoding="utf-8"))
    packs = manifest["packs"]

    # Terrain lapse-rate check on 2020-02-15 P50 member inside TVA mask (11,378 cells)
    nc28 = out_dir / "headwater_refine_4km_d15_28_e3sm_ft.nc"
    issues = _load_issues(nc28)
    t_idx = issues.index("2020-02-15")
    tva_mask, _ = read_nc_variable(nc28, "tva_mask")
    elev_4km, _ = read_nc_variable(nc28, "elevation_4km")
    tva_prcp_tot_m, _ = read_nc_variable(nc28, "tva_prcp_total_mm_members")
    m_p50 = int(np.argsort(tva_prcp_tot_m[t_idx])[16])
    tmean_4km = _load_h5_slice(nc28, "tmean", (t_idx, m_p50))

    mask_b = tva_mask.astype(bool)
    e_tva = elev_4km[mask_b].astype(np.float64)
    t_tva = tmean_4km[mask_b].astype(np.float64)
    slope, intercept = np.polyfit(e_tva / 1000.0, t_tva, 1)  # degC per km
    r_et = float(np.corrcoef(e_tva, t_tva)[0, 1])

    # Bin by 100 m elevation bands
    bins = np.arange(50.0, 1650.0, 100.0)
    b_x, b_med, b_p10, b_p90, b_cnt = [], [], [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (e_tva >= lo) & (e_tva < hi)
        if sel.sum() >= 15:
            b_x.append(0.5 * (lo + hi))
            b_med.append(float(np.median(t_tva[sel])))
            b_p10.append(float(np.quantile(t_tva[sel], 0.10)))
            b_p90.append(float(np.quantile(t_tva[sel], 0.90)))
            b_cnt.append(int(sel.sum()))

    W, H = 1380, 560
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<rect width="{W}" height="72" fill="#0F172A"/>',
        '<text x="26" y="30" font-family="DejaVu Sans, Arial" font-size="19" font-weight="bold" fill="#FFFFFF">4-Pack Calibration Summary &amp; 4 km Appalachian Terrain Lapse-Rate Verification</text>',
        '<text x="26" y="52" font-family="DejaVu Sans, Arial" font-size="12" fill="#CBD5E1">Comparing All 4 Completed 4 km Packs (22,016 Ensemble Realizations) and Physical Elevation-Temperature Structure Over TVA</text>',
    ]

    # Left Panel: Grouped Bar Chart of 80% [P10, P90] Coverage across all 4 packs
    lx, ly, lw, lh = 24, 90, 650, 444
    els.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#F8FAFC" stroke="#CBD5E1" rx="8"/>')
    els.append(f'<text x="{lx+16}" y="{ly+26}" font-family="DejaVu Sans, Arial" font-size="13.5" font-weight="bold" fill="#0F172A">A. TVA 4 km 80% [P10, P90] Empirical Coverage Across All 4 Packs</text>')
    els.append(f'<text x="{lx+16}" y="{ly+44}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#475569">172 Weekly Issues (2019-2022) | Dashed Line = Ideal Nominal 80.0% Coverage</text>')

    bx0, by0, bx1, by1 = lx + 60, ly + 72, lx + lw - 24, ly + 356
    ymax_cov = 100.0
    for tv in (0, 20, 40, 60, 80, 100):
        yy = by1 - (tv / ymax_cov) * (by1 - by0)
        if tv != 80:
            els.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="#E2E8F0"/>')
        els.append(f'<text x="{bx0-8}" y="{yy+3.5:.1f}" font-family="DejaVu Sans, Arial" font-size="9.5" fill="#475569" text-anchor="end">{tv}%</text>')

    slot = (bx1 - bx0) / len(packs)
    bw = 44
    for i, pk in enumerate(packs):
        cx = bx0 + (i + 0.5) * slot
        hc = pk["tva_4km_hindcast_check"]
        tc, pc = hc["tmean_p10_p90_coverage_pct"], hc["prcp_p10_p90_coverage_pct"]
        y_tc = by1 - (tc / ymax_cov) * (by1 - by0)
        y_pc = by1 - (pc / ymax_cov) * (by1 - by0)
        els.append(f'<rect x="{cx-bw-4:.1f}" y="{y_tc:.1f}" width="{bw}" height="{by1-y_tc:.1f}" fill="#EA580C" rx="3"/>')
        els.append(f'<text x="{cx-bw/2-4:.1f}" y="{y_tc+18:.1f}" font-family="DejaVu Sans, Arial" font-size="9.8" font-weight="bold" fill="#FFFFFF" text-anchor="middle">{tc:.1f}%</text>')
        els.append(f'<rect x="{cx+4:.1f}" y="{y_pc:.1f}" width="{bw}" height="{by1-y_pc:.1f}" fill="#0284C7" rx="3"/>')
        els.append(f'<text x="{cx+bw/2+4:.1f}" y="{y_pc+18:.1f}" font-family="DejaVu Sans, Arial" font-size="9.8" font-weight="bold" fill="#FFFFFF" text-anchor="middle">{pc:.1f}%</text>')
        lbl1 = pk["arm"].replace("_e3sm_ft", "\nE3SM-FT").replace("_era5_ctrl", "\nERA5-Ctrl").replace("d15_", "Days 15-")
        for li, line in enumerate(lbl1.split("\n")):
            els.append(f'<text x="{cx:.1f}" y="{by1+17+li*13:.1f}" font-family="DejaVu Sans, Arial" font-size="10.0" font-weight="bold" fill="#1E293B" text-anchor="middle">{escape(line)}</text>')
        els.append(f'<text x="{cx:.1f}" y="{by1+46:.1f}" font-family="DejaVu Sans, Arial" font-size="8.8" fill="#475569" text-anchor="middle">MAE {hc["tmean_ens_mean_mae_degC"]:.2f}C / {hc["prcp_ens_mean_mae_mm"]:.1f}mm</text>')

    # Draw nominal 80% reference line clearly across plot (all bar labels sit below 79.2%)
    y80 = by1 - (80.0 / ymax_cov) * (by1 - by0)
    els.append(f'<line x1="{bx0}" y1="{y80:.1f}" x2="{bx1}" y2="{y80:.1f}" stroke="#0F172A" stroke-width="1.4" stroke-dasharray="5,4"/>')
    els.append(f'<rect x="{bx1-86}" y="{y80-17:.1f}" width="84" height="14" fill="#F8FAFC" fill-opacity="0.90" rx="2"/>')
    els.append(f'<text x="{bx1-4}" y="{y80-6.5:.1f}" font-family="DejaVu Sans, Arial" font-size="8.8" font-weight="bold" fill="#0F172A" text-anchor="end">80% nominal</text>')
    els.append(f'<line x1="{bx0}" y1="{by1:.1f}" x2="{bx1}" y2="{by1:.1f}" stroke="#334155" stroke-width="1.0"/>')

    els.append(f'<rect x="{lx+165}" y="{ly+416}" width="14" height="12" fill="#EA580C" rx="2"/><text x="{lx+185}" y="{ly+426}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#0F172A">4 km TVA tmean Coverage</text>')
    els.append(f'<rect x="{lx+375}" y="{ly+416}" width="14" height="12" fill="#0284C7" rx="2"/><text x="{lx+395}" y="{ly+426}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#0F172A">4 km TVA Precip Coverage</text>')

    # Right Panel: 4 km Elevation vs Temperature Profile over TVA (11,378 cells)
    rx, ry, rw, rh = 698, 90, 658, 444
    els.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#F8FAFC" stroke="#CBD5E1" rx="8"/>')
    els.append(f'<text x="{rx+16}" y="{ry+26}" font-family="DejaVu Sans, Arial" font-size="13.5" font-weight="bold" fill="#0F172A">B. Physical Terrain Check: 4 km Elevation vs. tmean Across TVA</text>')
    els.append(f'<text x="{rx+16}" y="{ry+44}" font-family="DejaVu Sans, Arial" font-size="10.5" fill="#475569">Issue 2020-02-15 Member #{m_p50:02d} (11,378 4 km TVA Cells) | Linear Lapse Rate = {slope:.2f} C/km (r = {r_et:.3f})</text>')

    gx0, gy0, gx1, gy1 = rx + 62, ry + 72, rx + rw - 28, ry + 372
    xmin, xmax = 0.0, 1600.0
    ymin, ymax = 1.0, 16.0

    def x_e(v: float) -> float:
        return gx0 + (v - xmin) / (xmax - xmin) * (gx1 - gx0)

    def y_t(v: float) -> float:
        return gy1 - (v - ymin) / (ymax - ymin) * (gy1 - gy0)

    for tv in (2, 4, 6, 8, 10, 12, 14, 16):
        yy = y_t(float(tv))
        els.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}" stroke="#E2E8F0"/>')
        els.append(f'<text x="{gx0-8}" y="{yy+3.5:.1f}" font-family="DejaVu Sans, Arial" font-size="9.5" fill="#475569" text-anchor="end">{tv} C</text>')
    for ev in (0, 300, 600, 900, 1200, 1500):
        xx = x_e(float(ev))
        els.append(f'<line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy1}" stroke="#E2E8F0"/>')
        els.append(f'<text x="{xx:.1f}" y="{gy1+16}" font-family="DejaVu Sans, Arial" font-size="9.5" fill="#475569" text-anchor="middle">{ev} m</text>')

    # Clip all data geometry strictly inside Panel B plot box
    els.append(f'<defs><clipPath id="f4_b_clip"><rect x="{gx0}" y="{gy0}" width="{gx1-gx0}" height="{gy1-gy0}"/></clipPath></defs>')
    els.append('<g clip-path="url(#f4_b_clip)">')

    # Subsample 900 TVA 4 km cells for crisp background scatter
    rng = np.random.default_rng(42)
    idx_s = rng.choice(len(e_tva), size=min(900, len(e_tva)), replace=False)
    for ii in idx_s:
        if ymin <= t_tva[ii] <= ymax and xmin <= e_tva[ii] <= xmax:
            els.append(f'<circle cx="{x_e(e_tva[ii]):.1f}" cy="{y_t(t_tva[ii]):.1f}" r="1.8" fill="#94A3B8" fill-opacity="0.35"/>')

    # Binned P10-P90 band + median line
    poly_pts = [f"{x_e(b_x[i]):.1f},{y_t(b_p90[i]):.1f}" for i in range(len(b_x))] + [
        f"{x_e(b_x[i]):.1f},{y_t(b_p10[i]):.1f}" for i in range(len(b_x) - 1, -1, -1)
    ]
    els.append(f'<polygon points="{" ".join(poly_pts)}" fill="#FDBA74" fill-opacity="0.45"/>')
    med_pts = " ".join(f"{x_e(b_x[i]):.1f},{y_t(b_med[i]):.1f}" for i in range(len(b_x)))
    els.append(f'<polyline points="{med_pts}" fill="none" stroke="#C2410C" stroke-width="2.5"/>')
    for bx_v, bm_v in zip(b_x, b_med):
        els.append(f'<circle cx="{x_e(bx_v):.1f}" cy="{y_t(bm_v):.1f}" r="3.6" fill="#C2410C"/>')

    # Linear lapse-rate fit dashed line
    x0_fit, x1_fit = 80.0, 1500.0
    els.append(
        f'<line x1="{x_e(x0_fit):.1f}" y1="{y_t(intercept + slope * x0_fit / 1000.0):.1f}" '
        f'x2="{x_e(x1_fit):.1f}" y2="{y_t(intercept + slope * x1_fit / 1000.0):.1f}" '
        'stroke="#0F172A" stroke-width="1.6" stroke-dasharray="6,4"/>'
    )
    els.append("</g>")
    els.append(f'<rect x="{gx0}" y="{gy0}" width="{gx1-gx0}" height="{gy1-gy0}" fill="none" stroke="#334155" stroke-width="1"/>')
    els.append(f'<text x="{(gx0+gx1)/2:.1f}" y="{gy1+36}" font-family="DejaVu Sans, Arial" font-size="10.5" font-weight="bold" fill="#334155" text-anchor="middle">4 km Terrain Elevation (m)</text>')
    els.append(f'<text x="{rx+18}" y="{(gy0+gy1)/2:.1f}" font-family="DejaVu Sans, Arial" font-size="10.5" font-weight="bold" fill="#334155" transform="rotate(-90 {rx+18} {(gy0+gy1)/2:.1f})" text-anchor="middle">Downscaled 4 km tmean (degC)</text>')

    # Callout box showing physical lapse rate
    els.append(f'<rect x="{gx1-235}" y="{gy0+12}" width="223" height="60" fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD5E1" rx="5"/>')
    els.append(f'<text x="{gx1-225}" y="{gy0+31}" font-family="DejaVu Sans, Arial" font-size="10.2" font-weight="bold" fill="#0F172A">Learned Topographic Cooling:</text>')
    els.append(f'<text x="{gx1-225}" y="{gy0+48}" font-family="DejaVu Sans, Arial" font-size="10.0" fill="#C2410C">Slope = {slope:.2f} degC / km (r = {r_et:.3f})</text>')
    els.append(f'<text x="{gx1-225}" y="{gy0+63}" font-family="DejaVu Sans, Arial" font-size="9.3" fill="#475569">Physical std atmosphere ~ -6.5 C/km</text>')

    els.append("</svg>")
    svg_p = fig_dir / "fig4_all_4_packs_calibration_and_orography.svg"
    png_p = fig_dir / "fig4_all_4_packs_calibration_and_orography.png"
    svg_p.write_text("\n".join(els), encoding="utf-8")
    convert_svg_to_png(svg_p, png_p)
    return {
        "tva_4km_lapse_rate_degC_per_km": round(float(slope), 3),
        "tva_4km_elev_tmean_corr": round(r_et, 4),
        "tva_4km_elev_range_m": [round(float(e_tva.min()), 1), round(float(e_tva.max()), 1)],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    p.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF_DIR)
    p.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING_DIR)
    p.add_argument("--tva-geojson", type=Path, default=DEFAULT_TVA_GEOJSON)
    args = p.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    tva_rings = load_geojson_rings(args.tva_geojson)
    state_rings = load_geojson_rings(STATES_GEOJSON)

    print("[plot] Generating Figure 1: 1-deg -> 4 km spatial comparison (2020-02-15)...", flush=True)
    s1 = make_fig1(args.output_dir, args.fig_dir, args.handoff_dir, args.training_dir, tva_rings, state_rings)
    print("[plot] Generating Figure 2: 4 km ensemble scenarios & uncertainty maps...", flush=True)
    s2 = make_fig2(args.output_dir, args.fig_dir, tva_rings, state_rings)
    print("[plot] Generating Figure 3: 172-week 4 km TVA fan charts...", flush=True)
    make_fig3(args.output_dir, args.fig_dir)
    print("[plot] Generating Figure 4: 4-pack calibration & terrain lapse-rate check...", flush=True)
    s4 = make_fig4(args.output_dir, args.fig_dir)

    stats = {"fig1": s1, "fig2": s2, "fig4": s4}
    (args.fig_dir / "plot_stats_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[plot] All 4 SVG+PNG figures written to {args.fig_dir}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
