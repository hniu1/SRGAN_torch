#!/usr/bin/env python3
"""Package the visually verified 5 executive slides into:
  1. A native 16:9 PowerPoint deck (`.pptx`) with executive speaker notes (zero external libs).
  2. A self-contained offline 2-tab Interactive HTML Explorer showing BOTH
     deterministic and probabilistic 4 km TVA results across 7 real historical cases
     plus the embedded 5-slide executive presenter.

Run under OLCF Lux (`source scripts/lux_env.sh`) after `scripts/plot_leadership_slides.py`.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path
from typing import Any, Sequence
from xml.sax.saxutils import escape
import zipfile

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
    arm_to_horizon,
    load_reference_grid,
    read_nc_variable,
    regrid_bilinear_2d,
    synthesize_option_a_inputs,
    target_window_dates,
    window_climatology,
)
from scripts.plot_headwater_refine_4km import (
    STATES_GEOJSON,
    _load_h5_slice,
    _load_issues,
    load_geojson_rings,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BRIEFING_DIR = ROOT / "briefing/headwater_refine_20261215"

SLIDE_SPECS = [
    (
        "slide1_pipeline_deterministic_and_probabilistic.png",
        "Slide 1 — From 1-deg Sub-Seasonal Ensembles to 4 km TVA Decision Products",
        (
            "EXECUTIVE TALKING POINTS (Slide 1):\n"
            "- We coupled HEADWATER's 1-degree (100 km) 32-member sub-seasonal forecast ensembles directly into "
            "REFINE's 2-stage Transformer cascade, achieving 24x spatial refinement down to ~4 km (11,378 TVA grid cells vs. ~40 coarse squares).\n"
            "- Key architectural rule: we downscale all 32 members individually BEFORE summarizing ('member-first stack'). "
            "Averaging first blurs storm fronts; keeping individual members retains +32% sharper 4 km rain gradients.\n"
            "- This single pipeline yields BOTH views leadership needs: (1) a Deterministic Best-Estimate map for baseline planning, "
            "and (2) Probabilistic Risk Maps, Dry/Median/Wet scenarios, and calibrated 80% uncertainty ranges for reservoir operations."
        ),
    ),
    (
        "slide2_deterministic_4km_vs_reality.png",
        "Slide 2 — Deterministic View: 4 km Best-Estimate Forecast vs. Observed Reality",
        (
            "EXECUTIVE TALKING POINTS (Slide 2):\n"
            "- Starting with the traditional deterministic view (32-member ensemble mean) on our flagship late-winter storm "
            "(Issue 2020-02-15, Days 15-28: Feb 29 - Mar 13, 2020).\n"
            "- Across 172 weekly forecasts (2019-2022), deterministic TVA temperature MAE is 1.39 C (30-day) and 1.75 C (14-day), "
            "with realistic Appalachian terrain cooling of -5.08 C/km.\n"
            "- However, notice Panel D vs. Panel E: averaging 32 storm tracks smooths localized rain peaks (-24% gradient loss vs. single members) "
            "and hides whether a 55.5 mm average means low risk or wide flood uncertainty. That motivates the probabilistic view on Slide 3."
        ),
    ),
    (
        "slide3_probabilistic_tva_outlook_card.png",
        "Slide 3 — Probabilistic View: TVA 3-to-4-Week Operational Forecast Card",
        (
            "EXECUTIVE TALKING POINTS (Slide 3):\n"
            "- Here is how all 32 individually downscaled 4 km realizations become an operational TVA briefing card.\n"
            "- Panel A collapses all 32 members into ONE intuitive 0-100% Wet-Regime Risk Map: P(14-day rain > 60 mm, above historical normal), "
            "pinpointing high-probability Southern Appalachian and southern TVA hotspots.\n"
            "- Panel B gives reservoir operators three coherent, unsmoothed 4 km storm maps: Dry Case (1-in-10, 40.5 mm), "
            "Most Likely (55.8 mm), and Flood Stress-Test (9-in-10, 69.9 mm).\n"
            "- Panel C displays all 32 basin-integrated members alongside the deterministic mean (55.5 mm) and actual realized rainfall (65.4 mm), "
            "which landed cleanly inside our upper [P50, P90] wet risk band."
        ),
    ),
    (
        "slide4_headwaters_vs_valley_value_of_4km.png",
        "Slide 4 — Why 4 km Matters: Appalachian Headwaters vs. Lowland Valleys",
        (
            "EXECUTIVE TALKING POINTS (Slide 4):\n"
            "- Why invest in 4 km downscaling instead of stopping at 1 degree? Panel A overlays the coarse 1-deg boxes (dashed) "
            "on top of 4 km TVA elevation zones — showing how a single 1-deg box mixes 1,300 m mountain ridges with 200 m lowland valleys.\n"
            "- Panels B & C split the 32-member probability distributions across Appalachian Headwaters (>=500 m, tributary storage dams), "
            "Central Plateau/Valley (250-500 m), and Western Lowlands (<250 m, mainstem Tennessee River).\n"
            "- 4 km REFINE cleanly separates cooler mountain headwaters (~3-5 C cooler) and elevated headwater wet-tail rainfall from lowland conditions."
        ),
    ),
    (
        "slide5_four_year_track_record_and_roadmap.png",
        "Slide 5 — 4-Year Track Record (172 Weeks, 2019-2022): Trust, Regimes & Roadmap",
        (
            "EXECUTIVE TALKING POINTS (Slide 5):\n"
            "- Panels A & B show 6 real contrasting historical weeks spanning cold January freezes, spring storms, peak summer heat, "
            "a dry La Nina autumn drawdown, and the historic Feb 2019 TVA flood (179 mm — candidly illustrating extreme tail risk beyond P90).\n"
            "- Panel C answers leadership's core trust question: across 172 weekly forecasts, our 80% temperature range captured actual TVA outcomes "
            "80.8% to 82.0% of the time (virtually exact nominal 80% calibration), while precipitation ranges hit 68.6%-76.7% across packs.\n"
            "- Panel D: All 4 packs (80.8 GiB, SHA-256 verified) are staged on geo172 today for TVA routing, and the incoming Wave-6 unified "
            "HEADWATER-FM (Days 1-90, separated surface + subsurface runoff) plugs straight into this 4 km pipeline with zero rework."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Part 1: Pure-Python Native Widescreen 16:9 PowerPoint (.pptx) Builder
# ---------------------------------------------------------------------------

def build_pptx(fig_dir: Path, out_pptx: Path) -> None:
    """Create a standards-compliant 16:9 OOXML .pptx embedding the 5 verified slides + notes."""
    cx, cy = 12192000, 6858000  # 13.3333 in x 7.5 in (widescreen 16:9)
    n_slides = len(SLIDE_SPECS)

    slide_ct = "\n".join(
        f'  <Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>\n'
        f'  <Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
        for i in range(1, n_slides + 1)
    )
    content_types = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
{slide_ct}
</Types>'''

    root_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>'''

    pres_slide_ids = "\n".join(
        f'    <p:sldId id="{255 + i}" r:id="rId{2 + i}"/>' for i in range(1, n_slides + 1)
    )
    presentation_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst>
  <p:sldIdLst>
{pres_slide_ids}
  </p:sldIdLst>
  <p:sldSz cx="{cx}" cy="{cy}"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>'''

    pres_rels_items = "\n".join(
        f'  <Relationship Id="rId{2 + i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        for i in range(1, n_slides + 1)
    )
    pres_rels = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>
{pres_rels_items}
</Relationships>'''

    theme_xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Water4Energy">
  <a:themeElements>
    <a:clrScheme name="Water4Energy">
      <a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="1E293B"/></a:dk2><a:lt2><a:srgbClr val="F1F5F9"/></a:lt2>
      <a:accent1><a:srgbClr val="0284C7"/></a:accent1><a:accent2><a:srgbClr val="EA580C"/></a:accent2>
      <a:accent3><a:srgbClr val="059669"/></a:accent3><a:accent4><a:srgbClr val="7C3AED"/></a:accent4>
      <a:accent5><a:srgbClr val="DC2626"/></a:accent5><a:accent6><a:srgbClr val="F59E0B"/></a:accent6>
      <a:hlink><a:srgbClr val="0284C7"/></a:hlink><a:folHlink><a:srgbClr val="7C3AED"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="Clean">
      <a:majorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>
      <a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="Clean">
      <a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
      <a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="28575"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>'''

    slide_master = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree>
  </p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>'''

    slide_master_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>'''

    slide_layout = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">
  <p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>
</p:sldLayout>'''

    slide_layout_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>'''

    notes_master = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:notesMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
               xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
               xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
</p:notesMaster>'''

    notes_master_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>'''

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_pptx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", presentation_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        zf.writestr("ppt/theme/theme1.xml", theme_xml)
        zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels)
        zf.writestr("ppt/notesMasters/notesMaster1.xml", notes_master)
        zf.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels", notes_master_rels)

        for idx, (png_name, slide_title, notes_txt) in enumerate(SLIDE_SPECS, start=1):
            png_path = fig_dir / png_name
            if not png_path.is_file():
                raise FileNotFoundError(f"Missing slide PNG: {png_path}")
            zf.write(png_path, f"ppt/media/slide{idx}.png")

            slide_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld name="{escape(slide_title)}">
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr/>
      <p:pic>
        <p:nvPicPr>
          <p:cNvPr id="2" name="{escape(png_name)}"/>
          <p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>
          <p:nvPr/>
        </p:nvPicPr>
        <p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
        <p:spPr>
          <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
        </p:spPr>
      </p:pic>
    </p:spTree>
  </p:cSld>
</p:sld>'''
            slide_rels = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/slide{idx}.png"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{idx}.xml"/>
</Relationships>'''

            note_paras = "\n".join(
                f'          <a:p><a:r><a:rPr lang="en-US" sz="1200"/><a:t>{escape(line)}</a:t></a:r></a:p>'
                for line in notes_txt.splitlines()
            )
            notes_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
         xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
         xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr/>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="2" name="Notes Placeholder"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="685800" y="4343400"/><a:ext cx="5486400" cy="4114800"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
        <p:txBody>
          <a:bodyPr/>
          <a:lstStyle/>
{note_paras}
        </p:txBody>
      </p:sp>
    </p:spTree>
  </p:cSld>
</p:notes>'''
            notes_rels = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{idx}.xml"/>
</Relationships>'''

            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)
            zf.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", slide_rels)
            zf.writestr(f"ppt/notesSlides/notesSlide{idx}.xml", notes_xml)
            zf.writestr(f"ppt/notesSlides/_rels/notesSlide{idx}.xml.rels", notes_rels)

    print(f"[pptx] Wrote {out_pptx} ({out_pptx.stat().st_size / (1024*1024):.2f} MiB, {n_slides} slides)")


# ---------------------------------------------------------------------------
# Part 2: Self-Contained 3-Tab Interactive HTML Explorer (Deterministic + Probabilistic)
# ---------------------------------------------------------------------------

CURATED_CASES = [
    ("2020-02-15", "d15_28_e3sm_ft", "Wet Late-Winter Showcase (Days 15-28, 14d)"),
    ("2020-02-15", "d15_44_e3sm_ft", "Wet Late-Winter Month-Ahead (Days 15-44, 30d)"),
    ("2022-01-01", "d15_28_e3sm_ft", "Cold January Freeze Risk (Days 15-28, 14d)"),
    ("2019-04-13", "d15_28_e3sm_ft", "Active Spring Storm Regime (Days 15-28, 14d)"),
    ("2022-06-25", "d15_28_e3sm_ft", "Peak Summer Heat & Rain (Days 15-28, 14d)"),
    ("2021-10-16", "d15_28_e3sm_ft", "Dry La Nina Autumn Drawdown (Days 15-28, 14d)"),
    ("2019-01-26", "d15_28_e3sm_ft", "Historic Feb 2019 Flood Tail (Days 15-28, 14d)"),
]


def _quantize_gz_b64(arr: np.ndarray, vmin: float, vmax: float) -> str:
    u = np.clip((arr.astype(np.float32) - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    q = np.round(u * 255.0).astype(np.uint8)
    comp = gzip.compress(q.tobytes(), compresslevel=9)
    return base64.b64encode(comp).decode("ascii")


def _extract_clipped_rings(
    rings: Sequence[np.ndarray], lat_min: float, lat_max: float, lon_min_w: float, lon_max_w: float, stride: int
) -> list[list[list[float]]]:
    out: list[list[list[float]]] = []
    for ring in rings:
        rx, ry = ring[:, 0], ring[:, 1]
        if rx.max() < lon_min_w or rx.min() > lon_max_w or ry.max() < lat_min or ry.min() > lat_max:
            continue
        if stride > 1 and len(rx) > 30:
            idx = list(range(0, len(rx), stride))
            if idx[-1] != len(rx) - 1:
                idx.append(len(rx) - 1)
            rx, ry = rx[idx], ry[idx]
        out.append([[round(float(x), 3), round(float(y), 3)] for x, y in zip(rx, ry)])
    return out


def build_interactive_html(
    out_dir: Path,
    handoff_dir: Path,
    training_dir: Path,
    tva_geojson: Path,
    fig_dir: Path,
    out_html: Path,
) -> None:
    nc_ref = out_dir / "headwater_refine_4km_d15_28_e3sm_ft.nc"
    lat_4km, _ = read_nc_variable(nc_ref, "lat")
    lon_4km, _ = read_nc_variable(nc_ref, "lon")
    elev_4km, _ = read_nc_variable(nc_ref, "elevation_4km")
    tva_mask, _ = read_nc_variable(nc_ref, "tva_mask")

    zr = np.where((lat_4km >= 31.5) & (lat_4km <= 38.5))[0]
    zc = np.where((lon_4km >= 268.5) & (lon_4km <= 279.5))[0]
    r0, r1 = int(zr[0]), int(zr[-1]) + 1
    c0, c1 = int(zc[0]), int(zc[-1]) + 1
    lat_z = lat_4km[zr]
    lon_z = lon_4km[zc]
    n_h, n_w = len(lat_z), len(lon_z)  # Full native 4 km (168 x 264)

    dlat = float(abs(lat_z[1] - lat_z[0]))
    dlon = float(abs(lon_z[1] - lon_z[0]))
    lat_min, lat_max = float(lat_z[0]) - 0.5 * dlat, float(lat_z[-1]) + 0.5 * dlat
    lon_min_w = (float(lon_z[0]) - 0.5 * dlon) - 360.0
    lon_max_w = (float(lon_z[-1]) + 0.5 * dlon) - 360.0

    elev_z = elev_4km[r0:r1, c0:c1]
    mask_z = tva_mask[r0:r1, c0:c1].astype(np.uint8)

    grid = load_reference_grid(training_dir / "grid_reference_4km.nc")
    lat_1deg_hw = grid["lat_1deg"][HW_ROW_START:HW_ROW_STOP]
    lon_1deg_hw = grid["lon_1deg"][HW_COL_START:HW_COL_STOP]
    with np.load(out_dir / "daymet_1deg_doy_clim_1980_2018.npz") as cnpz:
        clim_cal = np.asarray(cnpz["clim_cal"], dtype=np.float32)

    # Extract 7 curated cases at FULL native 4 km resolution (gzip-compressed uint8)
    cases_payload: list[dict[str, Any]] = []
    for iso, arm, label in CURATED_CASES:
        horizon = arm_to_horizon(arm)
        lead_start, lead_end = HORIZON_WINDOWS[horizon]
        win_days = lead_end - lead_start + 1
        nc_p = out_dir / f"headwater_refine_4km_{arm}.nc"
        issues = _load_issues(nc_p)
        t_idx = issues.index(iso)

        pr_all = _load_h5_slice(nc_p, "prcp", (t_idx, slice(None), slice(r0, r1), slice(c0, c1))) * float(win_days)
        tm_all = _load_h5_slice(nc_p, "tmean", (t_idx, slice(None), slice(r0, r1), slice(c0, c1)))
        pr_obs = _load_h5_slice(nc_p, "obs_prcp", (t_idx, slice(r0, r1), slice(c0, c1))) * float(win_days)
        tm_obs = _load_h5_slice(nc_p, "obs_tmean", (t_idx, slice(r0, r1), slice(c0, c1)))

        tva_pr_32, _ = read_nc_variable(nc_p, "tva_prcp_total_mm_members")
        tva_tm_32, _ = read_nc_variable(nc_p, "tva_tmean_members")
        tva_pr_o, _ = read_nc_variable(nc_p, "tva_obs_prcp_total_mm")
        tva_tm_o, _ = read_nc_variable(nc_p, "tva_obs_tmean")

        # Also reconstruct coarse 1-deg ensemble mean input for instant 1-deg vs 4 km toggle
        with np.load(handoff_dir / f"headwater_32x40_{arm}.npz") as pnpz:
            ens_mean_1d = np.asarray(pnpz["ens_anom"][t_idx], dtype=np.float32).mean(axis=0)
            refs_i = np.asarray(pnpz["refs"][t_idx], dtype=np.float32)
            hw_lat = np.asarray(pnpz["lat"], dtype=np.float64)
            hw_lon = np.asarray(pnpz["lon"], dtype=np.float64)
            tva_w_1deg = np.asarray(pnpz["tva_w_grid"], dtype=np.float32)

        win_dates = target_window_dates(iso, lead_start, lead_end)
        clim_w_hw = window_climatology(clim_cal, win_dates)[:, HW_ROW_START:HW_ROW_STOP, HW_COL_START:HW_COL_STOP]
        at_rg = regrid_bilinear_2d(ens_mean_1d[0], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
        ap_rg = regrid_bilinear_2d(ens_mean_1d[1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
        rp_rg = regrid_bilinear_2d(refs_i[1], hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
        inp_1d = synthesize_option_a_inputs(clim_w_hw, at_rg, ap_rg, rp_rg, window_days=win_days, precip_mode="daymet_anom")
        # Nearest-neighbor sample the 1-deg grid onto our 4 km zoom pixels so Canvas stays identical!
        r1_idx = np.argmin(np.abs(lat_1deg_hw[:, None] - lat_z[None, :]), axis=0)
        c1_idx = np.argmin(np.abs(lon_1deg_hw[:, None] - lon_z[None, :]), axis=0)
        pr_1d_z = (inp_1d[2] * float(win_days))[np.ix_(r1_idx, c1_idx)]
        tm_1d_z = (0.5 * (inp_1d[0] + inp_1d[1]))[np.ix_(r1_idx, c1_idx)]

        # TVA climatology for this window
        tw1 = regrid_bilinear_2d(tva_w_1deg, hw_lat, hw_lon, lat_1deg_hw, lon_1deg_hw)
        tw1 = np.maximum(tw1, 0.0)
        tw1 /= max(float(tw1.sum()), 1e-12)
        clim_pr_tva = float(np.sum(clim_w_hw[2] * tw1) * win_days)
        clim_tm_tva = float(np.sum(0.5 * (clim_w_hw[0] + clim_w_hw[1]) * tw1))

        # Pack (34, H, W) north-at-top: [0..31]=members, [32]=obs, [33]=1-deg mean input
        pr_stack = np.concatenate([pr_all[:, ::-1, :], pr_obs[None, ::-1, :], pr_1d_z[None, ::-1, :]], axis=0)
        tm_stack = np.concatenate([tm_all[:, ::-1, :], tm_obs[None, ::-1, :], tm_1d_z[None, ::-1, :]], axis=0)

        p_max = float(max(160.0 if win_days == 14 else 300.0, np.ceil(pr_stack.max() / 10.0) * 10.0))
        t_min = float(np.floor(min(-6.0, tm_stack.min()) / 2.0) * 2.0)
        t_max = float(np.ceil(max(32.0, tm_stack.max()) / 2.0) * 2.0)

        order_p = np.argsort(tva_pr_32[t_idx])
        order_t = np.argsort(tva_tm_32[t_idx])

        cases_payload.append({
            "id": f"{iso}_{arm}",
            "issue": iso,
            "arm": arm,
            "window_days": win_days,
            "target_range": f"{win_dates[0].isoformat()} to {win_dates[-1].isoformat()}",
            "label": label,
            "prcp_range": [0.0, p_max],
            "tmean_range": [t_min, t_max],
            "default_prcp_thr": 75 if win_days == 14 else 140,
            "default_tmean_thr": 4 if float(tva_tm_32[t_idx].mean()) < 10 else (25 if float(tva_tm_32[t_idx].mean()) > 22 else 14),
            "prcp_gz_b64": _quantize_gz_b64(pr_stack, 0.0, p_max),
            "tmean_gz_b64": _quantize_gz_b64(tm_stack, t_min, t_max),
            "tva_prcp_32": [round(float(v), 2) for v in tva_pr_32[t_idx]],
            "tva_tmean_32": [round(float(v), 2) for v in tva_tm_32[t_idx]],
            "tva_obs_prcp": round(float(tva_pr_o[t_idx]), 2),
            "tva_obs_tmean": round(float(tva_tm_o[t_idx]), 2),
            "clim_prcp_tva": round(clim_pr_tva, 1),
            "clim_tmean_tva": round(clim_tm_tva, 2),
            "rep_prcp": {"p10": int(order_p[3]), "p50": int(order_p[16]), "p90": int(order_p[28])},
            "rep_tmean": {"p10": int(order_t[3]), "p50": int(order_t[16]), "p90": int(order_t[28])},
        })

    # Embed verified 5 executive slides for Tab 2
    slides_b64 = []
    for png_name, title, notes in SLIDE_SPECS:
        raw = (fig_dir / png_name).read_bytes()
        slides_b64.append({
            "title": title,
            "notes": notes,
            "img_b64": base64.b64encode(raw).decode("ascii"),
        })

    # Clipped vector boundaries & landmarks
    tva_rings = _extract_clipped_rings(load_geojson_rings(tva_geojson), lat_min, lat_max, lon_min_w, lon_max_w, stride=2)
    state_rings = _extract_clipped_rings(load_geojson_rings(STATES_GEOJSON), lat_min, lat_max, lon_min_w, lon_max_w, stride=3)
    landmarks = [
        {"name": "Great Smoky Mtns", "lon": -83.51, "lat": 35.61},
        {"name": "Knoxville", "lon": -83.92, "lat": 35.96},
        {"name": "Chattanooga", "lon": -85.31, "lat": 35.05},
        {"name": "Huntsville", "lon": -86.59, "lat": 34.73},
        {"name": "Nashville", "lon": -86.78, "lat": 36.16},
        {"name": "Memphis", "lon": -90.05, "lat": 35.15},
    ]

    meta_blob = {
        "grid": {
            "h": n_h, "w": n_w,
            "lat_min": round(lat_min, 5), "lat_max": round(lat_max, 5),
            "lon_min_w": round(lon_min_w, 5), "lon_max_w": round(lon_max_w, 5),
            "elev_range": [0.0, 1600.0],
            "elev_gz_b64": _quantize_gz_b64(elev_z[::-1, :], 0.0, 1600.0),
            "mask_gz_b64": base64.b64encode(gzip.compress(mask_z[::-1, :].tobytes(), compresslevel=9)).decode("ascii"),
        },
        "tva_rings": tva_rings,
        "state_rings": state_rings,
        "landmarks": landmarks,
        "cases": cases_payload,
        "slides": slides_b64,
    }
    html = render_explorer_html(meta_blob)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    print(f"[html] Wrote {out_html} ({out_html.stat().st_size / (1024*1024):.2f} MiB, {len(cases_payload)} full-4km cases, {len(slides_b64)} slides)")


def render_explorer_html(meta_blob: dict[str, Any]) -> str:
    """Render the self-contained 2-tab Interactive HTML Explorer from a prepared payload."""
    json_str = json.dumps(meta_blob, separators=(",", ":"))

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>HEADWATER to REFINE 4 km — Deterministic &amp; Probabilistic TVA Explorer</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --card: #ffffff; --surface: #f1f5f9;
    --ink: #0f172a; --muted: #475569; --border: #cbd5e1;
    --blue: #0284c7; --orange: #ea580c; --green: #059669; --red: #dc2626; --purple: #7c3aed;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "DejaVu Sans", Arial, sans-serif; background: var(--surface); color: var(--ink); }}
  header {{ background: var(--bg); color: #fff; padding: 16px 24px 12px; border-bottom: 4px solid #0284c7; }}
  header h1 {{ margin: 0 0 4px; font-size: 20px; font-weight: 700; letter-spacing: -0.01em; }}
  header p {{ margin: 0; font-size: 12.5px; color: #cbd5e1; }}
  .tabs {{ display: flex; gap: 8px; background: #1e293b; padding: 10px 24px; border-bottom: 1px solid #334155; flex-wrap: wrap; }}
  .tab-btn {{ border: 1px solid #475569; background: #0f172a; color: #cbd5e1; padding: 8px 16px; border-radius: 7px; font-size: 13px; font-weight: 600; cursor: pointer; transition: all 0.15s; }}
  .tab-btn:hover {{ background: #334155; color: #fff; }}
  .tab-btn.active {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
  main {{ max-width: 1520px; margin: 0 auto; padding: 16px 20px 32px; }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; margin-bottom: 14px; }}
  .ctrl {{ display: flex; flex-direction: column; gap: 4px; }}
  .ctrl label {{ font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  select, input[type="range"] {{ font-size: 13px; padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px; background: #f8fafc; color: var(--ink); }}
  .btn-group {{ display: inline-flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }}
  .btn-group button {{ border: none; background: #f8fafc; color: var(--muted); padding: 6px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer; }}
  .btn-group button.active {{ background: #0284c7; color: #fff; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-left: 5px solid var(--blue); border-radius: 8px; padding: 10px 14px; }}
  .kpi.orange {{ border-left-color: var(--orange); }}
  .kpi.green {{ border-left-color: var(--green); }}
  .kpi.red {{ border-left-color: var(--red); }}
  .kpi.purple {{ border-left-color: var(--purple); }}
  .kpi .kval {{ font-size: 20px; font-weight: 800; line-height: 1.15; }}
  .kpi .klbl {{ font-size: 11.5px; font-weight: 700; color: var(--ink); margin-top: 2px; }}
  .kpi .ksub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .dual-maps {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  @media (max-width: 1020px) {{ .dual-maps {{ grid-template-columns: 1fr; }} }}
  .map-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .map-hdr {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; flex-wrap: wrap; }}
  .badge {{ font-size: 10.5px; font-weight: 800; padding: 3px 8px; border-radius: 4px; color: #fff; letter-spacing: 0.04em; }}
  .badge.det {{ background: var(--blue); }}
  .badge.prob {{ background: var(--orange); }}
  .canvas-wrap {{ position: relative; width: 100%; aspect-ratio: 264 / 168; border: 1px solid #334155; border-radius: 4px; overflow: hidden; cursor: crosshair; background: #e2e8f0; }}
  .canvas-wrap canvas {{ width: 100%; height: 100%; display: block; }}
  .cbar {{ margin-top: 8px; }}
  .cbar-bar {{ height: 12px; border-radius: 3px; border: 1px solid #475569; }}
  .cbar-ticks {{ display: flex; justify-content: space-between; font-size: 10.5px; color: var(--muted); margin-top: 2px; }}
  .inspector {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; display: grid; grid-template-columns: 310px 1fr; gap: 16px; align-items: center; }}
  @media (max-width: 900px) {{ .inspector {{ grid-template-columns: 1fr; }} }}
  .pin-bar {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .pin-btn {{ font-size: 11px; padding: 4px 8px; border: 1px solid var(--border); border-radius: 999px; background: #f8fafc; cursor: pointer; color: #1e293b; font-weight: 600; }}
  .pin-btn:hover {{ background: #e0f2fe; border-color: #0284c7; }}
  .slide-box {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .slide-img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); display: block; }}
  .slide-nav {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-top: 12px; flex-wrap: wrap; }}
  .nav-btn {{ padding: 8px 16px; border: 1px solid var(--border); border-radius: 7px; background: #0f172a; color: #fff; font-weight: 600; cursor: pointer; font-size: 13px; }}
  .nav-btn:hover {{ background: #0284c7; }}
  .notes-box {{ margin-top: 12px; background: #f8fafc; border: 1px solid var(--border); border-left: 4px solid #0284c7; border-radius: 6px; padding: 12px 14px; font-size: 12.8px; line-height: 1.5; white-space: pre-wrap; color: #1e293b; }}
</style>
</head>
<body>
<header>
  <h1>HEADWATER (1-deg) &rarr; REFINE (4 km) Interactive TVA Briefing Explorer</h1>
  <p>Side-by-Side <strong>Deterministic</strong> &amp; <strong>Probabilistic</strong> 4 km Analysis | Native 1/24-deg (4 km) Realizations, Live Threshold Probability Slider &amp; Executive Slide Presenter</p>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="switchTab('maps', this)">1. Interactive 4 km Map Explorer (Deterministic + Probabilistic)</button>
  <button class="tab-btn" onclick="switchTab('slides', this)">2. Executive Slide Deck Presenter (5 Slides + Notes)</button>
</div>

<main>
  <!-- TAB 1: LIVE 4 KM MAP EXPLORER -->
  <section id="tab-maps" class="tab-pane active">
    <div class="controls">
      <div class="ctrl" style="min-width:300px">
        <label>Historical Forecast Case (Real 4 km Data)</label>
        <select id="caseSel" onchange="loadSelectedCase()"></select>
      </div>
      <div class="ctrl">
        <label>Variable</label>
        <div class="btn-group">
          <button id="varPrcp" class="active" onclick="setVar('prcp')">Precipitation (mm)</button>
          <button id="varTmean" onclick="setVar('tmean')">Temperature (&deg;C)</button>
        </div>
      </div>
      <div class="ctrl" style="min-width:255px">
        <label id="thrLabel">Risk Threshold: &ge; 75 mm</label>
        <div style="display:flex;align-items:center;gap:8px">
          <div class="btn-group">
            <button id="dirGe" class="active" onclick="setDir('ge')">&ge;</button>
            <button id="dirLe" onclick="setDir('le')">&le;</button>
          </div>
          <input id="thrSlider" type="range" min="10" max="150" value="75" step="5" style="flex:1" oninput="renderBothMaps()"/>
        </div>
      </div>
      <div class="ctrl" id="memCtrl" style="display:none;min-width:170px">
        <label id="memLabel">Member: #16 / 32</label>
        <input id="memSlider" type="range" min="0" max="31" value="16" step="1" oninput="renderBothMaps()"/>
      </div>
    </div>

    <div class="kpis" id="mapKpis"></div>

    <div class="dual-maps">
      <!-- LEFT: DETERMINISTIC -->
      <div class="map-card">
        <div class="map-hdr">
          <div><span class="badge det">DETERMINISTIC</span> <strong id="detTitle" style="margin-left:6px;font-size:13.5px">4 km Best Estimate (32-Member Mean)</strong></div>
          <select id="detMode" onchange="renderBothMaps()">
            <option value="mean">4 km Best Estimate (Ensemble Mean)</option>
            <option value="input1d">1-deg Coarse HEADWATER Input</option>
            <option value="obs">Actual Observed 4 km Reality</option>
            <option value="err">Deterministic Error (Forecast - Actual)</option>
          </select>
        </div>
        <div class="canvas-wrap"><canvas id="detCanvas" width="528" height="336"></canvas></div>
        <div class="cbar">
          <div class="cbar-bar" id="detCbar"></div>
          <div class="cbar-ticks" id="detTicks"></div>
        </div>
      </div>

      <!-- RIGHT: PROBABILISTIC -->
      <div class="map-card">
        <div class="map-hdr">
          <div><span class="badge prob">PROBABILISTIC</span> <strong id="probTitle" style="margin-left:6px;font-size:13.5px">4 km Exceedance Risk Map (0-100%)</strong></div>
          <select id="probMode" onchange="onProbModeChange()">
            <option value="prob">Exceedance Risk Map P(crosses threshold)</option>
            <option value="p10">Dry / Cool Scenario (1-in-10, P10)</option>
            <option value="p50">Median Scenario (P50)</option>
            <option value="p90">Wet / Warm Stress-Test (9-in-10, P90)</option>
            <option value="spread">4 km Uncertainty Width (P90 - P10)</option>
            <option value="member">Individual 4 km Member Scrubber (0..31)</option>
          </select>
        </div>
        <div class="canvas-wrap"><canvas id="probCanvas" width="528" height="336"></canvas></div>
        <div class="cbar">
          <div class="cbar-bar" id="probCbar"></div>
          <div class="cbar-ticks" id="probTicks"></div>
        </div>
      </div>
    </div>

    <!-- SYNCHRONIZED PIXEL INSPECTOR -->
    <div class="inspector">
      <div>
        <div style="font-size:13px;font-weight:800;color:#0f172a;margin-bottom:4px">4 km Pixel Inspector (Hover or Click Either Map)</div>
        <div id="pixMeta" style="font-size:12px;color:#475569;line-height:1.55">Move cursor over TVA or click a landmark below to inspect exact 4 km deterministic vs. 32-member probabilistic statistics.</div>
        <div class="pin-bar" id="pinBar"></div>
      </div>
      <div>
        <canvas id="histCanvas" width="900" height="142" style="width:100%;height:142px;border:1px solid #e2e8f0;border-radius:6px;background:#f8fafc"></canvas>
      </div>
    </div>
  </section>

  <!-- TAB 2: SLIDE DECK PRESENTER -->
  <section id="tab-slides" class="tab-pane">
    <div class="slide-box">
      <img id="slideImg" class="slide-img" alt="Executive Briefing Slide"/>
      <div class="slide-nav">
        <div style="display:flex;gap:8px;align-items:center">
          <button class="nav-btn" onclick="stepSlide(-1)">&larr; Previous</button>
          <button class="nav-btn" onclick="stepSlide(1)">Next &rarr;</button>
          <span id="slideCounter" style="font-weight:700;font-size:13px;color:#334155;margin-left:8px"></span>
        </div>
        <div id="slideDots" style="display:flex;gap:6px"></div>
        <button class="nav-btn" style="background:#0369a1" onclick="toggleNotes()">Toggle Speaker Notes</button>
      </div>
      <div id="slideNotes" class="notes-box"></div>
    </div>
  </section>
</main>

<script id="briefing-data" type="application/json">{json_str}</script>
<script>
const DATA = JSON.parse(document.getElementById("briefing-data").textContent);
const G = DATA.grid;
const H = G.h, W = G.w, HW = H * W;

const CMAPS = {{
  prcp: [[0,[248,250,252]],[0.16,[219,234,254]],[0.34,[125,211,252]],[0.55,[14,165,233]],[0.76,[29,78,216]],[0.90,[49,46,129]],[1,[15,23,42]]],
  temp: [[0,[23,37,84]],[0.18,[37,99,235]],[0.36,[125,211,252]],[0.52,[248,250,252]],[0.68,[253,224,71]],[0.84,[249,115,22]],[1,[153,27,27]]],
  prob: [[0,[248,250,252]],[0.18,[254,243,199]],[0.40,[253,186,116]],[0.65,[234,88,12]],[0.85,[185,28,28]],[1,[88,28,135]]],
  spread: [[0,[255,251,235]],[0.28,[253,224,71]],[0.56,[249,115,22]],[0.82,[220,38,38]],[1,[88,28,135]]],
  divP: [[0,[146,64,14]],[0.25,[251,191,36]],[0.50,[248,250,252]],[0.75,[56,189,248]],[1,[12,74,110]]],
  divT: [[0,[30,58,138]],[0.25,[96,165,250]],[0.50,[248,250,252]],[0.75,[251,146,60]],[1,[153,27,27]]],
}};

function buildLut(stops) {{
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {{
    const u = i / 255;
    let j = 0;
    while (j < stops.length - 2 && u > stops[j + 1][0]) j++;
    const [p0, c0] = stops[j], [p1, c1] = stops[j + 1];
    const t = Math.max(0, Math.min(1, (u - p0) / Math.max(p1 - p0, 1e-6)));
    lut[i * 3] = Math.round(c0[0] + t * (c1[0] - c0[0]));
    lut[i * 3 + 1] = Math.round(c0[1] + t * (c1[1] - c0[1]));
    lut[i * 3 + 2] = Math.round(c0[2] + t * (c1[2] - c0[2]));
  }}
  return lut;
}}
const LUTS = Object.fromEntries(Object.entries(CMAPS).map(([k, v]) => [k, buildLut(v)]));

function cssGrad(stops) {{
  return "linear-gradient(to right, " + stops.map(([p, c]) => `rgb(${{c[0]}},${{c[1]}},${{c[2]}}) ${{(p*100).toFixed(0)}}%`).join(",") + ")";
}}

async function decodeGzB64(b64) {{
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const ds = new DecompressionStream("gzip");
  const stream = new Blob([bytes]).stream().pipeThrough(ds);
  const buf = await new Response(stream).arrayBuffer();
  return new Uint8Array(buf);
}}

let elevArr = null, maskArr = null;
const decodedCache = {{}};
let curCase = null, curVar = "prcp", curDir = "ge", hoverPx = {{ r: 65, c: 170 }};
let slideIdx = 0, notesVisible = true;

function switchTab(id, btn) {{
  document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(el => el.classList.remove("active"));
  document.getElementById("tab-" + id).classList.add("active");
  btn.classList.add("active");
  if (id === "slides") renderSlide();
}}

function setVar(v) {{
  curVar = v;
  document.getElementById("varPrcp").classList.toggle("active", v === "prcp");
  document.getElementById("varTmean").classList.toggle("active", v === "tmean");
  syncSliderBounds();
  renderBothMaps();
}}

function setDir(d) {{
  curDir = d;
  document.getElementById("dirGe").classList.toggle("active", d === "ge");
  document.getElementById("dirLe").classList.toggle("active", d === "le");
  renderBothMaps();
}}

function onProbModeChange() {{
  document.getElementById("memCtrl").style.display = document.getElementById("probMode").value === "member" ? "flex" : "none";
  renderBothMaps();
}}

function syncSliderBounds() {{
  if (!curCase) return;
  const sl = document.getElementById("thrSlider");
  if (curVar === "prcp") {{
    sl.min = 10; sl.max = curCase.window_days === 30 ? 240 : 150; sl.step = 5;
    sl.value = curCase.default_prcp_thr;
  }} else {{
    sl.min = -4; sl.max = 30; sl.step = 1;
    sl.value = curCase.default_tmean_thr;
  }}
}}

async function loadSelectedCase() {{
  const idx = parseInt(document.getElementById("caseSel").value, 10);
  curCase = DATA.cases[idx];
  if (!decodedCache[curCase.id]) {{
    const [prU8, tmU8] = await Promise.all([decodeGzB64(curCase.prcp_gz_b64), decodeGzB64(curCase.tmean_gz_b64)]);
    decodedCache[curCase.id] = {{ prU8, tmU8 }};
  }}
  syncSliderBounds();
  renderBothMaps();
}}

function getStack() {{
  const c = decodedCache[curCase.id];
  if (curVar === "prcp") return {{ u8: c.prU8, rng: curCase.prcp_range, unit: "mm" }};
  return {{ u8: c.tmU8, rng: curCase.tmean_range, unit: "°C" }};
}}

function u8ToVal(q, rng) {{ return rng[0] + (q / 255) * (rng[1] - rng[0]); }}

function drawOverlay(ctx, cw, ch, tvaStroke) {{
  const lonSpan = G.lon_max_w - G.lon_min_w, latSpan = G.lat_max - G.lat_min;
  const toX = lon => ((lon - G.lon_min_w) / lonSpan) * cw;
  const toY = lat => ((G.lat_max - lat) / latSpan) * ch;

  ctx.lineJoin = "round";
  ctx.strokeStyle = "rgba(30,41,59,0.55)"; ctx.lineWidth = 0.85;
  for (const ring of DATA.state_rings) {{
    ctx.beginPath();
    ring.forEach(([x, y], i) => i ? ctx.lineTo(toX(x), toY(y)) : ctx.moveTo(toX(x), toY(y)));
    ctx.stroke();
  }}
  ctx.strokeStyle = tvaStroke; ctx.lineWidth = 2.2;
  for (const ring of DATA.tva_rings) {{
    ctx.beginPath();
    ring.forEach(([x, y], i) => i ? ctx.lineTo(toX(x), toY(y)) : ctx.moveTo(toX(x), toY(y)));
    ctx.stroke();
  }}
  // Landmarks
  ctx.font = "bold 10px sans-serif";
  for (const lm of DATA.landmarks) {{
    const lx = toX(lm.lon), ly = toY(lm.lat);
    ctx.fillStyle = "#0f172a"; ctx.beginPath(); ctx.arc(lx, ly, 3, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#ffffff"; ctx.beginPath(); ctx.arc(lx, ly, 1.5, 0, Math.PI * 2); ctx.fill();
    ctx.lineWidth = 2.5; ctx.strokeStyle = "rgba(255,255,255,0.85)"; ctx.strokeText(lm.name, lx + 5, ly - 3);
    ctx.fillStyle = "#0f172a"; ctx.fillText(lm.name, lx + 5, ly - 3);
  }}
  // Synchronized crosshair
  if (hoverPx) {{
    const cx = (hoverPx.c + 0.5) / W * cw, cy = (hoverPx.r + 0.5) / H * ch;
    ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(cx - 9, cy); ctx.lineTo(cx + 9, cy); ctx.moveTo(cx, cy - 9); ctx.lineTo(cx, cy + 9); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, 5, 0, Math.PI * 2); ctx.stroke();
  }}
}}

function paintField(canvasId, vals, vmin, vmax, cmapKey, tvaStroke, cbarId, ticksId, unit) {{
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  const off = document.createElement("canvas");
  off.width = W; off.height = H;
  const octx = off.getContext("2d");
  const img = octx.createImageData(W, H);
  const lut = LUTS[cmapKey];
  const inv = 255 / Math.max(vmax - vmin, 1e-6);
  for (let i = 0; i < HW; i++) {{
    const idx = Math.max(0, Math.min(255, Math.round((vals[i] - vmin) * inv))) * 3;
    const p = i * 4;
    img.data[p] = lut[idx]; img.data[p + 1] = lut[idx + 1]; img.data[p + 2] = lut[idx + 2]; img.data[p + 3] = 255;
  }}
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  drawOverlay(ctx, canvas.width, canvas.height, tvaStroke);

  document.getElementById(cbarId).style.background = cssGrad(CMAPS[cmapKey]);
  const tEl = document.getElementById(ticksId);
  const ticks = [];
  for (let k = 0; k <= 5; k++) ticks.push((vmin + (k / 5) * (vmax - vmin)).toFixed(vmax - vmin <= 20 ? 1 : 0) + (k === 5 ? " " + unit : ""));
  tEl.innerHTML = ticks.map(t => `<span>${{t}}</span>`).join("");
}}

function renderBothMaps() {{
  if (!curCase || !decodedCache[curCase.id]) return;
  const {{ u8, rng, unit }} = getStack();
  const thr = parseFloat(document.getElementById("thrSlider").value);
  const sym = curDir === "ge" ? "≥" : "≤";
  document.getElementById("thrLabel").textContent = `Risk Threshold: ${{sym}} ${{thr}} ${{unit}}`;
  const memIdx = parseInt(document.getElementById("memSlider").value, 10);
  document.getElementById("memLabel").textContent = `Member: #${{memIdx}} / 32`;

  // Compute deterministic mean & obs arrays
  const meanField = new Float32Array(HW), obsField = new Float32Array(HW), in1dField = new Float32Array(HW);
  const scale = (rng[1] - rng[0]) / 255, offset = rng[0];
  for (let i = 0; i < HW; i++) {{
    let s = 0;
    for (let m = 0; m < 32; m++) s += u8[m * HW + i];
    meanField[i] = offset + (s / 32) * scale;
    obsField[i] = offset + u8[32 * HW + i] * scale;
    in1dField[i] = offset + u8[33 * HW + i] * scale;
  }}

  // Render Left (Deterministic)
  const detMode = document.getElementById("detMode").value;
  const baseMin = curVar === "prcp" ? 0 : Math.max(rng[0], -4);
  const baseMax = curVar === "prcp" ? (curCase.window_days === 30 ? 260 : 150) : Math.min(rng[1], 30);
  const baseCmap = curVar === "prcp" ? "prcp" : "temp";
  if (detMode === "mean") {{
    document.getElementById("detTitle").textContent = "4 km Best Estimate (32-Member Mean)";
    paintField("detCanvas", meanField, baseMin, baseMax, baseCmap, "#F59E0B", "detCbar", "detTicks", unit);
  }} else if (detMode === "input1d") {{
    document.getElementById("detTitle").textContent = "1-deg Coarse HEADWATER Input (Before REFINE)";
    paintField("detCanvas", in1dField, baseMin, baseMax, baseCmap, "#F59E0B", "detCbar", "detTicks", unit);
  }} else if (detMode === "obs") {{
    document.getElementById("detTitle").textContent = "Actual Observed 4 km Reality";
    paintField("detCanvas", obsField, baseMin, baseMax, baseCmap, "#F59E0B", "detCbar", "detTicks", unit);
  }} else {{
    const errField = new Float32Array(HW);
    for (let i = 0; i < HW; i++) errField[i] = meanField[i] - obsField[i];
    const emax = curVar === "prcp" ? (curCase.window_days === 30 ? 120 : 80) : 6;
    document.getElementById("detTitle").textContent = "Deterministic Error (Forecast Mean - Actual)";
    paintField("detCanvas", errField, -emax, emax, curVar === "prcp" ? "divP" : "divT", "#0F172A", "detCbar", "detTicks", unit);
  }}

  // Render Right (Probabilistic)
  const probMode = document.getElementById("probMode").value;
  const outField = new Float32Array(HW);
  const reps = curVar === "prcp" ? curCase.rep_prcp : curCase.rep_tmean;
  if (probMode === "prob") {{
    const thrQ = (thr - offset) / Math.max(scale, 1e-6);
    for (let i = 0; i < HW; i++) {{
      let cnt = 0;
      for (let m = 0; m < 32; m++) {{
        const q = u8[m * HW + i];
        if (curDir === "ge" ? (q >= thrQ) : (q <= thrQ)) cnt++;
      }}
      outField[i] = (cnt / 32) * 100;
    }}
    document.getElementById("probTitle").textContent = `4 km Risk Probability: P(${{curVar === "prcp" ? "Rain" : "Temp"}} ${{sym}} ${{thr}} ${{unit}})`;
    paintField("probCanvas", outField, 0, 100, "prob", "#0F172A", "probCbar", "probTicks", "%");
  }} else if (probMode === "spread") {{
    const tmp = new Float32Array(32);
    for (let i = 0; i < HW; i++) {{
      for (let m = 0; m < 32; m++) tmp[m] = u8[m * HW + i];
      tmp.sort();
      outField[i] = (tmp[28] - tmp[3]) * scale;
    }}
    const smax = curVar === "prcp" ? (curCase.window_days === 30 ? 200 : 130) : 9;
    document.getElementById("probTitle").textContent = "4 km Uncertainty Width (P90 - P10)";
    paintField("probCanvas", outField, 0, smax, "spread", "#0F172A", "probCbar", "probTicks", unit);
  }} else {{
    const mPick = probMode === "member" ? memIdx : reps[probMode];
    for (let i = 0; i < HW; i++) outField[i] = offset + u8[mPick * HW + i] * scale;
    const lbls = {{ p10: "Dry / Cool Case (1-in-10, P10)", p50: "Median Coherent Scenario (P50)", p90: "Wet / Warm Stress-Test (9-in-10, P90)", member: `Individual 4 km Member #${{mPick}}` }};
    document.getElementById("probTitle").textContent = lbls[probMode];
    paintField("probCanvas", outField, baseMin, baseMax, baseCmap, "#F59E0B", "probCbar", "probTicks", unit);
  }}

  // Update KPI Cards
  const tva32 = (curVar === "prcp" ? curCase.tva_prcp_32 : curCase.tva_tmean_32).slice().sort((a, b) => a - b);
  const tvaMean = tva32.reduce((a, b) => a + b, 0) / 32;
  const tvaObs = curVar === "prcp" ? curCase.tva_obs_prcp : curCase.tva_obs_tmean;
  const tvaClim = curVar === "prcp" ? curCase.clim_prcp_tva : curCase.clim_tmean_tva;
  const p10 = tva32[3], p90 = tva32[28];
  const hit = tvaObs >= p10 && tvaObs <= p90;
  const pCross = (tva32.filter(v => curDir === "ge" ? v >= thr : v <= thr).length / 32) * 100;
  const pAboveClim = (tva32.filter(v => v > tvaClim).length / 32) * 100;

  document.getElementById("mapKpis").innerHTML = `
    <div class="kpi"><div class="kval" style="color:var(--blue)">${{tvaMean.toFixed(1)}} ${{unit}}</div><div class="klbl">TVA Deterministic Mean</div><div class="ksub">Window: ${{curCase.target_range}}</div></div>
    <div class="kpi green"><div class="kval" style="color:var(--green)">${{p10.toFixed(1)}} – ${{p90.toFixed(1)}} ${{unit}}</div><div class="klbl">TVA 80% Range (P10-P90)</div><div class="ksub">Historical normal: ${{tvaClim.toFixed(1)}} ${{unit}}</div></div>
    <div class="kpi ${{hit ? 'green' : 'red'}}"><div class="kval" style="color:${{hit ? 'var(--green)' : 'var(--red)'}}">${{tvaObs.toFixed(1)}} ${{unit}}</div><div class="klbl">Actual Observed (${{hit ? 'Inside 80% Band' : 'Outside 80% Band'}})</div><div class="ksub">Det. error: ${{(tvaMean - tvaObs >= 0 ? '+' : '') + (tvaMean - tvaObs).toFixed(1)}} ${{unit}}</div></div>
    <div class="kpi orange"><div class="kval" style="color:var(--orange)">${{pCross.toFixed(0)}}%</div><div class="klbl">TVA Basin Odds (${{sym}} ${{thr}} ${{unit}})</div><div class="ksub">Chance above historical avg: ${{pAboveClim.toFixed(0)}}%</div></div>
  `;

  renderPixelInspector();
}}

function renderPixelInspector() {{
  if (!curCase || !decodedCache[curCase.id] || !hoverPx || !elevArr) return;
  const {{ u8, rng, unit }} = getStack();
  const r = Math.max(0, Math.min(H - 1, hoverPx.r)), c = Math.max(0, Math.min(W - 1, hoverPx.c));
  const i = r * W + c;
  const lat = G.lat_max - ((r + 0.5) / H) * (G.lat_max - G.lat_min);
  const lon = G.lon_min_w + ((c + 0.5) / W) * (G.lon_max_w - G.lon_min_w);
  const elev = u8ToVal(elevArr[i], G.elev_range);
  const inTva = maskArr[i] === 1;
  const vals = [];
  for (let m = 0; m < 32; m++) vals.push(u8ToVal(u8[m * HW + i], rng));
  vals.sort((a, b) => a - b);
  const meanV = vals.reduce((a, b) => a + b, 0) / 32;
  const obsV = u8ToVal(u8[32 * HW + i], rng);
  const thr = parseFloat(document.getElementById("thrSlider").value);
  const sym = curDir === "ge" ? "≥" : "≤";
  const pct = (vals.filter(v => curDir === "ge" ? v >= thr : v <= thr).length / 32) * 100;

  document.getElementById("pixMeta").innerHTML =
    `<strong>${{lat.toFixed(2)}}&deg;N, ${{Math.abs(lon).toFixed(2)}}&deg;W</strong> | Elev: <strong>${{elev.toFixed(0)}} m</strong> | ${{inTva ? '<span style="color:#059669;font-weight:700">Inside TVA</span>' : 'Outside TVA'}}<br/>` +
    `Deterministic Mean: <strong>${{meanV.toFixed(1)}} ${{unit}}</strong> | Actual: <strong style="color:#dc2626">${{obsV.toFixed(1)}} ${{unit}}</strong><br/>` +
    `80% Range: <strong>[${{vals[3].toFixed(1)}}, ${{vals[28].toFixed(1)}}] ${{unit}}</strong> | P(${{sym}} ${{thr}}): <strong style="color:#ea580c">${{pct.toFixed(0)}}%</strong>`;

  // Draw mini 32-member dot + range strip
  const hc = document.getElementById("histCanvas"), ctx = hc.getContext("2d");
  const cw = hc.width, ch = hc.height;
  ctx.clearRect(0, 0, cw, ch);
  const vmin = Math.min(vals[0], obsV, thr) - (curVar === "prcp" ? 10 : 2);
  const vmax = Math.max(vals[31], obsV, thr) + (curVar === "prcp" ? 10 : 2);
  const padL = 44, padR = 24, xOf = v => padL + ((v - vmin) / Math.max(vmax - vmin, 1e-4)) * (cw - padL - padR);
  const ym = 72;

  // Grid ticks
  ctx.font = "11px sans-serif"; ctx.fillStyle = "#475569"; ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  for (let k = 0; k <= 5; k++) {{
    const tv = vmin + (k / 5) * (vmax - vmin), xx = xOf(tv);
    ctx.beginPath(); ctx.moveTo(xx, 24); ctx.lineTo(xx, ch - 24); ctx.stroke();
    ctx.textAlign = "center"; ctx.fillText(tv.toFixed(curVar === "prcp" ? 0 : 1) + " " + unit, xx, ch - 8);
  }}
  // 80% and 50% bars
  ctx.fillStyle = "rgba(56,189,248,0.28)"; ctx.fillRect(xOf(vals[3]), ym - 22, xOf(vals[28]) - xOf(vals[3]), 44);
  ctx.fillStyle = "rgba(2,132,199,0.38)"; ctx.fillRect(xOf(vals[8]), ym - 14, xOf(vals[24]) - xOf(vals[8]), 28);
  // Threshold vertical orange line
  const xt = xOf(thr);
  ctx.strokeStyle = "#ea580c"; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(xt, 22); ctx.lineTo(xt, ch - 24); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#c2410c"; ctx.font = "bold 11px sans-serif"; ctx.fillText(`Threshold ${{sym}} ${{thr}}`, xt, 16);
  // 32 member dots
  vals.forEach((v, idx) => {{
    const dy = ((idx % 3) - 1) * 9;
    ctx.fillStyle = "#0369a1"; ctx.beginPath(); ctx.arc(xOf(v), ym + dy, 4.2, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1; ctx.stroke();
  }});
  // Det mean line
  const xm = xOf(meanV);
  ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(xm, ym - 28); ctx.lineTo(xm, ym + 28); ctx.stroke();
  // Actual diamond
  const xo = xOf(obsV);
  ctx.fillStyle = "#dc2626"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(xo, ym - 10); ctx.lineTo(xo + 8, ym); ctx.lineTo(xo, ym + 10); ctx.lineTo(xo - 8, ym); ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#0f172a"; ctx.textAlign = "left"; ctx.font = "bold 11px sans-serif";
  ctx.fillText("32-Member Local Distribution at Cursor (Dark Bar = Det. Mean, Red Diamond = Actual)", 12, 16);
}}

function bindMapCanvas(id) {{
  const cv = document.getElementById(id);
  const update = ev => {{
    const rect = cv.getBoundingClientRect();
    hoverPx = {{
      c: Math.max(0, Math.min(W - 1, Math.floor(((ev.clientX - rect.left) / rect.width) * W))),
      r: Math.max(0, Math.min(H - 1, Math.floor(((ev.clientY - rect.top) / rect.height) * H))),
    }};
    renderBothMaps();
  }};
  cv.addEventListener("mousemove", update);
  cv.addEventListener("click", update);
}}

// TAB 2: SLIDE PRESENTER
function renderSlide() {{
  const s = DATA.slides[slideIdx];
  document.getElementById("slideImg").src = "data:image/png;base64," + s.img_b64;
  document.getElementById("slideCounter").textContent = `Slide ${{slideIdx + 1}} of ${{DATA.slides.length}} — ${{s.title}}`;
  const nb = document.getElementById("slideNotes");
  nb.textContent = s.notes;
  nb.style.display = notesVisible ? "block" : "none";
  document.getElementById("slideDots").innerHTML = DATA.slides.map((_, i) =>
    `<button onclick="slideIdx=${{i}};renderSlide()" style="width:28px;height:28px;border-radius:50%;border:1px solid #cbd5e1;cursor:pointer;font-weight:700;background:${{i===slideIdx?'#0284c7':'#f8fafc'}};color:${{i===slideIdx?'#fff':'#334155'}}">${{i+1}}</button>`
  ).join("");
}}
function stepSlide(d) {{ slideIdx = (slideIdx + d + DATA.slides.length) % DATA.slides.length; renderSlide(); }}
function toggleNotes() {{ notesVisible = !notesVisible; renderSlide(); }}
document.addEventListener("keydown", e => {{
  if (document.getElementById("tab-slides").classList.contains("active")) {{
    if (e.key === "ArrowRight") stepSlide(1);
    if (e.key === "ArrowLeft") stepSlide(-1);
  }}
}});

// INIT
(async function init() {{
  const sel = document.getElementById("caseSel");
  DATA.cases.forEach((c, i) => {{
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `${{c.issue}} — ${{c.label}}`;
    sel.appendChild(opt);
  }});
  const pinBar = document.getElementById("pinBar");
  DATA.landmarks.forEach(lm => {{
    const b = document.createElement("button");
    b.className = "pin-btn"; b.textContent = lm.name;
    b.onclick = () => {{
      hoverPx = {{
        c: Math.max(0, Math.min(W - 1, Math.round(((lm.lon - G.lon_min_w) / (G.lon_max_w - G.lon_min_w)) * W))),
        r: Math.max(0, Math.min(H - 1, Math.round(((G.lat_max - lm.lat) / (G.lat_max - G.lat_min)) * H))),
      }};
      renderBothMaps();
    }};
    pinBar.appendChild(b);
  }});
  [elevArr, maskArr] = await Promise.all([decodeGzB64(G.elev_gz_b64), decodeGzB64(G.mask_gz_b64)]);
  bindMapCanvas("detCanvas");
  bindMapCanvas("probCanvas");
  await loadSelectedCase();
  renderSlide();
}})();
</script>
</body>
</html>'''


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--briefing-dir", type=Path, default=DEFAULT_BRIEFING_DIR)
    p.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF_DIR)
    p.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING_DIR)
    p.add_argument("--tva-geojson", type=Path, default=DEFAULT_TVA_GEOJSON)
    args = p.parse_args()

    fig_dir = args.briefing_dir / "figures"
    out_pptx = args.briefing_dir / "HEADWATER_REFINE_4km_Leadership_Briefing_20261215.pptx"
    out_html = args.briefing_dir / "HEADWATER_REFINE_4km_Interactive_Explorer.html"

    build_pptx(fig_dir, out_pptx)
    build_interactive_html(args.output_dir, args.handoff_dir, args.training_dir, args.tva_geojson, fig_dir, out_html)


if __name__ == "__main__":
    main()
