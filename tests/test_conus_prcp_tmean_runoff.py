"""Tests for CONUS 2-stage (prcp, tmean, runoff) REFINE extensions and cascade scripts."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from netCDF4 import Dataset
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader

from pipeline_02_train import _seed_worker, parse_variable_weights
from refine_downscaling.losses import MultivariableLoss
from refine_downscaling.model import REFINE, REFINEConfig, VariableAwareStem
from refine_downscaling.prepare import read_variable, read_variable_diagnostics
from refine_downscaling.stage2_data import (
    Stage2FullFieldDataset,
    Stage2NetCDFPatchDataset,
    load_stage2_manifest,
)
from refine_downscaling.transforms import (
    TransformSpec,
    default_transform_kind,
    forward_numpy,
    inverse_numpy,
    specs_from_manifest,
)
from scripts.conus_prcp_tmean_runoff.evaluate_cascade import (
    HydroMetricAccumulator,
    evaluate_end_to_end_cascade,
    evaluate_single_stage,
)
from scripts.conus_prcp_tmean_runoff.export_stage1_predictions import (
    export_years,
    register_stage2_manifest,
)


PTR_VARS = ("prcp", "tmean", "runoff")


def _write_nc(
    path: Path,
    nc_var: str,
    values: np.ndarray,
    units: str,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    missing_value: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    days, height, width = values.shape
    with Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", days)
        ds.createDimension("lat", height)
        ds.createDimension("lon", width)
        tvar = ds.createVariable("time", "f8", ("time",))
        tvar[:] = np.arange(days, dtype=np.float64)
        tvar.units = "days since 2000-01-01"
        tvar.calendar = "standard"
        latv = ds.createVariable("lat", "f8", ("lat",))
        latv[:] = np.linspace(25.0, 50.0, height) if lat is None else lat
        lonv = ds.createVariable("lon", "f8", ("lon",))
        lonv[:] = np.linspace(-124.0, -68.0, width) if lon is None else lon
        var = ds.createVariable(nc_var, "f4", ("time", "lat", "lon"))
        var[:] = values.astype(np.float32)
        var.units = units
        if missing_value is not None:
            var.missing_value = np.float32(missing_value)


class RunoffAndTmeanTransformTests(unittest.TestCase):
    def test_default_transform_kinds_and_round_trip(self) -> None:
        self.assertEqual(default_transform_kind("prcp"), "log1p_standard")
        self.assertEqual(default_transform_kind("runoff"), "log1p_standard")
        self.assertEqual(default_transform_kind("tmean"), "standard")
        self.assertEqual(default_transform_kind("tas"), "standard")

        runoff_spec = TransformSpec("runoff", "log1p_standard", 0.37, 0.49)
        raw = np.array([0.0, 0.05, 1.2, 25.0, 120.0], dtype=np.float32)
        restored = inverse_numpy(forward_numpy(raw, runoff_spec), runoff_spec)
        np.testing.assert_allclose(restored, raw, rtol=1e-5, atol=1e-5)

    def test_prepare_reads_runoff_fill_values_and_clamps_negatives(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runoff.nc"
            data = np.array([[[0.5, -0.2], [-9.0e33, 4.0]]], dtype=np.float32)
            _write_nc(path, "runoff", data, "mm/day", missing_value=-9.0e33)
            result = read_variable_diagnostics(path, "runoff", nc_variable="runoff")
            self.assertEqual(result.canonical_units, "mm/day")
            self.assertEqual(result.negative_clamped_count, 1)
            self.assertEqual(result.missing_count, 1)
            self.assertTrue(np.isfinite(result.values[0, 0, 0]))
            self.assertAlmostEqual(float(result.values[0, 0, 1]), 0.0, places=6)
            self.assertTrue(np.isnan(result.values[0, 1, 0]))
            self.assertAlmostEqual(float(result.values[0, 1, 1]), 4.0, places=6)

            # Also verify flux unit conversion kg m-2 s-1 -> mm/day
            path_flux = Path(directory) / "runoff_flux.nc"
            _write_nc(path_flux, "mrro", np.full((1, 2, 2), 1.0 / 86400.0, dtype=np.float32), "kg m-2 s-1")
            vals = read_variable(path_flux, "runoff", nc_variable="mrro")
            self.assertTrue(np.isfinite(vals).all())
            np.testing.assert_allclose(vals, 1.0, rtol=1e-5)


class RunoffLossAndModelTests(unittest.TestCase):
    def _specs(self) -> dict[str, TransformSpec]:
        return specs_from_manifest(
            {
                "transforms": {
                    "prcp": TransformSpec("prcp", "log1p_standard", 0.55, 0.90).to_dict(),
                    "tmean": TransformSpec("tmean", "standard", 12.5, 11.8).to_dict(),
                    "runoff": TransformSpec("runoff", "log1p_standard", 0.37, 0.49).to_dict(),
                }
            }
        )

    def test_per_channel_masking_conservation_and_all_ocean_patch(self) -> None:
        torch.manual_seed(0)
        specs = self._specs()
        loss_fn = MultivariableLoss(
            PTR_VARS,
            specs,
            scale_factor=4,
            temperature_order_weight=0.05,
            precipitation_conservation_weight=0.05,
            runoff_conservation_weight=0.05,
            precipitation_huber_beta=0.25,
            runoff_huber_beta=0.25,
            runoff_gradient_weight=0.3,
        )
        pred = torch.randn(2, 3, 16, 16, requires_grad=True)
        target = torch.randn(2, 3, 16, 16)
        lr = torch.randn(2, 3, 4, 4)

        loss_mask = torch.ones(2, 3, 16, 16)
        loss_mask[0, 2, :, :8] = 0.0
        loss_mask[1, 2, :, :] = 0.0
        lr_mask = torch.ones(2, 3, 4, 4)
        lr_mask[0, 2, :, :2] = 0.0
        lr_mask[1, 2, :, :] = 0.0

        total, comps = loss_fn(pred, target, lr, loss_mask, lr_mask=lr_mask)
        self.assertIn("precipitation_conservation", comps)
        self.assertIn("runoff_conservation", comps)
        self.assertNotIn("temperature_order", comps)
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

        # Perturbing masked-out LR runoff cells must NOT affect runoff_conservation
        lr_perturbed = lr.clone()
        lr_perturbed[0, 2, :, :2] += 10.0
        lr_perturbed[1, 2, :, :] += 10.0
        _, comps_perturbed = loss_fn(pred.detach(), target, lr_perturbed, loss_mask, lr_mask=lr_mask)
        torch.testing.assert_close(comps["runoff_conservation"], comps_perturbed["runoff_conservation"])

        # Completely all-ocean runoff batch still produces finite zero runoff loss
        loss_mask_ocean = torch.ones(2, 3, 16, 16)
        loss_mask_ocean[:, 2] = 0.0
        lr_mask_ocean = torch.ones(2, 3, 4, 4)
        lr_mask_ocean[:, 2] = 0.0
        pred2 = torch.randn(2, 3, 16, 16, requires_grad=True)
        tot2, comps2 = loss_fn(pred2, target, lr, loss_mask_ocean, lr_mask=lr_mask_ocean)
        self.assertEqual(float(comps2["runoff_data"].detach()), 0.0)
        self.assertEqual(float(comps2["runoff_conservation"].detach()), 0.0)
        self.assertGreater(float(comps2["prcp_data"].detach()), 0.0)
        self.assertGreater(float(comps2["tmean_data"].detach()), 0.0)
        tot2.backward()
        self.assertTrue(torch.isfinite(pred2.grad).all())

    def test_temperature_huber_beta_variable_weights_and_bf16_extreme_runoff(self) -> None:
        torch.manual_seed(1)
        specs = self._specs()
        weights = parse_variable_weights(["prcp=1.0", "tmean=2.0", "runoff=1.0"], PTR_VARS)
        self.assertEqual(weights, {"prcp": 1.0, "tmean": 2.0, "runoff": 1.0})

        base_loss = MultivariableLoss(PTR_VARS, specs, scale_factor=4)
        tuned_loss = MultivariableLoss(
            PTR_VARS, specs, variable_weights=weights, scale_factor=4, temperature_huber_beta=0.05
        )
        # Simulate extreme runoff (~185 mm/day -> norm ~10.0) passed as bfloat16 tensors
        pred = torch.randn(1, 3, 16, 16, dtype=torch.bfloat16)
        pred[:, 2] = 10.0
        pred = pred.requires_grad_(True)
        target = torch.randn(1, 3, 16, 16, dtype=torch.bfloat16)
        target[:, 2] = 9.5
        lr = torch.randn(1, 3, 4, 4, dtype=torch.bfloat16)
        lr[:, 2] = 9.8
        mask = torch.ones(1, 3, 16, 16, dtype=torch.bfloat16)

        tot_base, c_base = base_loss(pred.detach(), target, lr, mask)
        tot_tuned, c_tuned = tuned_loss(pred, target, lr, mask)
        self.assertEqual(tot_tuned.dtype, torch.float32)
        self.assertTrue(torch.isfinite(tot_tuned))
        # Smaller temperature_huber_beta + 2x weight increases tmean_data while leaving prcp/runoff unchanged
        self.assertGreater(float(c_tuned["tmean_data"].detach()), float(c_base["tmean_data"].detach()))
        torch.testing.assert_close(c_tuned["prcp_data"].detach(), c_base["prcp_data"].detach())
        torch.testing.assert_close(c_tuned["runoff_data"].detach(), c_base["runoff_data"].detach())
        tot_tuned.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_variable_aware_stem_chunking_matches_unchunked_above_32768_tokens(self) -> None:
        torch.manual_seed(2)
        stem = VariableAwareStem(variable_count=3, dim=12, num_heads=4, dropout=0.0).eval()
        # 2 * 130 * 130 = 33,800 > 32,768 exercises chunked cross-variable attention
        x = torch.randn(2, 3, 130, 130)
        with torch.no_grad():
            chunked_out = stem(x)
            ref0 = stem(x[:1])
            ref1 = stem(x[1:])
        self.assertEqual(tuple(chunked_out.shape), (2, 12, 130, 130))
        torch.testing.assert_close(chunked_out[:1], ref0, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(chunked_out[1:], ref1, rtol=1e-5, atol=1e-5)

    def test_decoder_norm_and_init_std_backward_compatibility(self) -> None:
        legacy = REFINEConfig(variable_names=PTR_VARS, embed_dim=24, num_groups=1,
                              blocks_per_group=2, num_heads=4, window_size=4, scale_factor=4)
        self.assertNotIn("decoder_norm", legacy.to_dict())
        self.assertNotIn("decoder_output_init_std", legacy.to_dict())

        modern = REFINEConfig(
            variable_names=PTR_VARS, embed_dim=24, num_groups=1, blocks_per_group=2,
            num_heads=4, window_size=4, scale_factor=4,
            decoder_norm=True, decoder_output_init_std=0.01,
        )
        self.assertEqual(REFINEConfig.from_dict(modern.to_dict()), modern)
        model = REFINE(modern)
        out = model(torch.randn(1, 3, 8, 8), torch.randn(1, 4, 8, 8),
                    torch.randn(1, 4, 32, 32), torch.randn(1, 2))
        self.assertEqual(tuple(out.shape), (1, 3, 32, 32))


def _build_mini_conus_workspace(root: Path) -> Path:
    """Create a tiny nested 2-stage CONUS workspace (4x6 -> 16x24 -> 96x144) with ocean/land mask."""
    work_dir = root / "conus_mini"
    coarse_dir = work_dir / "source_conus_coarse"
    daymet_4km_dir = root / "daymet_4km_na"
    runoff_dir = root / "runoff_conus"

    y0, y1 = 5, 101
    x0, x1 = 4, 148
    mask_1deg = np.zeros((4, 6), dtype=bool)
    mask_1deg[1:3, 1:5] = True
    mask_025 = np.zeros((16, 24), dtype=bool)
    mask_025[3:13, 3:21] = True  # coastal 0.25deg land cells with NaN 1deg parents
    mask_4km = np.zeros((96, 144), dtype=bool)
    mask_4km[16:80, 16:128] = True  # coastal 4km land cells with NaN 0.25deg parents

    years = [2000, 2001, 2002]
    days_per_year = {2000: 3, 2001: 2, 2002: 2}
    rng = np.random.default_rng(7)

    for year in years:
        days = days_per_year[year]
        for gkey, (h, w), rmask, rsuf in (
            ("1deg", (4, 6), mask_1deg, "1deg"),
            ("0p25deg", (16, 24), mask_025, "025deg"),
        ):
            prcp = rng.uniform(0.0, 12.0, size=(days, h, w)).astype(np.float32)
            tmean = rng.uniform(-5.0, 28.0, size=(days, h, w)).astype(np.float32)
            runoff = rng.uniform(0.1, 10.0, size=(days, h, w)).astype(np.float32)
            runoff[:, ~rmask] = np.float32(-9.0e33)
            _write_nc(coarse_dir / f"CONUS_prcp_dy_{year}_{gkey}.nc", "prcp_dy", prcp, "mm/day")
            _write_nc(coarse_dir / f"CONUS_tmean_dy_{year}_{gkey}.nc", "tmean_dy", tmean, "degC")
            _write_nc(
                runoff_dir / f"DaymetV4_VIC4_runoff_{rsuf}_{year}.nc",
                "runoff", runoff, "mm/day", missing_value=-9.0e33,
            )

        prcp_na = rng.uniform(0.0, 15.0, size=(days, 106, 154)).astype(np.float32)
        tmin_na = rng.uniform(-10.0, 18.0, size=(days, 106, 154)).astype(np.float32)
        tmax_na = tmin_na + rng.uniform(4.0, 14.0, size=(days, 106, 154)).astype(np.float32)
        _write_nc(daymet_4km_dir / f"Daymet_ERA5_prcp_dy_{year}_trim.nc", "prcp_dy", prcp_na, "mm/dy")
        _write_nc(daymet_4km_dir / f"Daymet_ERA5_tmin_dy_{year}_trim.nc", "tmin_dy", tmin_na, "C")
        _write_nc(daymet_4km_dir / f"Daymet_ERA5_tmax_dy_{year}_trim.nc", "tmax_dy", tmax_na, "C")
        runoff_4km = rng.uniform(0.05, 10.0, size=(days, 96, 144)).astype(np.float32)
        runoff_4km[:, ~mask_4km] = np.nan
        _write_nc(runoff_dir / f"DaymetV4_VIC4_runoff_1_24deg_{year}.nc", "runoff", runoff_4km, "mm/day")

    transforms = {
        "prcp": TransformSpec("prcp", "log1p_standard", 1.5, 0.8).to_dict(),
        "tmean": TransformSpec("tmean", "standard", 12.0, 10.0).to_dict(),
        "runoff": TransformSpec("runoff", "log1p_standard", 1.0, 0.6).to_dict(),
    }
    var_meta = {
        "prcp": {"source_units": "mm/dy", "units": "mm/day", "unit_conversion": "none"},
        "tmean": {"source_units": "C", "units": "degC", "unit_conversion": "none"},
        "runoff": {"source_units": "mm/day", "units": "mm/day", "unit_conversion": "none"},
    }
    splits = {
        "train": {"years": [2000], "samples": 3},
        "val": {"years": [2001], "samples": 2},
        "test": {"years": [2002], "samples": 2},
    }

    for stage, lr_shape, hr_shape, sf, lr_mask, hr_mask, lr_key, hr_key in (
        (1, (4, 6), (16, 24), 4, mask_1deg, mask_025, "1deg", "0p25deg"),
        (2, (16, 24), (96, 144), 6, mask_025, mask_4km, "0p25deg", "trim"),
    ):
        sdir = work_dir / f"stage{stage}/data"
        shared = sdir / "shared"
        shared.mkdir(parents=True, exist_ok=True)
        np.save(shared / "elevation_lr.npy", np.full(lr_shape, 300.0, dtype=np.float32))
        np.save(shared / "elevation_hr.npy", np.full(hr_shape, 300.0, dtype=np.float32))
        np.save(shared / "coordinates_lr.npy", np.zeros((2, *lr_shape), dtype=np.float32))
        np.save(shared / "coordinates_hr.npy", np.zeros((2, *hr_shape), dtype=np.float32))
        np.save(shared / "valid_lr.npy", np.ones(lr_shape, dtype=np.float32))
        np.save(shared / "valid_hr.npy", np.ones(hr_shape, dtype=np.float32))
        np.save(shared / "runoff_valid_lr.npy", lr_mask.astype(np.float32))
        np.save(shared / "runoff_valid_hr.npy", hr_mask.astype(np.float32))
        _, (iy, ix) = distance_transform_edt(~lr_mask, return_indices=True)
        np.save(shared / "nearest_lr_runoff.npy", np.stack([iy.astype(np.int32), ix.astype(np.int32)]))
        for split_name, rec in splits.items():
            yr = rec["years"][0]
            d = rec["samples"]
            tarr = np.stack([np.full(d, yr, dtype=np.int16), np.arange(1, d + 1, dtype=np.int16)], axis=1)
            np.save(shared / f"time_{split_name}.npy", tarr)

        rel_coarse = os.path.relpath(coarse_dir, sdir)
        if stage == 1:
            src_vars = {
                "prcp": {
                    "lr": {"path_template": f"{rel_coarse}/CONUS_prcp_dy_{{year}}_1deg.nc", "nc_variable": "prcp_dy"},
                    "hr": {"path_template": f"{rel_coarse}/CONUS_prcp_dy_{{year}}_0p25deg.nc", "nc_variable": "prcp_dy"},
                },
                "tmean": {
                    "lr": {"path_template": f"{rel_coarse}/CONUS_tmean_dy_{{year}}_1deg.nc", "nc_variable": "tmean_dy"},
                    "hr": {"path_template": f"{rel_coarse}/CONUS_tmean_dy_{{year}}_0p25deg.nc", "nc_variable": "tmean_dy"},
                },
                "runoff": {
                    "lr": {"path_template": str(runoff_dir / "DaymetV4_VIC4_runoff_1deg_{year}.nc"), "nc_variable": "runoff"},
                    "hr": {"path_template": str(runoff_dir / "DaymetV4_VIC4_runoff_025deg_{year}.nc"), "nc_variable": "runoff"},
                },
            }
        else:
            src_vars = {
                "prcp": {
                    "lr": {"path_template": f"{rel_coarse}/CONUS_prcp_dy_{{year}}_0p25deg.nc", "nc_variable": "prcp_dy"},
                    "hr": {
                        "path_template": str(daymet_4km_dir / "Daymet_ERA5_prcp_dy_{year}_trim.nc"),
                        "nc_variable": "prcp_dy",
                        "y_slice": [y0, y1],
                        "x_slice": [x0, x1],
                    },
                },
                "tmean": {
                    "lr": {"path_template": f"{rel_coarse}/CONUS_tmean_dy_{{year}}_0p25deg.nc", "nc_variable": "tmean_dy"},
                    "hr": {
                        "op": "mean",
                        "sources": [
                            {
                                "path_template": str(daymet_4km_dir / "Daymet_ERA5_tmin_dy_{year}_trim.nc"),
                                "nc_variable": "tmin_dy",
                                "y_slice": [y0, y1],
                                "x_slice": [x0, x1],
                            },
                            {
                                "path_template": str(daymet_4km_dir / "Daymet_ERA5_tmax_dy_{year}_trim.nc"),
                                "nc_variable": "tmax_dy",
                                "y_slice": [y0, y1],
                                "x_slice": [x0, x1],
                            },
                        ],
                    },
                },
                "runoff": {
                    "lr": {"path_template": str(runoff_dir / "DaymetV4_VIC4_runoff_025deg_{year}.nc"), "nc_variable": "runoff"},
                    "hr": {"path_template": str(runoff_dir / "DaymetV4_VIC4_runoff_1_24deg_{year}.nc"), "nc_variable": "runoff"},
                },
            }
        manifest = {
            "format_version": 3,
            "storage_layout": "netcdf_patch_index",
            "stage": stage,
            "variables": list(PTR_VARS),
            "scale_factor": sf,
            "lr_shape": list(lr_shape),
            "hr_shape": list(hr_shape),
            "splits": splits,
            "year_lengths": {str(k): v for k, v in days_per_year.items()},
            "transforms": transforms,
            "variable_metadata": var_meta,
            "static": {"elevation_mean": 300.0, "elevation_std": 100.0},
            "source": {
                "data_root": rel_coarse,
                "lr_suffix": lr_key,
                "hr_suffix": hr_key,
                "variables": src_vars,
            },
            "data_quality": {
                "per_variable_masks": True,
                "lr_invalid_fill": "nearest",
            },
        }
        (sdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return work_dir


class ConusDatasetAndCascadeTests(unittest.TestCase):
    def test_nearest_fill_per_variable_masks_and_lazy_tmean_slice(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work_dir = _build_mini_conus_workspace(root)

            ds1 = Stage2NetCDFPatchDataset(
                work_dir / "stage1/data", split="train", core_size=4, halo=1,
                patches_per_day=1, random_patches=False,
            )
            try:
                sample = ds1[0]
                self.assertEqual(tuple(sample["lr"].shape), (3, 6, 6))
                self.assertEqual(tuple(sample["target"].shape), (3, 24, 24))
                self.assertEqual(tuple(sample["loss_mask"].shape), (3, 24, 24))
                self.assertEqual(tuple(sample["lr_mask"].shape), (3, 6, 6))
                self.assertEqual(float(sample["loss_mask"][0, 4:20, 4:20].min()), 1.0)
                self.assertEqual(float(sample["loss_mask"][1, 4:20, 4:20].min()), 1.0)
                self.assertEqual(float(sample["loss_mask"][2, 4:7, 4:7].max()), 0.0)
                self.assertEqual(float(sample["loss_mask"][2, 8:16, 8:16].min()), 1.0)
                self.assertEqual(float(sample["static_lr"][-1, 1, 1]), 0.0)
                self.assertEqual(float(sample["lr_mask"][2, 1, 1]), 0.0)
                self.assertAlmostEqual(
                    float(sample["lr"][2, 1, 1]),
                    float(sample["lr"][2, 2, 2]),
                    places=6,
                )
            finally:
                ds1.close()

            # Subset target_variables=("prcp",) keeps static_hr[-1] equal to runoff land mask
            ds1_sub = Stage2NetCDFPatchDataset(
                work_dir / "stage1/data", split="train", core_size=4, halo=1,
                patches_per_day=1, random_patches=False, target_variables=("prcp",),
            )
            try:
                sub_sample = ds1_sub[0]
                self.assertEqual(float(sub_sample["static_hr"][-1, 4, 4]), 0.0)
                self.assertEqual(float(sub_sample["static_hr"][-1, 10, 10]), 1.0)
                self.assertEqual(float(sub_sample["loss_mask"][0, 4:20, 4:20].min()), 1.0)
            finally:
                ds1_sub.close()

            # Stage-2 full-field: lazy 4km y_slice/x_slice, derived tmean, and valid_lr returned
            ds2 = Stage2FullFieldDataset(work_dir / "stage2/data", split="test")
            try:
                s2 = ds2[0]
                self.assertEqual(tuple(s2["target_raw"].shape), (3, 96, 144))
                self.assertEqual(tuple(s2["valid_hr"].shape), (3, 96, 144))
                self.assertEqual(tuple(s2["valid_lr"].shape), (3, 16, 24))
                self.assertEqual(float(s2["valid_lr"][2, 0, 0]), 0.0)
                self.assertEqual(float(s2["valid_lr"][2, 8, 12]), 1.0)
                self.assertEqual(float(s2["valid_hr"][0].min()), 1.0)
                self.assertEqual(float(s2["valid_hr"][1].min()), 1.0)
                self.assertEqual(float(s2["valid_hr"][2, 0, 0]), 0.0)
                self.assertEqual(float(s2["valid_hr"][2, 40, 60]), 1.0)
                with (
                    Dataset(root / "daymet_4km_na/Daymet_ERA5_tmin_dy_2002_trim.nc") as fmin,
                    Dataset(root / "daymet_4km_na/Daymet_ERA5_tmax_dy_2002_trim.nc") as fmax,
                ):
                    expected_tmean = 0.5 * (
                        np.asarray(fmin.variables["tmin_dy"][0, 5:101, 4:148], dtype=np.float32)
                        + np.asarray(fmax.variables["tmax_dy"][0, 5:101, 4:148], dtype=np.float32)
                    )
                np.testing.assert_allclose(s2["target_raw"][1].numpy(), expected_tmean, rtol=1e-6, atol=1e-6)
            finally:
                ds2.close()

    def test_conservation_metric_excludes_nan_parent_coarse_cells_via_valid_lr(self) -> None:
        acc = HydroMetricAccumulator(PTR_VARS, scale_factor=4)
        pred = np.full((3, 8, 8), 2.0, dtype=np.float32)
        base = np.full((3, 8, 8), 2.0, dtype=np.float32)
        targ = np.full((3, 8, 8), 2.0, dtype=np.float32)
        # Left coarse column (col 0) has a fabricated nearest-filled value of 99.0 with valid_lr=False
        lr_raw = np.full((3, 2, 2), 2.0, dtype=np.float32)
        lr_raw[2, :, 0] = 99.0
        valid_hr = np.ones((3, 8, 8), dtype=bool)
        valid_lr = np.ones((3, 2, 2), dtype=bool)
        valid_lr[2, :, 0] = False

        acc.update(pred, base, targ, lr_raw, valid_hr, valid_lr=valid_lr)
        summary = acc.summary()
        self.assertEqual(summary["runoff"]["coarse_conservation_count"], 2)
        self.assertAlmostEqual(summary["runoff"]["coarse_conservation_mae_mm_day"], 0.0, places=6)

    def test_dataloader_spawn_workers_sample_distinct_random_origins(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work_dir = _build_mini_conus_workspace(root)
            ds = Stage2NetCDFPatchDataset(
                work_dir / "stage2/data", split="train", core_size=4, halo=1,
                patches_per_day=8, random_patches=True,
            )
            loader = DataLoader(
                ds, batch_size=4, shuffle=False, num_workers=2,
                worker_init_fn=_seed_worker, multiprocessing_context="spawn",
            )
            # Compare batches produced by worker 0 vs worker 1 — must NOT be identical!
            batches = list(loader)
            ds.close()
            self.assertGreaterEqual(len(batches), 2)
            self.assertFalse(torch.equal(batches[0]["lr"], batches[1]["lr"]))

    def test_end_to_end_stage1_export_register_and_cascade_eval(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work_dir = _build_mini_conus_workspace(root)

            s1_manifest = load_stage2_manifest(work_dir / "stage1/data")
            s1_cfg = REFINEConfig(
                variable_names=PTR_VARS, embed_dim=24, num_groups=1, blocks_per_group=2,
                num_heads=4, window_size=4, scale_factor=4,
                decoder_norm=True, decoder_output_init_std=0.01,
            )
            s1_model = REFINE(s1_cfg)
            (work_dir / "stage1/run").mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model": s1_model.state_dict(), "model_config": s1_cfg.to_dict(), "data_manifest": s1_manifest},
                work_dir / "stage1/run/best.pt",
            )
            (work_dir / "stage1/run/training_status.json").write_text(json.dumps({"complete": True}))

            for shard in (0, 1):
                export_years(
                    work_dir=work_dir, halo=2, batch_size=2,
                    shard_index=shard, num_shards=2,
                    amp=False, overwrite=True, allow_incomplete=False,
                )
            register_stage2_manifest(work_dir, halo=2, allow_incomplete=False)

            s2_manifest = load_stage2_manifest(work_dir / "stage2/data")
            self.assertIn("stage1_predictions", s2_manifest)
            with Dataset(work_dir / "predictions/stage1/CONUS_runoff_dy_2002_0p25deg.nc") as rnc:
                rpred = np.asarray(rnc.variables["runoff_dy"][:], dtype=np.float32)
                self.assertTrue(np.isnan(rpred[:, 0, 0]).all())
                self.assertTrue(np.isfinite(rpred[:, 8, 12]).all())
                self.assertGreaterEqual(float(np.nanmin(rpred)), 0.0)

            ds2_pred = Stage2NetCDFPatchDataset(
                work_dir / "stage2/data", split="train", core_size=8, halo=2,
                patches_per_day=1, random_patches=False, use_stage1_predictions=True,
            )
            try:
                patch = ds2_pred[0]
                self.assertTrue(torch.isfinite(patch["lr"]).all())
                self.assertEqual(tuple(patch["loss_mask"].shape), (3, 72, 72))
            finally:
                ds2_pred.close()

            s2_cfg = REFINEConfig(
                variable_names=PTR_VARS, embed_dim=24, num_groups=1, blocks_per_group=2,
                num_heads=4, window_size=4, scale_factor=6,
                decoder_norm=True, decoder_output_init_std=0.005,
            )
            s2_model = REFINE(s2_cfg)
            (work_dir / "stage2/run").mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model": s2_model.state_dict(), "model_config": s2_cfg.to_dict(), "data_manifest": s2_manifest},
                work_dir / "stage2/run/best.pt",
            )

            device = torch.device("cpu")
            res_s1 = evaluate_single_stage(
                work_dir / "stage1/data", work_dir / "stage1/run/best.pt",
                split="test", halo=2, use_stage1_predictions=False,
                max_days=None, day_stride=1, amp=False, device=device,
            )
            res_s2 = evaluate_single_stage(
                work_dir / "stage2/data", work_dir / "stage2/run/best.pt",
                split="test", halo=8, use_stage1_predictions=False,
                max_days=None, day_stride=1, amp=False, device=device,
            )
            res_cas = evaluate_end_to_end_cascade(
                work_dir, split="test", stage1_halo=2,
                max_days=None, day_stride=1, amp=False, device=device,
            )
            for res in (res_s1, res_s2, res_cas):
                for var in PTR_VARS:
                    m = res["metrics_conus_runoff_land"][var]
                    self.assertGreater(m["count"], 0)
                    self.assertTrue(np.isfinite(m["model"]["mae"]))
                    self.assertTrue(np.isfinite(m["model"]["rmse"]))
                    self.assertTrue(np.isfinite(m["model"]["nse"]))
                    self.assertIn("kge", m["model"])
                    self.assertIn("spatial_detail", m)
                self.assertIn("coarse_conservation_mae_mm_day", res["metrics_conus_runoff_land"]["prcp"])
                self.assertIn("coarse_conservation_mae_mm_day", res["metrics_conus_runoff_land"]["runoff"])


if __name__ == "__main__":
    unittest.main()
