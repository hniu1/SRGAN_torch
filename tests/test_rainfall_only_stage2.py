"""Rainfall-only models, warm starts from three-output models, and Stage-1-prediction inputs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pipeline_02_train import initialize_from_model
from refine_downscaling.losses import MultivariableLoss
from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.stage2_data import (
    Stage2FullFieldDataset, Stage2NetCDFPatchDataset, load_stage2_manifest,
)
from refine_downscaling.transforms import TransformSpec, specs_from_manifest
from test_pipeline import VARIABLES, create_source_netcdf, create_synthetic_stage2

COMMON = dict(embed_dim=24, num_groups=1, blocks_per_group=2, num_heads=4, window_size=4,
              scale_factor=6, variable_dropout=0.0, drop_path=0.0)


class OutputVariableModelTests(unittest.TestCase):
    def test_rainfall_only_model_predicts_one_channel_from_three_inputs(self) -> None:
        model = REFINE(REFINEConfig(output_variables=("prcp",), **COMMON))
        dynamic = torch.randn(2, 3, 8, 8)
        prediction = model(dynamic, torch.randn(2, 4, 8, 8), torch.randn(2, 4, 48, 48), torch.randn(2, 2))
        self.assertEqual(tuple(prediction.shape), (2, 1, 48, 48))
        # The zero-initialized decoder starts at the bilinear prcp baseline.
        baseline = F.interpolate(dynamic, scale_factor=6, mode="bilinear", align_corners=False)[:, 2:3]
        torch.testing.assert_close(prediction, baseline)

    def test_configuration_round_trip_and_legacy_format(self) -> None:
        legacy = REFINEConfig(**COMMON)
        self.assertNotIn("output_variables", legacy.to_dict())
        subset = REFINEConfig(output_variables=("prcp",), **COMMON)
        self.assertEqual(subset.to_dict()["output_variables"], ["prcp"])
        self.assertEqual(REFINEConfig.from_dict(subset.to_dict()), subset)
        self.assertEqual(subset.outputs, ("prcp",))
        with self.assertRaises(ValueError):
            REFINEConfig(output_variables=("wind",), **COMMON)


class InputChannelLossTests(unittest.TestCase):
    def test_rainfall_only_conservation_reads_the_prcp_input_channel(self) -> None:
        specs = specs_from_manifest({"transforms": {
            "tmin": TransformSpec("tmin", "standard", 0.0, 10.0).to_dict(),
            "tmax": TransformSpec("tmax", "standard", 5.0, 10.0).to_dict(),
            "prcp": TransformSpec("prcp", "log1p_standard", 0.5, 0.75).to_dict(),
        }})
        prediction = torch.randn(2, 3, 24, 24)
        target = torch.randn(2, 3, 24, 24)
        dynamic = torch.randn(2, 3, 4, 4)
        mask = torch.ones(2, 1, 24, 24)
        _, full = MultivariableLoss(VARIABLES, specs, scale_factor=6)(prediction, target, dynamic, mask)
        _, rain = MultivariableLoss(("prcp",), specs, scale_factor=6, input_variable_names=VARIABLES)(
            prediction[:, 2:3], target[:, 2:3], dynamic, mask
        )
        torch.testing.assert_close(rain["prcp_data"], full["prcp_data"])
        torch.testing.assert_close(rain["precipitation_conservation"], full["precipitation_conservation"])
        self.assertNotIn("temperature_order", rain)


class InitializeFromModelTests(unittest.TestCase):
    def test_three_output_model_initializes_rainfall_only_model(self) -> None:
        manifest = {"scale_factor": 6}
        torch.manual_seed(0)
        source = REFINE(REFINEConfig(**COMMON))
        for parameter in source.parameters():
            parameter.data.normal_()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            torch.save({"model": source.state_dict(), "model_config": source.config.to_dict(),
                        "data_manifest": manifest}, path)
            target = REFINE(REFINEConfig(output_variables=("prcp",), **COMMON))
            report = initialize_from_model(target, path, manifest)
        self.assertEqual(report["decoder_source_indices"], {"prcp": 2})
        source_state, target_state = source.state_dict(), target.state_dict()
        for key, value in target_state.items():
            if key.startswith("decoders."):
                _, _, rest = key.split(".", 2)
                torch.testing.assert_close(value, source_state[f"decoders.2.{rest}"])
            else:
                torch.testing.assert_close(value, source_state[key])

    def test_rejects_different_normalization(self) -> None:
        source = REFINE(REFINEConfig(**COMMON))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            torch.save({"model": source.state_dict(), "model_config": source.config.to_dict(),
                        "data_manifest": {"transforms": {"a": 1}}}, path)
            target = REFINE(REFINEConfig(output_variables=("prcp",), **COMMON))
            with self.assertRaises(ValueError):
                initialize_from_model(target, path, {"transforms": {"a": 2}})


def add_stage1_predictions(prepared: Path, root: Path, training_years=(2000,), allow_in_sample=True) -> None:
    """Write Stage-1 'predictions' (5 mm/day rain, 1/11 C temperatures) and register them."""
    manifest = json.loads((prepared / "manifest.json").read_text())
    lr_shape = tuple(manifest["lr_shape"])
    folder = root / "predictions"
    years = {}
    for year in (2000, 2001, 2002):
        days = int(manifest["year_lengths"][str(year)])
        for variable in VARIABLES:
            value = 5.0 if variable == "prcp" else (1.0 if variable == "tmin" else 11.0)
            create_source_netcdf(
                folder / f"pred_{variable}_{year}.nc", variable,
                np.full((days, *lr_shape), value, dtype=np.float32),
                manifest["variable_metadata"][variable]["units"],
            )
        years[str(year)] = {
            "path_template": str(folder / ("pred_{variable}_" + str(year) + ".nc")),
            "checkpoint": "stage1.pt",
            "checkpoint_training_years": list(training_years),
        }
    manifest["stage1_predictions"] = {"allow_in_sample_training": allow_in_sample, "years": years}
    (prepared / "manifest.json").write_text(json.dumps(manifest))


class Stage1PredictionInputTests(unittest.TestCase):
    def test_inputs_come_from_predictions_unless_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = create_synthetic_stage2(root)
            reference = Stage2FullFieldDataset(prepared, "val")[0]
            add_stage1_predictions(prepared, root)
            predicted = Stage2FullFieldDataset(prepared, "val")[0]
            self.assertTrue(np.allclose(predicted["lr_raw"][2].numpy(), 5.0))
            # Predictions are already in degC: no Kelvin conversion.
            self.assertTrue(np.allclose(predicted["lr_raw"][0].numpy(), 1.0))
            # Targets stay the reference.
            torch.testing.assert_close(predicted["target_raw"], reference["target_raw"])
            disabled = Stage2FullFieldDataset(prepared, "val", use_stage1_predictions=False)[0]
            torch.testing.assert_close(disabled["lr_raw"], reference["lr_raw"])

    def test_rainfall_only_patch_targets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = create_synthetic_stage2(root)
            add_stage1_predictions(prepared, root)
            patch = Stage2NetCDFPatchDataset(
                prepared, "train", core_size=2, halo=1, patches_per_day=2,
                random_patches=False, target_variables=("prcp",),
            )[0]
            self.assertEqual(tuple(patch["lr"].shape), (3, 4, 4))
            self.assertEqual(tuple(patch["target"].shape), (1, 24, 24))
            with self.assertRaises(ValueError):
                Stage2NetCDFPatchDataset(prepared, "train", core_size=2, halo=1, target_variables=("wind",))

    def test_rejects_in_sample_validation_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = create_synthetic_stage2(root)
            add_stage1_predictions(prepared, root, training_years=(2000, 2001))
            with self.assertRaises(ValueError):
                load_stage2_manifest(prepared)

    def test_rejects_in_sample_training_inputs_unless_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = create_synthetic_stage2(root)
            add_stage1_predictions(prepared, root, allow_in_sample=False)
            with self.assertRaises(ValueError):
                load_stage2_manifest(prepared)


if __name__ == "__main__":
    unittest.main()
