"""Rainfall loss options and full-model fine-tune initialization."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from pipeline_02_train import build_parser, load_initial_model
from refine_downscaling.losses import MultivariableLoss
from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.transforms import TransformSpec, specs_from_manifest

VARIABLES = ("tmin", "tmax", "prcp")
MANIFEST = {
    "scale_factor": 4,
    "variables": list(VARIABLES),
    "transforms": {
        "tmin": TransformSpec("tmin", "standard", 0.0, 10.0).to_dict(),
        "tmax": TransformSpec("tmax", "standard", 5.0, 10.0).to_dict(),
        "prcp": TransformSpec("prcp", "log1p_standard", 0.5, 0.75).to_dict(),
    },
}


def loss_inputs(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    prediction = torch.randn(2, 3, 32, 32, generator=generator)
    # Mix small and large residuals so the Huber transition matters.
    target = prediction + torch.randn(2, 3, 32, 32, generator=generator) * torch.tensor([0.05, 0.05, 1.5])[None, :, None, None]
    dynamic = torch.randn(2, 3, 8, 8, generator=generator)
    mask = torch.ones(2, 1, 32, 32)
    return prediction, target, dynamic, mask


def objective(**options) -> MultivariableLoss:
    return MultivariableLoss(VARIABLES, specs_from_manifest(MANIFEST), scale_factor=4, **options)


class RainfallLossOptionTests(unittest.TestCase):
    def test_defaults_reproduce_the_original_objective(self) -> None:
        inputs = loss_inputs()
        default_total, default_parts = objective()(*inputs)
        explicit_total, explicit_parts = objective(
            precipitation_huber_beta=1.0, precipitation_gradient_weight=0.1
        )(*inputs)
        torch.testing.assert_close(default_total, explicit_total)
        for name in default_parts:
            torch.testing.assert_close(default_parts[name], explicit_parts[name])

    def test_huber_beta_changes_only_rainfall(self) -> None:
        inputs = loss_inputs()
        _, base = objective()(*inputs)
        _, tuned = objective(precipitation_huber_beta=0.1)(*inputs)
        torch.testing.assert_close(base["tmin_data"], tuned["tmin_data"])
        torch.testing.assert_close(base["tmax_data"], tuned["tmax_data"])
        self.assertFalse(torch.allclose(base["prcp_data"], tuned["prcp_data"]))

    def test_rainfall_gradient_weight_changes_only_rainfall(self) -> None:
        inputs = loss_inputs()
        _, base = objective(gradient_weight=0.1)(*inputs)
        _, tuned = objective(gradient_weight=0.1, precipitation_gradient_weight=0.3)(*inputs)
        torch.testing.assert_close(base["tmin_data"], tuned["tmin_data"])
        torch.testing.assert_close(base["tmax_data"], tuned["tmax_data"])
        self.assertGreater(float(tuned["prcp_data"]), float(base["prcp_data"]))

    def test_non_positive_beta_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            objective(precipitation_huber_beta=0.0)

    def test_parser_accepts_options(self) -> None:
        args = build_parser().parse_args([
            "--init-model", "x.pt", "--precipitation-huber-beta", "0.1",
            "--precipitation-gradient-weight", "0.3",
        ])
        self.assertEqual(args.init_model, Path("x.pt"))
        self.assertEqual(args.precipitation_huber_beta, 0.1)
        self.assertEqual(args.precipitation_gradient_weight, 0.3)
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--init-model", "a.pt", "--resume", "b.pt"])


class InitialModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = REFINEConfig(
            embed_dim=24, num_groups=1, blocks_per_group=2, num_heads=4, window_size=4,
            scale_factor=4, variable_dropout=0.0, drop_path=0.0,
        )
        torch.manual_seed(0)
        self.source = REFINE(self.config)
        for parameter in self.source.parameters():
            parameter.data.normal_()
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "best.pt"
        torch.save({
            "model": self.source.state_dict(), "model_config": self.config.to_dict(),
            "data_manifest": MANIFEST,
        }, self.path)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_loads_every_weight(self) -> None:
        target = REFINE(self.config)
        load_initial_model(target, self.path, self.config, MANIFEST)
        for name, value in self.source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[name], value)

    def test_rejects_a_different_configuration(self) -> None:
        other = REFINEConfig(**{**self.config.to_dict(), "variable_names": VARIABLES, "drop_path": 0.1})
        with self.assertRaises(ValueError):
            load_initial_model(REFINE(other), self.path, other, MANIFEST)

    def test_rejects_different_normalization(self) -> None:
        manifest = {**MANIFEST, "transforms": {**MANIFEST["transforms"],
                    "prcp": TransformSpec("prcp", "log1p_standard", 0.6, 0.75).to_dict()}}
        with self.assertRaises(ValueError):
            load_initial_model(REFINE(self.config), self.path, self.config, manifest)


if __name__ == "__main__":
    unittest.main()
