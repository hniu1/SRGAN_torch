"""Rainfall-only REFINE models that still read temperature inputs."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from refine_downscaling.inference import predict_full_field
from refine_downscaling.losses import MultivariableLoss
from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.transforms import TransformSpec

SMALL = dict(embed_dim=12, num_groups=1, blocks_per_group=1, num_heads=3, window_size=4,
             variable_dropout=0., drop_path=0.)
SPECS = {
    "tmin": TransformSpec("tmin", "standard", 8.0, 9.0),
    "tmax": TransformSpec("tmax", "standard", 21.0, 9.0),
    "prcp": TransformSpec("prcp", "log1p_standard", 0.7, 1.1),
}


class OutputVariableTests(unittest.TestCase):
    def test_legacy_config_round_trip_is_unchanged(self):
        config = REFINEConfig(**SMALL)
        self.assertNotIn("output_variables", config.to_dict())
        self.assertEqual(REFINEConfig.from_dict(config.to_dict()), config)
        self.assertEqual(config.outputs, config.variable_names)

    def test_rainfall_only_config_round_trip_and_validation(self):
        config = REFINEConfig(output_variables=("prcp",), **SMALL)
        self.assertEqual(REFINEConfig.from_dict(config.to_dict()), config)
        with self.assertRaises(ValueError):
            REFINEConfig(output_variables=("swe",), **SMALL)
        with self.assertRaises(ValueError):
            REFINEConfig(output_variables=("prcp",), precipitation_adapter=True, **SMALL)

    def test_rainfall_only_model_uses_rainfall_baseline_and_temperature_inputs(self):
        torch.manual_seed(5)
        model = REFINE(REFINEConfig(output_variables=("prcp",), **SMALL)).eval()
        self.assertEqual(len(model.decoders), 1)
        dynamic = torch.randn(2, 3, 6, 8)
        inputs = (torch.randn(2, 4, 6, 8), torch.randn(2, 4, 30, 40), torch.randn(2, 2))
        with torch.no_grad():
            zero_head = model(dynamic, *inputs)
            expected = F.interpolate(dynamic, scale_factor=5, mode="bilinear", align_corners=False)[:, 2:3]
            self.assertEqual(tuple(zero_head.shape), (2, 1, 30, 40))
            self.assertTrue(torch.equal(zero_head, expected))
            self.assertTrue(torch.equal(predict_full_field(model, dynamic, *inputs), expected))
            model.decoders[0].output.weight.normal_(std=.05)
            changed = dynamic.clone()
            changed[:, :2] += 1.0  # temperatures only
            self.assertGreater((model(changed, *inputs) - model(dynamic, *inputs)).abs().max().item(), 1e-6)
            full = predict_full_field(model, dynamic, *inputs)
            plain = model(dynamic, *inputs)
        self.assertTrue(torch.equal(full[..., 10:-10, 10:-10], plain[..., 10:-10, 10:-10]))

    def test_conservation_reads_rainfall_input_channel(self):
        torch.manual_seed(7)
        dynamic = torch.randn(2, 3, 4, 4)
        prediction = torch.randn(2, 1, 20, 20)
        target = torch.randn(2, 1, 20, 20)
        mask = torch.ones(2, 1, 20, 20)
        subset = MultivariableLoss(("prcp",), SPECS, scale_factor=5,
                                   input_variable_names=("tmin", "tmax", "prcp"))
        alone = MultivariableLoss(("prcp",), SPECS, scale_factor=5)
        _, a = subset(prediction, target, dynamic, mask)
        _, b = alone(prediction, target, dynamic[:, 2:3], mask)
        torch.testing.assert_close(a["precipitation_conservation"], b["precipitation_conservation"])
        torch.testing.assert_close(a["total"], b["total"])

    def test_precipitation_huber_beta_default_is_original_objective(self):
        prediction, target = torch.full((1, 1, 5, 5), 0.3), torch.zeros(1, 1, 5, 5)
        dynamic, mask = torch.zeros(1, 1, 1, 1), torch.ones(1, 1, 5, 5)
        base = MultivariableLoss(("prcp",), SPECS, scale_factor=5, mae_weight=0., gradient_weight=0.,
                                 precipitation_conservation_weight=0.)
        small = MultivariableLoss(("prcp",), SPECS, scale_factor=5, mae_weight=0., gradient_weight=0.,
                                  precipitation_conservation_weight=0., precipitation_huber_beta=0.1)
        torch.testing.assert_close(base(prediction, target, dynamic, mask)[0], torch.tensor(0.5 * 0.09))
        torch.testing.assert_close(small(prediction, target, dynamic, mask)[0], torch.tensor(0.3 - 0.05))


    def test_decoder_options_round_trip_and_keep_legacy_layout(self):
        legacy = REFINE(REFINEConfig(**SMALL))
        self.assertIn("decoders.0.body.2.weight", legacy.state_dict())
        config = REFINEConfig(output_variables=("prcp",), decoder_norm=True,
                              decoder_output_init_std=0.01, **SMALL)
        self.assertEqual(REFINEConfig.from_dict(config.to_dict()), config)
        model = REFINE(config)
        self.assertGreater(model.decoders[0].output.weight.abs().max().item(), 0.0)
        self.assertEqual(model.decoders[0].output.bias.abs().max().item(), 0.0)
        self.assertIsInstance(model.decoders[0].body[1], torch.nn.GroupNorm)

    def test_warm_start_maps_prcp_decoder_and_reproduces_rainfall(self):
        path = Path(__file__).resolve().parents[1] / "pipeline_02_train.py"
        spec = importlib.util.spec_from_file_location("pipeline_02_train", path)
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)
        torch.manual_seed(11)
        source = REFINE(REFINEConfig(**SMALL)).eval()
        with torch.no_grad():
            for decoder in source.decoders:
                decoder.output.weight.normal_(std=0.05)
        manifest = {"variables": ["tmin", "tmax", "prcp"], "scale_factor": 5}
        target = REFINE(REFINEConfig(output_variables=("prcp",), **SMALL)).eval()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "source.pt"
            torch.save({"model": source.state_dict(), "model_config": source.config.to_dict(),
                        "data_manifest": manifest}, checkpoint)
            report = train.initialize_from_model(target, checkpoint, manifest)
            self.assertEqual(report["decoder_source_indices"], {"prcp": 2})
            inputs = (torch.randn(1, 3, 6, 8), torch.randn(1, 4, 6, 8), torch.randn(1, 4, 30, 40), torch.randn(1, 2))
            with torch.no_grad():
                torch.testing.assert_close(target(*inputs), source(*inputs)[:, 2:3])
            mismatched = REFINE(REFINEConfig(output_variables=("prcp",), decoder_norm=True, **SMALL))
            with self.assertRaises(ValueError):
                train.initialize_from_model(mismatched, checkpoint, manifest)


if __name__ == "__main__":
    unittest.main()
