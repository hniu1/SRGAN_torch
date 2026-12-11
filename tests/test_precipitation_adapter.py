"""Ensure rainfall recovery preserves trained temperatures and checkpoint loading."""
import dataclasses
import io
import unittest

import torch
import torch.nn.functional as F

from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.inference import predict_full_field, precipitation_with_context


class PrecipitationAdapterTests(unittest.TestCase):
    def test_backbone_context_preserves_zero_head_baseline_and_temperature(self):
        torch.manual_seed(23)
        torch.set_num_threads(1)
        model = REFINE(REFINEConfig(embed_dim=12, num_groups=1, blocks_per_group=1,
                                    num_heads=3, window_size=4, variable_dropout=0., drop_path=0.)).eval()
        inputs = (torch.randn(1, 3, 6, 8), torch.randn(1, 4, 6, 8),
                  torch.randn(1, 4, 30, 40), torch.randn(1, 2))
        with torch.no_grad():
            zero_head = predict_full_field(model, *inputs)
            expected = F.interpolate(inputs[0], scale_factor=5, mode='bilinear', align_corners=False)
            self.assertTrue(torch.equal(zero_head, expected))
            model.decoders[2].output.weight.normal_(std=.01)
            original = model(*inputs)
            corrected = predict_full_field(model, *inputs)
        self.assertTrue(torch.equal(original[:, :2], corrected[:, :2]))
        self.assertTrue(torch.equal(original[:, 2, 10:-10, 10:-10], corrected[:, 2, 10:-10, 10:-10]))
        self.assertGreater((original[:, 2] - corrected[:, 2]).abs().max().item(), 1e-6)

    def test_full_field_context_removes_padding_artifact_and_preserves_other_outputs(self):
        torch.manual_seed(13)
        torch.set_num_threads(1)
        model = REFINE(REFINEConfig(embed_dim=12, num_groups=1, blocks_per_group=1,
                                    num_heads=3, window_size=4, precipitation_adapter=True,
                                    variable_dropout=0., drop_path=0.)).eval()
        with torch.no_grad():
            model.precipitation_adapter.output.weight.normal_(std=.1)
            model.precipitation_adapter.output.bias.fill_(.2)
        # Constant physical predictors should not produce rainfall edge spikes.
        inputs = (torch.ones(1, 3, 6, 8), torch.ones(1, 4, 6, 8),
                  torch.ones(1, 4, 30, 40), torch.ones(1, 2))
        with torch.no_grad():
            legacy = model(*inputs)
            corrected = predict_full_field(model, *inputs)
        self.assertTrue(torch.equal(legacy[:, :2], corrected[:, :2]))
        self.assertTrue(torch.equal(legacy[:, 2, 5:-5, 5:-5], corrected[:, 2, 5:-5, 5:-5]))
        torch.testing.assert_close(corrected[:, 2], corrected[:, 2, 15:16, 20:21].expand_as(corrected[:, 2]),
                                   atol=1e-6, rtol=1e-6)
        self.assertGreater((legacy[:, 2] - corrected[:, 2]).abs().max().item(), .01)

    def test_context_matches_reflected_training_patch_at_domain_corner(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        model = REFINE(REFINEConfig(embed_dim=12, num_groups=1, blocks_per_group=1,
                                    num_heads=3, precipitation_adapter=True)).eval()
        with torch.no_grad():
            model.precipitation_adapter.output.weight.normal_(std=.05)
        dynamic = torch.randn(1, 3, 12, 16)
        low = torch.randn(1, 4, 12, 16)
        high = torch.randn(1, 4, 60, 80)
        season = torch.randn(1, 2)
        # The top-left 8x8 LR training core has a two-cell reflected halo.
        patch_dynamic = F.pad(dynamic, (2,) * 4, mode='reflect')[..., :12, :12]
        patch_low = F.pad(low, (2,) * 4, mode='reflect')[..., :12, :12]
        patch_high = F.pad(high, (10,) * 4, mode='reflect')[..., :60, :60]
        baseline = F.interpolate(patch_dynamic, scale_factor=5, mode='bilinear', align_corners=False)
        terrain = model._terrain_features(patch_low, patch_high)
        features = torch.cat([baseline, terrain, season[:, :, None, None].expand(-1, -1, 60, 60)], dim=1)
        with torch.no_grad():
            expected = (baseline[:, 2:3] + model.precipitation_adapter(features))[..., 10:50, 10:50]
            actual = precipitation_with_context(model, dynamic, low, high, season)[..., :40, :40]
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_adapter_learns_without_changing_temperature_or_backbone(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        config = REFINEConfig(embed_dim=12, num_groups=1, blocks_per_group=1,
                              num_heads=3, window_size=4, scale_factor=5,
                              variable_dropout=0., drop_path=0.)
        original = REFINE(config).eval()
        # Simulate trained heads, so preserving temperature is a real check.
        with torch.no_grad():
            for decoder in original.decoders:
                decoder.output.weight.normal_(std=.01)
                decoder.output.bias.fill_(.03)
        adapted = REFINE(dataclasses.replace(config, precipitation_adapter=True)).eval()
        self.assertFalse(adapted.decoders[2].output.weight.requires_grad)
        missing = adapted.load_state_dict(original.state_dict(), strict=False)
        self.assertTrue(all(k.startswith('precipitation_adapter.') for k in missing.missing_keys))
        self.assertFalse(missing.unexpected_keys)
        adapted.requires_grad_(False)
        adapted.precipitation_adapter.requires_grad_(True)
        inputs = (torch.randn(2, 3, 4, 4), torch.randn(2, 4, 4, 4),
                  torch.randn(2, 4, 20, 20), torch.randn(2, 2))
        before = original(*inputs).detach()
        baseline = F.interpolate(inputs[0], scale_factor=5, mode='bilinear', align_corners=False)
        target = baseline[:, 2:3]+.1*inputs[2][:, :1]
        optimizer = torch.optim.Adam(adapted.precipitation_adapter.parameters(), lr=1e-3)
        initial_loss = F.mse_loss(adapted(*inputs)[:, 2:3], target).item()
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(adapted(*inputs)[:, 2:3], target)
            loss.backward()
            optimizer.step()
        after = adapted(*inputs).detach()
        self.assertTrue(torch.equal(before[:, :2], after[:, :2]))
        self.assertLess(F.mse_loss(after[:, 2:3], target).item(), initial_loss*.8)
        for name, parameter in adapted.named_parameters():
            if not name.startswith('precipitation_adapter.'):
                self.assertIsNone(parameter.grad, name)
                self.assertTrue(torch.equal(parameter, original.state_dict()[name]), name)
        buffer = io.BytesIO()
        torch.save({'model_config': adapted.config.to_dict(), 'model': adapted.state_dict()}, buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer, weights_only=True)
        restored = REFINE(REFINEConfig.from_dict(checkpoint['model_config'])).eval()
        restored.load_state_dict(checkpoint['model'])
        self.assertTrue(torch.equal(after, restored(*inputs).detach()))

    def test_legacy_configuration_defaults_to_original_architecture(self):
        legacy = REFINEConfig().to_dict()
        legacy.pop('precipitation_adapter')
        self.assertFalse(REFINEConfig.from_dict(legacy).precipitation_adapter)
        with self.assertRaisesRegex(ValueError, 'requires a prcp'):
            REFINEConfig(variable_names=('tmin', 'tmax'), precipitation_adapter=True)

    def test_precipitation_only_adapter_has_no_unused_trainable_backbone(self):
        model = REFINE(REFINEConfig(variable_names=('prcp',), precipitation_adapter=True,
                                    embed_dim=12, num_groups=1, blocks_per_group=1,
                                    num_heads=3, window_size=4))
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all(name.startswith('precipitation_adapter.') for name in trainable))


if __name__ == '__main__':
    unittest.main()
