"""Full-field prediction with the edge context used by patch training."""

import math

import torch
import torch.nn.functional as F

from .model import REFINE


def precipitation_with_context(
    model: REFINE,
    dynamic_lr: torch.Tensor,
    static_lr: torch.Tensor,
    static_hr: torch.Tensor,
    season: torch.Tensor,
) -> torch.Tensor:
    """Reflect both grids before interpolation and the rainfall convolutions.

    Training supervises patch cores inside reflected halos. Supplying the same
    context at a full field's outer edge avoids applying the trained adapter
    to artificial zero-valued climate/terrain/season neighbors. Reflection is
    applied on each native grid, just as in the training dataset.
    """
    if model.precipitation_adapter is None:
        raise ValueError('The model has no precipitation adapter')
    factor = model.config.scale_factor
    # Three 3x3 convolutions need three HR pixels, plus interpolation context.
    halo = math.ceil(3 / factor) + 1
    margin = halo * factor
    # Tiny synthetic grids may be too short for reflection of the whole halo.
    mode = 'reflect' if min(dynamic_lr.shape[-2:]) > halo else 'replicate'
    dynamic = F.pad(dynamic_lr, (halo,) * 4, mode=mode)
    low_static = F.pad(static_lr, (halo,) * 4, mode=mode)
    high_static = F.pad(static_hr, (margin,) * 4, mode=mode)
    baseline = F.interpolate(dynamic, scale_factor=factor, mode='bilinear', align_corners=False)
    terrain = model._terrain_features(low_static, high_static)
    season_hr = season[:, :, None, None].expand(-1, -1, *baseline.shape[-2:])
    residual = model.precipitation_adapter(torch.cat([baseline, terrain, season_hr], dim=1))
    channel = model.config.variable_names.index('prcp')
    predicted = baseline[:, channel:channel + 1] + residual
    return predicted[..., margin:-margin, margin:-margin]


def predict_full_field(
    model: REFINE,
    dynamic_lr: torch.Tensor,
    static_lr: torch.Tensor,
    static_hr: torch.Tensor,
    season: torch.Tensor,
) -> torch.Tensor:
    """Keep temperatures/interior unchanged for these inputs; add rain context."""
    predicted = model(dynamic_lr, static_lr, static_hr, season)
    if 'prcp' not in model.config.outputs:
        return predicted
    # Output channel in the prediction; input channel in dynamic_lr.
    channel = model.config.outputs.index('prcp')
    input_channel = model.config.variable_names.index('prcp')
    if model.precipitation_adapter is not None:
        contextual = precipitation_with_context(model, dynamic_lr, static_lr, static_hr, season)
        # Only interpolation's outer half-cell plus the adapter's receptive
        # radius can see the missing context.
        border = model.config.scale_factor // 2 + 3
    else:
        factor = model.config.scale_factor
        # A whole attention window preserves its alignment on the original
        # grid while moving the backbone/decoder padding outside the domain.
        halo = model.config.window_size
        margin = halo * factor
        mode = 'reflect' if min(dynamic_lr.shape[-2:]) > halo else 'replicate'
        padded_dynamic = F.pad(dynamic_lr, (halo,) * 4, mode=mode)
        padded = model(padded_dynamic, F.pad(static_lr, (halo,) * 4, mode=mode),
                       F.pad(static_hr, (margin,) * 4, mode=mode), season)
        padded_baseline = F.interpolate(padded_dynamic, scale_factor=factor, mode='bilinear', align_corners=False)
        residual = (padded[:, channel:channel + 1] - padded_baseline[:, input_channel:input_channel + 1])
        residual = residual[..., margin:-margin, margin:-margin]
        # Preserve the original bilinear baseline, including zero-head models.
        baseline = F.interpolate(dynamic_lr, scale_factor=factor, mode='bilinear', align_corners=False)
        contextual = baseline[:, input_channel:input_channel + 1] + residual
        # The upsampling/decoder edge band spans two coarse cells. Preserve
        # the original interior rather than replacing it with a second pass.
        border = 2 * factor
    corrected = predicted.clone()
    rainfall = corrected[:, channel:channel + 1]
    rainfall[..., :border, :] = contextual[..., :border, :]
    rainfall[..., -border:, :] = contextual[..., -border:, :]
    rainfall[..., :, :border] = contextual[..., :, :border]
    rainfall[..., :, -border:] = contextual[..., :, -border:]
    return corrected
