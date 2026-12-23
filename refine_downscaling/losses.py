"""Balanced multivariable objectives and physical consistency penalties."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transforms import (
    PRECIPITATION_NAMES,
    RUNOFF_NAMES,
    TEMPERATURE_NAMES,
    TransformSpec,
    inverse_torch,
)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(1)
    mask = mask.expand_as(values)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def gradient_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dx_pred = prediction[..., :, 1:] - prediction[..., :, :-1]
    dx_true = target[..., :, 1:] - target[..., :, :-1]
    dy_pred = prediction[..., 1:, :] - prediction[..., :-1, :]
    dy_true = target[..., 1:, :] - target[..., :-1, :]
    mask_x = mask[..., :, 1:] * mask[..., :, :-1]
    mask_y = mask[..., 1:, :] * mask[..., :-1, :]
    return masked_mean(torch.abs(dx_pred - dx_true), mask_x) + masked_mean(
        torch.abs(dy_pred - dy_true), mask_y
    )


class MultivariableLoss(nn.Module):
    def __init__(
        self,
        variable_names: Sequence[str],
        specs: Mapping[str, TransformSpec],
        variable_weights: Mapping[str, float] | None = None,
        huber_weight: float = 1.0,
        mae_weight: float = 0.1,
        gradient_weight: float = 0.1,
        temperature_order_weight: float = 0.05,
        precipitation_conservation_weight: float = 0.05,
        scale_factor: int = 4,
        precipitation_huber_beta: float = 1.0,
        precipitation_gradient_weight: float | None = None,
        input_variable_names: Sequence[str] | None = None,
        runoff_conservation_weight: float = 0.05,
        runoff_huber_beta: float = 1.0,
        runoff_gradient_weight: float | None = None,
        temperature_huber_beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.variable_names = tuple(variable_names)
        # Channel order of dynamic_lr; defaults to the predicted variables.
        self.input_variable_names = tuple(input_variable_names or variable_names)
        if set(self.variable_names) - set(self.input_variable_names):
            raise ValueError("Every predicted variable must also be an input variable")
        if precipitation_huber_beta <= 0.0:
            raise ValueError("precipitation_huber_beta must be positive")
        if runoff_huber_beta <= 0.0:
            raise ValueError("runoff_huber_beta must be positive")
        if temperature_huber_beta <= 0.0:
            raise ValueError("temperature_huber_beta must be positive")
        # Huber transition for rainfall/runoff/temperature in transformed units. The
        # default 1.0 is the original objective; a smaller value scores larger detail
        # errors with the linear (L1) branch instead of the quadratic one.
        self.precipitation_huber_beta = float(precipitation_huber_beta)
        self.runoff_huber_beta = float(runoff_huber_beta)
        self.temperature_huber_beta = float(temperature_huber_beta)
        # None keeps rainfall/runoff on the shared gradient weight.
        self.precipitation_gradient_weight = (
            None if precipitation_gradient_weight is None else float(precipitation_gradient_weight)
        )
        self.runoff_gradient_weight = (
            None if runoff_gradient_weight is None else float(runoff_gradient_weight)
        )
        self.specs = dict(specs)
        self.variable_weights = {
            name: float((variable_weights or {}).get(name, 1.0)) for name in self.variable_names
        }
        self.huber_weight = float(huber_weight)
        self.mae_weight = float(mae_weight)
        self.gradient_weight = float(gradient_weight)
        self.temperature_order_weight = float(temperature_order_weight)
        self.precipitation_conservation_weight = float(precipitation_conservation_weight)
        self.runoff_conservation_weight = float(runoff_conservation_weight)
        self.scale_factor = int(scale_factor)

    def _inverse(self, values: torch.Tensor, channel: int) -> torch.Tensor:
        return inverse_torch(values[:, channel:channel + 1], self.specs[self.variable_names[channel]])

    def _channel_mask(self, mask: torch.Tensor, channel: int, count: int) -> torch.Tensor:
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.shape[1] == 1:
            return mask
        if mask.shape[1] == count:
            return mask[:, channel:channel + 1]
        raise ValueError(f"Mask channel count {mask.shape[1]} does not match 1 or {count}")

    def _conservation_loss(
        self,
        prediction: torch.Tensor,
        dynamic_lr: torch.Tensor,
        channel: int,
        channel_mask: torch.Tensor,
        lr_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        name = self.variable_names[channel]
        prediction_raw = self._inverse(prediction, channel).clamp_min(0.0)
        lr_index = self.input_variable_names.index(name)
        lr_raw = inverse_torch(
            dynamic_lr[:, lr_index:lr_index + 1], self.specs[name]
        ).clamp_min(0.0)
        coarse_prediction = F.avg_pool2d(
            prediction_raw, kernel_size=self.scale_factor, stride=self.scale_factor
        )
        coarse_mask = (
            F.avg_pool2d(channel_mask, kernel_size=self.scale_factor, stride=self.scale_factor)
            > 0.999
        ).to(channel_mask.dtype)
        if lr_mask is not None:
            lr_channel_mask = self._channel_mask(lr_mask, lr_index, len(self.input_variable_names))
            coarse_mask = coarse_mask * (lr_channel_mask > 0.5).to(coarse_mask.dtype)
        return masked_mean(
            torch.abs(torch.log1p(coarse_prediction) - torch.log1p(lr_raw)),
            coarse_mask,
        )

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        dynamic_lr: torch.Tensor,
        loss_mask: torch.Tensor,
        lr_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if prediction.shape != target.shape:
            raise ValueError(f"Prediction/target shape mismatch: {prediction.shape}, {target.shape}")
        # Always evaluate losses and physical conservation in float32 for precision under AMP.
        prediction = prediction.float()
        target = target.float()
        dynamic_lr = dynamic_lr.float()
        loss_mask = loss_mask.float()
        if lr_mask is not None:
            lr_mask = lr_mask.float()
        components: Dict[str, torch.Tensor] = {}
        total = prediction.new_zeros(())
        n_outputs = len(self.variable_names)
        for channel, name in enumerate(self.variable_names):
            pred = prediction[:, channel:channel + 1]
            truth = target[:, channel:channel + 1]
            channel_mask = self._channel_mask(loss_mask, channel, n_outputs)
            lname = name.lower()
            is_precipitation = lname in PRECIPITATION_NAMES
            is_runoff = lname in RUNOFF_NAMES
            is_temperature = lname in TEMPERATURE_NAMES
            if is_precipitation:
                beta = self.precipitation_huber_beta
                gradient_weight = (
                    self.precipitation_gradient_weight
                    if self.precipitation_gradient_weight is not None
                    else self.gradient_weight
                )
            elif is_runoff:
                beta = self.runoff_huber_beta
                gradient_weight = (
                    self.runoff_gradient_weight
                    if self.runoff_gradient_weight is not None
                    else self.gradient_weight
                )
            elif is_temperature:
                beta = self.temperature_huber_beta
                gradient_weight = self.gradient_weight
            else:
                beta = 1.0
                gradient_weight = self.gradient_weight
            huber = masked_mean(F.smooth_l1_loss(pred, truth, reduction="none", beta=beta), channel_mask)
            mae = masked_mean(torch.abs(pred - truth), channel_mask)
            gradients = gradient_loss(pred, truth, channel_mask)
            channel_loss = (
                self.huber_weight * huber
                + self.mae_weight * mae
                + gradient_weight * gradients
            ) * self.variable_weights[name]
            components[f"{name}_data"] = channel_loss
            total = total + channel_loss

        if "tmin" in self.variable_names and "tmax" in self.variable_names:
            tmin_index = self.variable_names.index("tmin")
            tmax_index = self.variable_names.index("tmax")
            tmin = self._inverse(prediction, tmin_index)
            tmax = self._inverse(prediction, tmax_index)
            order_mask = (
                self._channel_mask(loss_mask, tmin_index, n_outputs)
                * self._channel_mask(loss_mask, tmax_index, n_outputs)
            )
            order = masked_mean(F.relu(tmin - tmax), order_mask)
            components["temperature_order"] = order
            total = total + self.temperature_order_weight * order

        precip_index = next(
            (index for index, name in enumerate(self.variable_names) if name.lower() in PRECIPITATION_NAMES),
            None,
        )
        if precip_index is not None and self.precipitation_conservation_weight > 0.0:
            conservation = self._conservation_loss(
                prediction,
                dynamic_lr,
                precip_index,
                self._channel_mask(loss_mask, precip_index, n_outputs),
                lr_mask,
            )
            components["precipitation_conservation"] = conservation
            total = total + self.precipitation_conservation_weight * conservation

        runoff_index = next(
            (index for index, name in enumerate(self.variable_names) if name.lower() in RUNOFF_NAMES),
            None,
        )
        if runoff_index is not None and self.runoff_conservation_weight > 0.0:
            runoff_conservation = self._conservation_loss(
                prediction,
                dynamic_lr,
                runoff_index,
                self._channel_mask(loss_mask, runoff_index, n_outputs),
                lr_mask,
            )
            components["runoff_conservation"] = runoff_conservation
            total = total + self.runoff_conservation_weight * runoff_conservation

        components["total"] = total
        return total, components
