from __future__ import annotations

import torch
from torch import nn


class CompositeRegressionLoss(nn.Module):
    def __init__(self, primary: str, auxiliary_weight: float = 0.0, smooth_l1_beta: float = 1.0) -> None:
        super().__init__()
        self.primary = primary
        self.auxiliary_weight = auxiliary_weight
        self.l1 = nn.L1Loss()
        self.mse = nn.MSELoss()
        self.smooth_l1 = nn.SmoothL1Loss(beta=smooth_l1_beta)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.primary == "l1":
            return self.l1(pred, target)
        if self.primary == "mse":
            return self.mse(pred, target)
        if self.primary == "smooth_l1":
            return self.smooth_l1(pred, target)
        if self.primary == "l1_mse":
            return self.l1(pred, target) + self.auxiliary_weight * self.mse(pred, target)
        if self.primary == "l1_smooth_l1":
            return self.l1(pred, target) + self.auxiliary_weight * self.smooth_l1(pred, target)
        raise ValueError(f"Unsupported loss: {self.primary}")


def make_loss(name: str, smooth_l1_beta: float = 1.0, auxiliary_weight: float = 0.0) -> CompositeRegressionLoss:
    return CompositeRegressionLoss(name, auxiliary_weight=auxiliary_weight, smooth_l1_beta=smooth_l1_beta)
