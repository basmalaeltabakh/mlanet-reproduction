"""Forecast metrics on the standardised scale: MSE and MAE over all samples, horizons and variates."""
from __future__ import annotations

import torch


class MetricAccumulator:
    """Exact global mean (independent of batch size) of squared and absolute errors."""

    def __init__(self):
        self.sq = 0.0
        self.abs = 0.0
        self.count = 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, true: torch.Tensor) -> None:
        err = (pred.double() - true.double())
        self.sq += float(err.square().sum())
        self.abs += float(err.abs().sum())
        self.count += err.numel()

    @property
    def mse(self) -> float:
        return self.sq / self.count

    @property
    def mae(self) -> float:
        return self.abs / self.count
