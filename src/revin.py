"""Reversible instance normalisation (RevIN), per-variate, with learnable affine parameters.

Behaviour target: the released mLANet code (primary reproduction), see docs/ARCHITECTURE.md section 2.
Independent implementation written from that behavioural description.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn


class RevINStats(NamedTuple):
    mean: torch.Tensor  # (B, N, 1)
    var: torch.Tensor   # (B, N, 1), biased variance over the time axis


class RevIN(nn.Module):
    """Normalise each (sample, variate) series over time; undo it on the forecast.

    Shapes: input ``(B, L, N)`` -> output ``(B, L, N)``; ``denormalize`` takes ``(B, H, N)``.

    Released-code details that are kept on purpose:
      * affine parameters ``gamma``/``beta`` have shape ``(N, 1)`` (per variate);
      * variance is the biased one; the *forward* pass clamps it at ``eps`` before ``rsqrt``;
      * the *reverse* pass multiplies by ``sqrt(var)`` **without** clamping (asymmetric);
      * ``gamma`` is clamped away from zero in the reverse pass via ``sign(gamma) * max(|gamma|, eps)``
        (note ``sign(0) = 0``, so an exactly-zero gamma would divide by zero, as in the release).
    """

    def __init__(self, num_variates: int, eps: float = 1e-5):
        super().__init__()
        self.num_variates = num_variates
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_variates, 1))
        self.beta = nn.Parameter(torch.zeros(num_variates, 1))

    def normalize(self, x: torch.Tensor) -> tuple[torch.Tensor, RevINStats]:
        if x.dim() != 3 or x.shape[-1] != self.num_variates:
            raise ValueError(f"expected (B, L, {self.num_variates}), got {tuple(x.shape)}")
        xt = x.transpose(1, 2)                                   # (B, N, L)
        mean = xt.mean(dim=-1, keepdim=True)
        var = xt.var(dim=-1, unbiased=False, keepdim=True)
        xn = (xt - mean) * var.clamp(min=self.eps).rsqrt()
        xn = xn * self.gamma + self.beta
        return xn.transpose(1, 2), RevINStats(mean, var)

    def denormalize(self, y: torch.Tensor, stats: RevINStats) -> torch.Tensor:
        if y.dim() != 3 or y.shape[-1] != self.num_variates:
            raise ValueError(f"expected (B, H, {self.num_variates}), got {tuple(y.shape)}")
        yt = y.transpose(1, 2)                                   # (B, N, H)
        gamma = torch.sign(self.gamma) * self.gamma.abs().clamp(min=self.eps)
        out = (yt - self.beta) / gamma
        out = out * stats.var.sqrt() + stats.mean
        return out.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, RevINStats]:
        return self.normalize(x)
