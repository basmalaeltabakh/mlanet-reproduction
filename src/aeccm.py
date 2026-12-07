"""Attention-Enhanced Convolutional Context Module (AECCM).

Structurally a global-context block: attention pooling over a 2-D map, two bottleneck conv branches (1x1 and 3x3)
applied to the pooled context, a 1x1 fusion, and a broadcast residual add. Behaviour target: the released mLANet
code (primary reproduction); see docs/ARCHITECTURE.md section 5. Independent implementation.

Modes (how ``(B, N, D)`` becomes a 2-D map ``(B, C, N, D/C)``):
  ``"flat_reshape"``  released behaviour: a plain memory reshape (channels mix tokens and features).
  ``"channel_split"`` ablation A3: cut the feature axis into C groups (``(B,N,C,D/C)`` -> permute).
"""
from __future__ import annotations

import torch
from torch import nn


class AECCM(nn.Module):
    def __init__(self, d_model: int, inplanes: int = 8, ratio: float = 0.5, mode: str = "flat_reshape"):
        super().__init__()
        if mode not in ("flat_reshape", "channel_split"):
            raise ValueError(f"mode must be 'flat_reshape' or 'channel_split', got {mode!r}")
        if d_model % inplanes:
            raise ValueError(f"d_model {d_model} not divisible by inplanes {inplanes}")
        self.d_model, self.inplanes, self.mode = d_model, inplanes, mode
        planes = int(inplanes * ratio)
        if planes < 1:
            raise ValueError(f"ratio {ratio} gives no bottleneck planes for inplanes={inplanes}")
        self.planes = planes

        self.conv_mask = nn.Conv2d(inplanes, 1, kernel_size=1)
        self.branch_1x1 = nn.Sequential(
            nn.Conv2d(inplanes, planes, 1), nn.LayerNorm([planes, 1, 1]), nn.ReLU(inplace=True),
            nn.Conv2d(planes, inplanes, 1),
        )
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(inplanes, planes, 3, padding=1), nn.LayerNorm([planes, 1, 1]), nn.ReLU(inplace=True),
            nn.Conv2d(planes, inplanes, 3, padding=1),
        )
        self.fuse = nn.Conv2d(inplanes, inplanes, 1)

    # ---- 1-D <-> 2-D layout
    def to_2d(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        C, F = self.inplanes, D // self.inplanes
        if self.mode == "flat_reshape":
            return x.reshape(B, C, N, F)
        return x.reshape(B, N, C, F).permute(0, 2, 1, 3)

    def from_2d(self, x4: torch.Tensor) -> torch.Tensor:
        B, C, N, F = x4.shape
        if self.mode == "flat_reshape":
            return x4.reshape(B, N, C * F)
        return x4.permute(0, 2, 1, 3).reshape(B, N, C * F)

    # ---- global context ("spatial attention")
    def context(self, x4: torch.Tensor) -> torch.Tensor:
        B, C, N, F = x4.shape
        attn = torch.softmax(self.conv_mask(x4).reshape(B, 1, N * F), dim=-1)      # (B, 1, N*F)
        return (x4.reshape(B, C, N * F) * attn).sum(dim=-1).reshape(B, C, 1, 1)    # (B, C, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, N, {self.d_model}), got {tuple(x.shape)}")
        x4 = self.to_2d(x)
        ctx = self.context(x4)
        out = x4 + self.fuse(self.branch_3x3(ctx) + self.branch_1x1(ctx))
        return self.from_2d(out)
