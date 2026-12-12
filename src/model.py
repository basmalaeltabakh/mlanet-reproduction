"""mLANet model assembly.

Primary reproduction = behaviour of the released code (docs/ARCHITECTURE.md section 0/1). Every deviation from it
is an explicit, named config option (ablations A1-A5); defaults are the primary reproduction.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Optional

import torch
from torch import nn

from src.aeccm import AECCM
from src.embedding import PyramidalRNNEmbedding
from src.mlstm import MLSTMLayer
from src.revin import RevIN


@dataclass
class ModelConfig:
    seq_len: int = 720
    pred_len: int = 96
    enc_in: int = 7                                  # number of variates N
    d_model: int = 512
    conv_windows: list = field(default_factory=lambda: [24, 48, 72, 144])
    pre_conv_channels: int = 128
    rnn_mix_temperature: float = 0.002
    pre_mix_mode: str = "released"                   # A5: "intended"
    mlstm_num_heads: int = 4                         # A4: 8
    mlstm_qkv_block: int = 4                         # A4: 8
    mlstm_conv_kernel: int = 8
    mlstm_proj_factor: float = 1.0
    mlstm_bias: bool = True
    mlstm_dropout: float = 0.4
    share_weights: bool = True                       # A1: False
    use_aeccm: bool = True                           # A6 (paper Table 6, "w/o AECCM"): False
    aeccm_mode: str = "flat_reshape"                 # A3: "channel_split"
    aeccm_inplanes: int = 8
    aeccm_ratio: float = 0.5
    wiring: str = "released"                         # A2: "fig1"
    final_dropout: float = 0.4
    context_length: Optional[int] = None             # released mask size; only checked (>= enc_in)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**d)


class MLANet(nn.Module):
    """``(B, L, N) -> (B, H, N)``."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.wiring not in ("released", "fig1"):
            raise ValueError(f"wiring must be 'released' or 'fig1', got {cfg.wiring!r}")
        if cfg.context_length is not None and cfg.context_length < cfg.enc_in:
            raise ValueError(f"context_length {cfg.context_length} < number of variates {cfg.enc_in}")
        self.cfg = cfg
        D = cfg.d_model
        self.revin = RevIN(cfg.enc_in)
        self.pre = PyramidalRNNEmbedding(
            cfg.conv_windows, D, cfg.rnn_mix_temperature, cfg.pre_conv_channels, cfg.pre_mix_mode
        )
        self.aeccm = AECCM(D, cfg.aeccm_inplanes, cfg.aeccm_ratio, cfg.aeccm_mode) if cfg.use_aeccm else None

        def make_mlstm() -> MLSTMLayer:
            return MLSTMLayer(
                D, cfg.mlstm_proj_factor, cfg.mlstm_num_heads, cfg.mlstm_qkv_block,
                cfg.mlstm_conv_kernel, cfg.mlstm_bias, cfg.mlstm_dropout,
            )

        self.mlstm = make_mlstm()
        self.mlstm2 = None if cfg.share_weights else make_mlstm()    # None -> reuse self.mlstm
        self.norm = nn.LayerNorm(D)
        self.dropout = nn.Dropout(cfg.final_dropout)
        self.head = nn.Linear(D, cfg.pred_len, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        x_n, stats = self.revin(x)                       # (B, L, N)
        x_e = self.pre(x_n)                              # (B, N, D)   one token per variate
        a = self.aeccm(x_e) if self.aeccm is not None else None   # (B, N, D)
        second = self.mlstm if self.mlstm2 is None else self.mlstm2

        m1 = self.mlstm(x_e)
        if a is not None:
            m1 = m1 * a                                  # AECCM output gates the first mLSTM pass
        m_o = m1 + x_e
        l_o = self.norm(m_o)
        if cfg.wiring == "released":
            out = self.dropout(l_o + second(m_o) + x_e)  # 2nd mLSTM reads the pre-LayerNorm tensor
        else:                                            # "fig1": 2nd mLSTM after LayerNorm
            out = self.dropout(second(l_o) + m_o + x_e)
        y = self.head(out).transpose(1, 2)               # (B, H, N)
        y = self.revin.denormalize(y, stats)
        return y[:, -cfg.pred_len:, :]
