"""mLSTM (matrix LSTM) cell and layer.

Derived independently from the xLSTM paper (Beck et al., arXiv 2405.04517): single-cell equations
(Eqs. 19-27), stabilised parallel form (Appendix A.3, Eqs. 79-86), plus the pre-up-projection block structure
(Fig. 3). Behaviour target: the released mLANet code (primary reproduction), see docs/ARCHITECTURE.md section 4.

Conventions (all tensors float):
  q, k, v      : (B, NH, S, DH)       key scaling 1/sqrt(DH) is applied *inside* the functions
  i_pre, f_pre : (B, NH, S, 1)        gate pre-activations; i = exp(i_pre), f = sigmoid(f_pre)
  returns h    : (B, NH, S, DH)       pre-output-gate hidden state
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


# --------------------------------------------------------------------------- functional cell
def mlstm_recurrent(q, k, v, i_pre, f_pre, eps: float = 1e-6) -> torch.Tensor:
    """Stabilised recurrent form (xLSTM Eqs. 19-21 with the exponential-gate stabiliser).

    C_t = f_t C_{t-1} + i_t v_t k_t^T,  n_t = f_t n_{t-1} + i_t k_t,  h_t = C_t q_t / max(|n_t^T q_t|, 1),
    evaluated on stabilised states (C, n scaled by exp(-m_t)), which turns the floor 1 into exp(-m_t).
    """
    B, NH, S, DH = q.shape
    log_f = F.logsigmoid(f_pre)
    ks = k / math.sqrt(DH)
    C = q.new_zeros(B, NH, DH, DH)
    n = q.new_zeros(B, NH, DH, 1)
    m = q.new_zeros(B, NH, 1, 1)
    out = []
    for t in range(S):
        qt = q[:, :, t, :].unsqueeze(-1)               # (B, NH, DH, 1)
        kt = ks[:, :, t, :].unsqueeze(-1)
        vt = v[:, :, t, :].unsqueeze(-1)
        it = i_pre[:, :, t:t + 1, :]                    # (B, NH, 1, 1)
        lf = log_f[:, :, t:t + 1, :]
        m_new = torch.maximum(lf + m, it)
        f_act = torch.exp(lf + m - m_new)
        i_act = torch.exp(it - m_new)
        C = f_act * C + i_act * (vt @ kt.transpose(-1, -2))     # matrix memory, covariance update
        n = f_act * n + i_act * kt
        num = C @ qt                                             # (B, NH, DH, 1)
        den = torch.maximum((n.transpose(-1, -2) @ qt).abs(), torch.exp(-m_new)) + eps
        out.append((num / den).squeeze(-1))
        m = m_new
    return torch.stack(out, dim=2)                     # (B, NH, S, DH)


def mlstm_parallel(q, k, v, i_pre, f_pre, eps: float = 1e-6) -> torch.Tensor:
    """Stabilised parallel form (xLSTM Appendix A.3, Eqs. 79-86). Used for training."""
    B, NH, S, DH = q.shape
    log_f = F.logsigmoid(f_pre)                                     # (B, NH, S, 1)
    cum = torch.cumsum(log_f, dim=2)                                # F_i = sum_{k<=i} log f_k
    log_decay = cum - cum.transpose(2, 3)                           # [i, j] = sum_{k=j+1..i} log f_k
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device))
    d_tilde = torch.where(causal, log_decay + i_pre.transpose(2, 3), q.new_full((), float("-inf")))   # Eq. 79
    m = d_tilde.amax(dim=-1, keepdim=True)                          # Eq. 80, row-wise max
    d_stab = torch.exp(d_tilde - m)                                 # Eq. 81
    c_tilde = (q @ (k / math.sqrt(DH)).transpose(-1, -2)) * d_stab  # Eq. 82
    b = c_tilde.sum(dim=-1, keepdim=True)                           # Eq. 83
    norm = torch.maximum(b.abs(), torch.exp(-m))                    # Eq. 84
    return (c_tilde / (norm + eps)) @ v                             # Eqs. 85-86


# --------------------------------------------------------------------------- building blocks
class HeadwiseLayerNorm(nn.Module):
    """Head-wise normalisation of ``(B, NH, S, DH)``: GroupNorm with NH groups over NH*DH channels per token.

    Learnable scale is parameterised as ``1 + w`` (w initialised to 0); no bias.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, NH, S, DH = x.shape
        y = x.transpose(1, 2).reshape(B * S, NH * DH)
        y = F.group_norm(y, num_groups=NH, weight=1.0 + self.weight, bias=None, eps=self.eps)
        return y.view(B, S, NH, DH).transpose(1, 2)


class BlockDiagLinear(nn.Module):
    """Linear map that is block-diagonal: the feature axis is cut into ``dim // block`` blocks of size
    ``block`` and each block has its own ``block x block`` matrix (shared across positions)."""

    def __init__(self, dim: int, block: int, bias: bool = True):
        super().__init__()
        if dim % block:
            raise ValueError(f"dim {dim} not divisible by block {block}")
        self.dim, self.block = dim, block
        self.weight = nn.Parameter(torch.empty(dim // block, block, block))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        y = torch.einsum("...hi,hoi->...ho", x.reshape(*shp[:-1], self.dim // self.block, self.block), self.weight)
        y = y.reshape(shp)
        return y + self.bias if self.bias is not None else y


class CausalDepthwiseConv1d(nn.Module):
    """Depthwise convolution over the sequence axis of ``(B, S, F)`` with left padding (output t sees <= t)."""

    def __init__(self, features: int, kernel_size: int):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(features, features, kernel_size, padding=self.pad, groups=features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x.transpose(1, 2))
        return y[..., : y.shape[-1] - self.pad].transpose(1, 2) if self.pad else y.transpose(1, 2)


# --------------------------------------------------------------------------- cell and layer
class MLSTMCell(nn.Module):
    """Multi-head mLSTM cell with per-head *scalar* gates computed from the concatenation ``[q; k; v]``
    (released-code design; xLSTM Eqs. 25-26 write the gates as functions of the input x_t).

    ``forward(q, k, v)`` takes ``(B, S, I)`` tensors and returns the head-normalised ``(B, S, I)`` state.
    ``mode`` is ``"parallel"`` (training) or ``"recurrent"`` (mathematical oracle used by the tests).
    """

    def __init__(self, inner_dim: int, num_heads: int, mode: str = "parallel"):
        super().__init__()
        if inner_dim % num_heads:
            raise ValueError(f"inner_dim {inner_dim} not divisible by num_heads {num_heads}")
        if mode not in ("parallel", "recurrent"):
            raise ValueError(mode)
        self.inner_dim, self.num_heads, self.mode = inner_dim, num_heads, mode
        self.igate = nn.Linear(3 * inner_dim, num_heads)
        self.fgate = nn.Linear(3 * inner_dim, num_heads)
        self.outnorm = HeadwiseLayerNorm(inner_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.fgate.weight)
        with torch.no_grad():
            self.fgate.bias.copy_(torch.linspace(3.0, 6.0, self.num_heads))
        nn.init.zeros_(self.igate.weight)
        nn.init.normal_(self.igate.bias, mean=0.0, std=0.1)
        nn.init.zeros_(self.outnorm.weight)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, S, I = q.shape
        NH = self.num_heads
        gate_in = torch.cat([q, k, v], dim=-1)                              # (B, S, 3I)
        i_pre = self.igate(gate_in).transpose(1, 2).unsqueeze(-1)           # (B, NH, S, 1)
        f_pre = self.fgate(gate_in).transpose(1, 2).unsqueeze(-1)
        split = lambda t: t.view(B, S, NH, I // NH).transpose(1, 2)         # (B, NH, S, DH)
        fn = mlstm_parallel if self.mode == "parallel" else mlstm_recurrent
        h = fn(split(q), split(k), split(v), i_pre, f_pre)
        return self.outnorm(h).transpose(1, 2).reshape(B, S, I)


def _small_init(w: torch.Tensor, dim: int) -> None:
    nn.init.normal_(w, mean=0.0, std=math.sqrt(2.0 / (5.0 * dim)))


class MLSTMLayer(nn.Module):
    """mLSTM block with pre up-projection (xLSTM Fig. 3, right), without outer LayerNorm/residual.

    x (B,S,E) -> proj_up -> (x_m, z) -> conv(x_m) -> SiLU -> q,k ; v from x_m -> cell -> + skip*conv -> * SiLU(z)
    -> proj_down -> dropout.  Inner width ``I = ceil(proj_factor * E / 64) * 64``.
    """

    def __init__(
        self,
        embedding_dim: int,
        proj_factor: float = 1.0,
        num_heads: int = 4,
        qkv_block: int = 4,
        conv_kernel: int = 8,
        bias: bool = True,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.inner_dim = int(math.ceil(proj_factor * embedding_dim / 64.0) * 64)
        I = self.inner_dim
        self.proj_up = nn.Linear(embedding_dim, 2 * I, bias=bias)
        self.conv = CausalDepthwiseConv1d(I, conv_kernel)
        self.q_proj = BlockDiagLinear(I, qkv_block, bias=bias)
        self.k_proj = BlockDiagLinear(I, qkv_block, bias=bias)
        self.v_proj = BlockDiagLinear(I, qkv_block, bias=bias)
        self.cell = MLSTMCell(I, num_heads)
        self.skip = nn.Parameter(torch.ones(I))
        self.proj_down = nn.Linear(I, embedding_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        E = self.embedding_dim
        _small_init(self.proj_up.weight, E)
        nn.init.normal_(self.proj_down.weight, mean=0.0, std=2.0 / math.sqrt(E))   # wang init, one block
        for lin in (self.proj_up, self.proj_down):
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)
        for proj in (self.q_proj, self.k_proj, self.v_proj):
            _small_init(proj.weight, E)          # uses the embedding dim, not the inner dim (as released)
        nn.init.ones_(self.skip)
        self.cell.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_m, z = self.proj_up(x).chunk(2, dim=-1)
        x_c = F.silu(self.conv(x_m))
        h = self.cell(self.q_proj(x_c), self.k_proj(x_c), self.v_proj(x_m))
        h = (h + self.skip * x_c) * F.silu(z)
        return self.dropout(self.proj_down(h))
