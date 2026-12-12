"""Pyramidal RNN Embedding (PRE): multi-scale conv pyramid + GRU summaries, one token per variate.

Reference: PRformer (Yu et al., arXiv 2408.10483). Behaviour target: the released mLANet code
(primary reproduction), docs/ARCHITECTURE.md section 3. Independent implementation.

Each variate is embedded on its own (channel independence): ``(B, L, N) -> (B, N, D)``.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import torch
from torch import nn


# --------------------------------------------------------------------------- pyramid layout
def split_windows(windows: Sequence[int]) -> list[list[int]]:
    """Partition ascending window lengths into chains in which every element divides the next.

    Greedy rule (docs/ARCHITECTURE.md 3.1): repeatedly scan from the largest window to the
    smallest; the first unlabelled window opens a chain, and a smaller window ``w`` joins it when
    ``last % w == 0`` and (``w`` is still unlabelled **or** ``w`` is the smallest window, which may be
    reused by every chain). Chains are returned sorted ascending, in creation order.
    """
    ws = list(windows)
    if not ws or any((not isinstance(w, int)) or w <= 0 for w in ws):
        raise ValueError(f"windows must be positive ints, got {ws}")
    if any(b <= a for a, b in zip(ws, ws[1:])):
        raise ValueError(f"windows must be strictly ascending, got {ws}")
    labelled = [False] * len(ws)
    chains: list[list[int]] = []
    while not all(labelled):
        chain: list[int] = []
        last = None
        for i in range(len(ws) - 1, -1, -1):
            if labelled[i] and i != 0:
                continue
            if last is None:
                chain = [ws[i]]
                last = ws[i]
                labelled[i] = True
            elif last % ws[i] == 0:
                chain.append(ws[i])
                last = ws[i]
                labelled[i] = True
        chains.append(sorted(chain))
    return chains


def gru_widths(windows: Sequence[int], d_model: int) -> dict[int, int]:
    """GRU hidden size per window: ``int((D // n_windows) / occurrences_across_chains)``."""
    chains = split_windows(windows)
    counts = Counter(w for c in chains for w in c)
    base = d_model // len(windows)
    widths = {w: int(base / counts[w]) for w in counts}
    if min(widths.values()) < 1:
        raise ValueError(f"d_model={d_model} too small for windows {list(windows)}")
    return widths


def concat_width(windows: Sequence[int], d_model: int) -> int:
    """Width of the concatenated GRU states (input of the output projection)."""
    chains = split_windows(windows)
    widths = gru_widths(windows, d_model)
    return sum(widths[w] for c in chains for w in c)


# --------------------------------------------------------------------------- module
class PyramidalRNNEmbedding(nn.Module):
    """``(B, L, N) -> (B, N, D)``.

    mix_mode
      ``"released"``: mixing weights are ``softmax(rate / tau, dim=-1)`` over a ``(n_scales, 1)`` tensor, i.e.
          over a *singleton* axis, which is identically 1 (and gives ``rate`` a zero gradient). This is what the
          released code computes (static analysis, docs/ARCHITECTURE.md 3.4).
      ``"intended"``: softmax over the scale axis (``dim=0``) as described in the PRformer paper (ablation A5).
    """

    def __init__(
        self,
        windows: Sequence[int],
        d_model: int,
        mix_temperature: float = 0.002,
        conv_channels: int = 128,
        mix_mode: str = "released",
    ):
        super().__init__()
        if mix_mode not in ("released", "intended"):
            raise ValueError(f"mix_mode must be 'released' or 'intended', got {mix_mode!r}")
        self.windows = list(windows)
        self.d_model = d_model
        self.temperature = mix_temperature
        self.mix_mode = mix_mode
        self.chains = split_windows(self.windows)
        self.hid = gru_widths(self.windows, d_model)
        n_scales = sum(len(c) for c in self.chains)

        self.rate = nn.Parameter(torch.ones(n_scales, 1) / n_scales)

        self.convs = nn.ModuleList()
        self.grus = nn.ModuleList()
        for chain in self.chains:
            convs, grus = nn.ModuleList(), nn.ModuleList()
            prev = 1
            for w in chain:
                k = w // prev                       # kernel = stride = ratio to the previous window
                convs.append(nn.Conv1d(1 if prev == 1 else conv_channels, conv_channels, k, stride=k))
                grus.append(nn.GRU(conv_channels, self.hid[w], batch_first=True))
                prev = w
            self.convs.append(convs)
            self.grus.append(grus)

        self.out_proj = nn.Linear(concat_width(self.windows, d_model), d_model)

    # ------------------------------------------------------------------
    def _mixing_weights(self) -> torch.Tensor:
        dim = -1 if self.mix_mode == "released" else 0
        return torch.softmax(self.rate / self.temperature, dim=dim)   # (n_scales, 1)

    def _chain_states(self, x: torch.Tensor, chain_idx: int, batch: int, n_var: int) -> list[torch.Tensor]:
        """GRU final states of one chain, ordered coarsest -> finest, each ``(B, N, hid)``."""
        chain = self.chains[chain_idx]
        convs, grus = self.convs[chain_idx], self.grus[chain_idx]

        # 1) bottom-up: each strided conv shortens the series by its kernel (fine -> coarse maps)
        maps = []
        h = x
        for conv in convs:
            h = conv(h)
            maps.append(h)

        def gru_state(j: int, rnn_in: torch.Tensor) -> torch.Tensor:
            _, hn = grus[j](rnn_in.permute(0, 2, 1))              # hn: (1, B*N, hid) = last hidden state
            return hn.reshape(batch, n_var, -1)

        # 2) top-down: the coarsest level reads its own map
        top = len(chain) - 1
        up = maps[top]
        states = [gru_state(top, up)]

        # 3) every finer level reads its own map + the upsampled coarser map
        for j in range(top - 1, -1, -1):
            up = up.repeat_interleave(chain[j + 1] // chain[j], dim=-1)   # nearest-neighbour upsampling
            missing = maps[j].shape[-1] - up.shape[-1]
            if missing == 1:                                    # floor in strided convs: repeat last step
                up = torch.cat([up, up[..., -1:]], dim=-1)
            elif missing != 0:
                raise ValueError(
                    f"cannot align pyramid level {chain[j]}: upsampled {up.shape[-1]} vs conv {maps[j].shape[-1]}"
                )
            # `up` keeps only the upsampled coarsest map (it does not accumulate finer levels), as released
            states.append(gru_state(j, up + maps[j]))
        return states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"expected (B, L, N), got {tuple(x.shape)}")
        batch, length, n_var = x.shape
        series = x.permute(0, 2, 1).reshape(batch * n_var, 1, length)
        states: list[torch.Tensor] = []
        for ci in range(len(self.chains)):
            states.extend(self._chain_states(series, ci, batch, n_var))
        rate = self._mixing_weights()
        mixed = [s * rate[i] for i, s in enumerate(states)]
        return self.out_proj(torch.cat(mixed, dim=-1))
