"""Datasets, split protocol, scaling and batching (docs: data/DATASETS.md section 3-4).

Protocol follows the released loader's behaviour (primary reproduction): features = all columns except ``date``
(for non-ETT files the target column ``OT`` is moved last), StandardScaler fitted on the **training rows only**,
official split borders, validation/test slices starting ``seq_len`` rows early.
Windows are served without a torch DataLoader: ``(B, L, N)`` inputs and ``(B, H, N)`` targets.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import torch


def dataset_kind(name: str) -> str:
    if name.startswith("ETTh"):
        return "ett_h"
    if name.startswith("ETTm"):
        return "ett_m"
    return "custom"


def split_slices(kind: str, n: int, seq_len: int) -> dict[str, tuple[int, int]]:
    """Row slices [start, end) of each split; eval slices start ``seq_len`` rows early (look-back only)."""
    if kind in ("ett_h", "ett_m"):
        m = 1 if kind == "ett_h" else 4
        a, b, c = 12 * 30 * 24 * m, 4 * 30 * 24 * m, 4 * 30 * 24 * m
        return {"train": (0, a), "val": (a - seq_len, a + b), "test": (a + b - seq_len, a + b + c)}
    n_train = int(n * 0.7)
    n_test = int(n * 0.2)
    n_val = n - n_train - n_test
    return {"train": (0, n_train), "val": (n_train - seq_len, n_train + n_val), "test": (n - n_test - seq_len, n)}


@dataclass
class WindowSet:
    """Sliding windows over a ``(rows, N)`` float32 tensor (already scaled)."""

    values: torch.Tensor
    seq_len: int
    pred_len: int
    start: int          # global row index of values[0]

    def __post_init__(self):
        if len(self) <= 0:
            raise ValueError("split too short for the requested seq_len/pred_len")
        # view of shape (num_windows, N, L+H), no copy
        self._view = self.values.unfold(0, self.seq_len + self.pred_len, 1)

    def __len__(self) -> int:
        return self.values.shape[0] - self.seq_len - self.pred_len + 1

    @property
    def num_variates(self) -> int:
        return self.values.shape[1]

    def window_rows(self, i: int) -> tuple[int, int, int]:
        """Global row ranges: (input_start, target_start, target_end_exclusive)."""
        s = self.start + i
        return s, s + self.seq_len, s + self.seq_len + self.pred_len

    def batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self._view[idx].transpose(1, 2)                  # (B, L+H, N)
        return w[:, : self.seq_len].contiguous(), w[:, self.seq_len:].contiguous()

    def batches(self, batch_size: int, shuffle_seed: Optional[int] = None, drop_last: bool = False) -> Iterator:
        n = len(self)
        if shuffle_seed is None:
            order = torch.arange(n)
        else:
            order = torch.randperm(n, generator=torch.Generator().manual_seed(shuffle_seed))
        stop = n - (n % batch_size) if drop_last else n
        for s in range(0, stop, batch_size):
            yield self.batch(order[s: s + batch_size])


@dataclass
class DataBundle:
    splits: dict[str, WindowSet]
    mean: np.ndarray
    std: np.ndarray
    columns: list[str]
    train_end: int

    @property
    def num_variates(self) -> int:
        return len(self.columns)


def load_dataset(root: str | Path, file: str, name: str, seq_len: int, pred_len: int, target: str = "OT") -> DataBundle:
    path = Path(root) / file
    df = pd.read_csv(path)
    kind = dataset_kind(name)
    cols = list(df.columns[1:])
    if kind == "custom" and target in cols:
        cols = [c for c in cols if c != target] + [target]        # target moved last, as in the released loader
    raw = df[cols].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError(f"{path} contains NaN/Inf")
    sl = split_slices(kind, raw.shape[0], seq_len)
    train_end = sl["train"][1]
    mean = raw[:train_end].mean(axis=0)
    std = raw[:train_end].std(axis=0)                              # population std (ddof=0), as sklearn
    std = np.where(std == 0.0, 1.0, std)
    scaled = torch.from_numpy(((raw - mean) / std).astype(np.float32))
    splits = {k: WindowSet(scaled[s:e], seq_len, pred_len, s) for k, (s, e) in sl.items()}
    return DataBundle(splits, mean, std, cols, train_end)
