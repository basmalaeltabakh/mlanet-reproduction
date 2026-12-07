import os

# The unit tests are the CPU part of the contract: bitwise resume/seed checks are only meaningful on CPU
# (CUDA kernels are not bitwise deterministic). Hide GPUs before torch is imported; the CUDA path is
# checked separately by the GPU smoke run.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import pytest


def write_csv(path, n, cols=("a", "b", "OT"), seed=0, freq="h", ot_position=None):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    data = {}
    for i, c in enumerate(cols):
        data[c] = np.sin(2 * np.pi * t / (24 + 6 * i)) * (1 + i) + 0.1 * rng.normal(size=n) + 10 * i
    df = pd.DataFrame(data)
    if ot_position is not None:
        order = [c for c in cols if c != "OT"]
        order.insert(ot_position, "OT")
        df = df[order]
    df.insert(0, "date", pd.date_range("2020-01-01", periods=n, freq=freq))
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def synth_dir(tmp_path):
    write_csv(tmp_path / "synth.csv", 600, ot_position=1)       # OT deliberately in the middle
    return tmp_path


def small_cfg(root, **over):
    cfg = {
        "data": {"name": "Synth", "root": str(root), "file": "synth.csv", "seq_len": 32, "pred_len": 8},
        "model": {"d_model": 32, "conv_windows": [4, 8], "context_length": 16},
        "train": {"lr": 5e-3, "batch_size": 16, "epochs": 4, "patience": 100, "early_stop_start_epoch": 1, "seed": 2023},
        "eval": {"batch_size": 64},
    }
    for k, v in over.items():
        cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    return cfg
