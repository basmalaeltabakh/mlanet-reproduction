"""Shared helpers for the presentation app: loads finished runs and the paper's reference numbers.

Only needs streamlit, pandas and numpy (no torch), so the app can be deployed on a small free host.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.paper_results import PAPER_TABLE3, TARGET_TOLERANCE  # noqa: E402

HORIZONS = (96, 192, 336, 720)
DATASET_ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
# Paper Table 4 (ETTh1) model size in millions of parameters, and the exact extra parameters of 8 heads / block 8 (measured).
PAPER_TABLE4_ETTH1 = {96: 1.64, 192: 1.69, 336: 1.76, 720: 1.96}
EXTRA_PARAMS_8_8 = 18_440


@st.cache_data
def load_runs() -> pd.DataFrame:
    """One row per finished, non-smoke run found in runs/*/metrics.json."""
    rows = []
    for p in sorted((REPO / "runs").glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("evidence") == "smoke_test":
            continue
        rows.append({
            "run": p.parent.name, "dataset": m["dataset"], "pred_len": m["pred_len"], "seed": m["seed"],
            "tag": m["tag"] or "-", "evidence": m["evidence"], "mse": m["test_mse"], "mae": m["test_mae"],
            "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"], "params": m["parameters"],
            "device": m["device"], "minutes": m["wall_seconds_this_session"] / 60,
            "peak_gb": (m["peak_cuda_mem_bytes"] or 0) / 1e9,
        })
    return pd.DataFrame(rows)


@st.cache_data
def load_log(run: str) -> pd.DataFrame:
    """Per-epoch training log (train/validation MAE, learning rate) of one run."""
    return pd.read_csv(REPO / "runs" / run / "log.csv")


def lr_type3(base: float, completed_epochs: int) -> float:
    """The released `type3` schedule (same formula as src.train.lr_at): constant for 3 epochs, then x0.9 per epoch."""
    return base if completed_epochs < 3 else base * 0.9 ** (completed_epochs - 3)


def comparison(runs: pd.DataFrame, etth1_basis: str) -> pd.DataFrame:
    """Primary runs vs the paper's Table 3. ETTh1 uses the 3-seed mean or seed 2023; other sets only have seed 2023."""
    prim = runs[runs["evidence"] == "primary_reproduction"]
    out = []
    for ds in DATASET_ORDER:
        for h in HORIZONS:
            g = prim[(prim["dataset"] == ds) & (prim["pred_len"] == h)]
            if ds == "ETTh1" and etth1_basis == "seed 2023":
                g = g[g["seed"] == 2023]
            if g.empty:
                continue
            pm, pa = PAPER_TABLE3[ds][h]
            out.append({"dataset": ds, "horizon": h, "runs": len(g), "mse": g["mse"].mean(), "mae": g["mae"].mean(),
                        "paper_mse": pm, "paper_mae": pa})
    df = pd.DataFrame(out)
    df["d_mse"] = df["mse"] - df["paper_mse"]
    df["d_mae"] = df["mae"] - df["paper_mae"]
    df["within"] = df[["d_mse", "d_mae"]].abs().max(axis=1) <= TARGET_TOLERANCE
    df["config"] = df["dataset"] + "-" + df["horizon"].astype(str)
    return df
