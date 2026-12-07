"""Inspect dataset files under data/ and verify the documented split protocol.

Usage:
    python scripts/check_data.py                 # report on every dataset, MISSING is not an error
    python scripts/check_data.py --require ETTh1 # exit code 1 if a required dataset is missing/invalid
    python scripts/check_data.py --seq-len 720 --pred-len 96

This script only reads files. It never modifies datasets.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data"

# name -> (relative path, rows, columns incl. date, freq in minutes, kind, sha256 or None)
SPECS = {
    "ETTh1": ("ETT-small/ETTh1.csv", 17420, 8, 60, "ett_h",
              "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"),
    "ETTh2": ("ETT-small/ETTh2.csv", 17420, 8, 60, "ett_h",
              "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b"),
    "ETTm1": ("ETT-small/ETTm1.csv", 69680, 8, 15, "ett_m",
              "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e"),
    "ETTm2": ("ETT-small/ETTm2.csv", 69680, 8, 15, "ett_m",
              "db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd"),
    "Weather": ("weather/weather.csv", 52696, 22, 10, "custom", None),
    "Electricity": ("electricity/electricity.csv", 26304, 322, 60, "custom", None),
    "Traffic": ("traffic/traffic.csv", 17544, 863, 60, "custom", None),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_slices(kind: str, n: int, seq_len: int) -> dict[str, tuple[int, int]]:
    """Row slices [start, end) of each split, per the documented protocol (data/DATASETS.md section 4)."""
    if kind in ("ett_h", "ett_m"):
        m = 1 if kind == "ett_h" else 4
        a, b, c = 12 * 30 * 24 * m, 4 * 30 * 24 * m, 4 * 30 * 24 * m
        return {"train": (0, a), "val": (a - seq_len, a + b), "test": (a + b - seq_len, a + b + c)}
    n_train = int(n * 0.7)
    n_test = int(n * 0.2)
    n_val = n - n_train - n_test
    return {"train": (0, n_train), "val": (n_train - seq_len, n_train + n_val), "test": (n - n_test - seq_len, n)}


def window_counts(slices: dict[str, tuple[int, int]], seq_len: int, pred_len: int) -> dict[str, int]:
    return {k: (e - s) - seq_len - pred_len + 1 for k, (s, e) in slices.items()}


def check(name: str, seq_len: int, pred_len: int) -> tuple[str, list[str]]:
    rel, rows, ncols, freq, kind, digest = SPECS[name]
    path = ROOT / rel
    if not path.exists():
        return "MISSING", [f"expected at {path}"]
    problems: list[str] = []
    info: list[str] = []
    got = sha256(path)
    info.append(f"sha256={got}")
    if digest is not None and got != digest:
        problems.append("sha256 differs from the recorded value in data/DATASETS.md")
    df = pd.read_csv(path)
    if df.shape[0] != rows:
        problems.append(f"rows {df.shape[0]} != expected {rows}")
    if df.shape[1] != ncols:
        problems.append(f"columns {df.shape[1]} != expected {ncols}")
    if df.columns[0] != "date":
        problems.append("first column is not 'date'")
    if df.columns[-1] != "OT":
        problems.append("last column is not 'OT' (variate order matters for the released model)")
    values = df.iloc[:, 1:]
    if values.isna().any().any():
        problems.append(f"{int(values.isna().sum().sum())} NaN values")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        problems.append("non-finite values present")
    dates = pd.to_datetime(df["date"])
    steps = dates.diff().dropna().dt.total_seconds().div(60)
    bad = int((steps != freq).sum())
    if bad and bad / len(steps) > 1e-3:
        uniq = steps.value_counts().head(3).to_dict()
        problems.append(f"sampling not constant at {freq} min; most common steps (min): {uniq}")
    elif bad:
        # a handful of irregular timestamps (e.g. the Weather benchmark file) do not matter: splits are by row index
        info.append(f"NOTE: {bad} irregular timestamp step(s) of {len(steps)}; splits are row-based so this is harmless")
    else:
        info.append(f"constant {freq}-minute sampling")
    sl = split_slices(kind, df.shape[0], seq_len)
    cnt = window_counts(sl, seq_len, pred_len)
    for k, (s, e) in sl.items():
        if s < 0 or e > df.shape[0]:
            problems.append(f"{k} slice [{s},{e}) outside file")
    # no-leak check: the first target row of each eval split must not precede the end of the previous split
    tr_end = sl["train"][1]
    val_first_target = sl["val"][0] + seq_len
    test_first_target = sl["test"][0] + seq_len
    if val_first_target < tr_end:
        problems.append("val targets overlap train rows")
    if test_first_target < sl["val"][1]:
        problems.append("test targets overlap val rows")
    info.append(f"slices={sl}")
    info.append(f"windows (L={seq_len}, H={pred_len}) = {cnt}")
    status = "FAIL" if problems else "OK"
    return status, problems + info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=720)
    ap.add_argument("--pred-len", type=int, default=96)
    ap.add_argument("--require", nargs="*", default=[], choices=list(SPECS))
    args = ap.parse_args()
    rc = 0
    for name in SPECS:
        status, lines = check(name, args.seq_len, args.pred_len)
        print(f"[{status:7s}] {name}")
        for ln in lines:
            print(f"           {ln}")
        if status == "FAIL" or (status == "MISSING" and name in args.require):
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
