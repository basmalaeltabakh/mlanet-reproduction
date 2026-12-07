"""M5 tests: split protocol, scaling without leakage, windowing, batching."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import write_csv
from src.data import dataset_kind, load_dataset, split_slices

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_data", ROOT / "scripts" / "check_data.py")
check_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_data)


@pytest.mark.parametrize("kind, n", [("ett_h", 17420), ("ett_m", 69680), ("custom", 52696), ("custom", 26304), ("custom", 17544)])
@pytest.mark.parametrize("L", [96, 660, 720])
def test_split_slices_match_documentation_script(kind, n, L):
    assert split_slices(kind, n, L) == check_data.split_slices(kind, n, L)


def test_dataset_kind():
    assert [dataset_kind(x) for x in ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Traffic")] == [
        "ett_h", "ett_h", "ett_m", "ett_m", "custom", "custom"]


def test_custom_loader_moves_target_last_and_fits_scaler_on_train_only(synth_dir):
    b = load_dataset(synth_dir, "synth.csv", "Synth", 32, 8)
    assert b.columns == ["a", "OT"] or b.columns[-1] == "OT"
    assert b.columns == ["a", "b", "OT"]
    import pandas as pd
    raw = pd.read_csv(synth_dir / "synth.csv")[["a", "b", "OT"]].to_numpy()
    n_train = int(600 * 0.7)
    assert b.train_end == n_train
    assert np.allclose(b.mean, raw[:n_train].mean(0))
    assert np.allclose(b.std, raw[:n_train].std(0))                        # population std
    assert not np.allclose(b.mean, raw.mean(0))                            # would differ if val/test leaked in
    assert torch.allclose(b.splits["train"].values.mean(0), torch.zeros(3), atol=1e-4)


def test_windows_content_and_counts(synth_dir):
    b = load_dataset(synth_dir, "synth.csv", "Synth", 32, 8)
    tr = b.splits["train"]
    assert len(tr) == 420 - 32 - 8 + 1
    x, y = tr.batch(torch.tensor([0, 5]))
    assert x.shape == (2, 32, 3) and y.shape == (2, 8, 3)
    assert torch.equal(x[1], tr.values[5:37]) and torch.equal(y[1], tr.values[37:45])


@pytest.mark.parametrize("L,H", [(32, 8), (96, 24)])
def test_no_target_leakage_across_splits(synth_dir, L, H):
    b = load_dataset(synth_dir, "synth.csv", "Synth", L, H)
    tr, va, te = (b.splits[k] for k in ("train", "val", "test"))
    ends = {"train": b.train_end}
    # every window of a split has all its target rows inside that split's own row range
    for name, ws, (lo, hi) in (("train", tr, (0, 420)), ("val", va, (420, 480)), ("test", te, (480, 600))):
        first = ws.window_rows(0)
        last = ws.window_rows(len(ws) - 1)
        assert first[1] >= lo, name                      # first target row not before the split's own start
        assert last[2] <= hi, name                       # last target row not after the split's own end


def test_batching_drop_last_and_shuffle_determinism(synth_dir):
    ws = load_dataset(synth_dir, "synth.csv", "Synth", 32, 8).splits["train"]     # 381 windows
    sizes = [x.shape[0] for x, _ in ws.batches(16, shuffle_seed=1, drop_last=True)]
    assert sizes == [16] * (381 // 16)
    sizes = [x.shape[0] for x, _ in ws.batches(16, None, drop_last=False)]
    assert sum(sizes) == 381 and sizes[-1] == 381 % 16
    a = [x for x, _ in ws.batches(16, shuffle_seed=7, drop_last=True)]
    b = [x for x, _ in ws.batches(16, shuffle_seed=7, drop_last=True)]
    c = [x for x, _ in ws.batches(16, shuffle_seed=8, drop_last=True)]
    assert all(torch.equal(p, q) for p, q in zip(a, b)) and not torch.equal(a[0], c[0])


def test_ett_kind_uses_official_borders(tmp_path):
    write_csv(tmp_path / "ETTh1.csv", 17420, cols=("HUFL", "OT"))
    b = load_dataset(tmp_path, "ETTh1.csv", "ETTh1", 720, 96)
    assert (len(b.splits["train"]), len(b.splits["val"]), len(b.splits["test"])) == (7825, 2785, 2785)
    assert b.train_end == 8640 and b.columns == ["HUFL", "OT"]


def test_nan_is_rejected(tmp_path):
    p = write_csv(tmp_path / "x.csv", 100)
    import pandas as pd
    df = pd.read_csv(p)
    df.loc[3, "a"] = np.nan
    df.to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_dataset(tmp_path, "x.csv", "X", 8, 4)


@pytest.mark.needs_data
def test_real_etth1_counts():
    p = ROOT / "data" / "ETT-small"
    if not (p / "ETTh1.csv").exists():
        pytest.skip("ETTh1.csv missing")
    b = load_dataset(p, "ETTh1.csv", "ETTh1", 720, 96)
    assert (len(b.splits["train"]), len(b.splits["val"]), len(b.splits["test"])) == (7825, 2785, 2785)
    assert b.num_variates == 7 and b.columns[-1] == "OT"
