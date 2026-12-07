"""M1 tests: dataset provenance, file integrity and split-protocol arithmetic.

Evidence label: file inspection / static arithmetic (not model validation).
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_data", ROOT / "scripts" / "check_data.py")
check_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_data)


def _need(name):
    rel = check_data.SPECS[name][0]
    if not (check_data.ROOT / rel).exists():
        pytest.skip(f"{name} not present under data/")


@pytest.mark.needs_data
@pytest.mark.parametrize("name", ["ETTh1", "ETTh2", "ETTm1", "ETTm2"])
def test_ett_files_valid(name):
    _need(name)
    status, lines = check_data.check(name, 720, 96)
    assert status == "OK", "\n".join(lines)


def test_etth1_window_counts_match_documentation():
    sl = check_data.split_slices("ett_h", 17420, 720)
    assert sl == {"train": (0, 8640), "val": (7920, 11520), "test": (10800, 14400)}
    assert check_data.window_counts(sl, 720, 96) == {"train": 7825, "val": 2785, "test": 2785}


def test_ettm_slices():
    sl = check_data.split_slices("ett_m", 69680, 720)
    assert sl == {"train": (0, 34560), "val": (33840, 46080), "test": (45360, 57600)}


@pytest.mark.parametrize(
    "n, expect",
    [(52696, (36887, 5270, 10539)), (26304, (18412, 2632, 5260)), (17544, (12280, 1756, 3508))],
)
def test_custom_split_sizes(n, expect):
    sl = check_data.split_slices("custom", n, 0)  # L=0 -> raw split sizes
    got = tuple(e - s for s, e in (sl["train"], sl["val"], sl["test"]))
    assert got == expect
    assert sum(got) == n


@pytest.mark.parametrize("kind, n", [("ett_h", 17420), ("ett_m", 69680), ("custom", 52696)])
def test_no_target_leakage_between_splits(kind, n):
    for L in (96, 660, 720):
        sl = check_data.split_slices(kind, n, L)
        assert sl["val"][0] + L >= sl["train"][1]   # first val target after train end
        assert sl["test"][0] + L >= sl["val"][1]    # first test target after val end
