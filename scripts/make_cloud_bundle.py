"""Create dist/mlanet-code/ (+ .zip): everything needed to run on Kaggle/Colab, without datasets or run outputs.

    python scripts/make_cloud_bundle.py

Upload dist/mlanet-code.zip (or the folder) as a *private* Kaggle Dataset. Datasets are uploaded separately
(see docs/CLOUD_RUNBOOK.md); this bundle never contains data/*.csv.
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DIST = REPO / "dist"
INCLUDE_DIRS = ["src", "configs", "scripts", "tests"]
INCLUDE_FILES = ["pytest.ini", "requirements-cloud.txt", "data/DATASETS.md"]
SKIP = {"__pycache__", ".pytest_cache"}


def main() -> int:
    target = DIST / "mlanet-code"
    if target.exists():
        shutil.rmtree(target)
    for d in INCLUDE_DIRS:
        shutil.copytree(REPO / d, target / d, ignore=shutil.ignore_patterns(*SKIP, "*.pyc"))
    for f in INCLUDE_FILES:
        (target / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / f, target / f)
    zpath = DIST / "mlanet-code.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(target.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(target).as_posix())
    n = sum(1 for p in target.rglob("*") if p.is_file())
    print(f"{n} files -> {target}\n{zpath} ({zpath.stat().st_size / 1e3:.0f} kB)")
    assert not list(target.rglob("*.csv")), "bundle must not contain datasets"
    return 0


if __name__ == "__main__":
    sys.exit(main())
