"""Generate notebooks/kaggle_mlanet.ipynb (pure-Python cells, no shell magics, so it can be rehearsed locally)."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CELLS = [
("markdown", """# mLANet reproduction on Kaggle (free GPU, budget $0)
Setup: attach the private datasets **mlanet-code** (from `dist/mlanet-code.zip`) and **mlanet-data** (the ETT CSVs, folder `ETT-small/`);
Settings -> Accelerator = GPU, Internet = **off**. Run all cells, then *Save Version -> Save & Run All* (or download the zip from the last cell).
Results are labelled by evidence type in every `metrics.json`; nothing here is a paper-level reproduction claim until the experiments are finished and aggregated.
To continue an interrupted job-set in a new session, attach the previous output as an extra input named **mlanet-runs** and re-run: finished runs are skipped, unfinished ones resume."""),
("code", """import glob, os, shutil, subprocess, sys, time
INPUT = os.environ.get("MLANET_INPUT", "/kaggle/input")
WORK = os.environ.get("MLANET_WORK", "/kaggle/working")
REHEARSAL = os.environ.get("MLANET_REHEARSAL") == "1"      # local dry rehearsal: CPU allowed, no long training
JOB_SET = os.environ.get("MLANET_JOB_SET", "m7")           # m7 | etth1_all | ett_rest | h8b8_rest | weather | etth2_seeds | electricity_96 | traffic_96 | electricity | traffic (comma-separated allowed)
MAX_HOURS = float(os.environ.get("MLANET_MAX_HOURS", "8"))

def sh(cmd, cwd=None):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    rc = p.wait()
    if rc:
        raise RuntimeError(f"command failed ({rc}): {cmd}")

import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| memory GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
elif not REHEARSAL:
    raise SystemExit("No GPU: set Settings -> Accelerator -> GPU and restart the session.")"""),
("code", """# locate the attached datasets and copy code + data into the working directory
def find(pattern):
    return sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True))

hits = find("src/model.py")
assert hits, "code dataset not found: attach 'mlanet-code' (dist/mlanet-code.zip)"
code_root = os.path.dirname(os.path.dirname(hits[0]))
REPO_DIR = os.path.join(WORK, "mlanet")
shutil.copytree(code_root, REPO_DIR, dirs_exist_ok=True)

data_dir = os.path.join(REPO_DIR, "data", "ETT-small")
os.makedirs(data_dir, exist_ok=True)
for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
    h = find(f"{name}.csv")
    if h:
        shutil.copy2(h[0], data_dir)
    print(name, "found" if h else "missing")

for name in ("weather", "electricity", "traffic"):          # optional: only for the matching JOB_SET
    h = find(f"{name}.csv")
    if h:
        os.makedirs(os.path.join(REPO_DIR, "data", name), exist_ok=True)
        shutil.copy2(h[0], os.path.join(REPO_DIR, "data", name))
    print(f"{name}.csv", "found" if h else "not attached (only needed for JOB_SET containing " + name + ")")

RUNS = os.path.join(WORK, "runs")
os.makedirs(RUNS, exist_ok=True)
for prev in find("runs"):                                   # optional: previous outputs attached as input
    if os.path.isdir(prev) and os.path.basename(os.path.dirname(prev)).startswith("mlanet-runs"):
        shutil.copytree(prev, RUNS, dirs_exist_ok=True)
        print("restored previous runs from", prev)
print("repo:", REPO_DIR)"""),
("code", """# sanity: data integrity and the unit-test suite (CPU part, ~1 min)
PY = f'"{sys.executable}"'
sh(f"{PY} scripts/check_data.py --require ETTh1", cwd=REPO_DIR)
sh(f"{PY} -m pytest -q -x", cwd=REPO_DIR)"""),
("code", """# GPU smoke test (labelled smoke_test; checks the CUDA code path before any long run)
import shutil
dev = "cpu" if not torch.cuda.is_available() else "cuda"
SMOKE_OUT = os.path.join(WORK, "runs_smoke")
shutil.rmtree(SMOKE_OUT, ignore_errors=True)          # smoke runs are throw-away; makes this cell safe to re-run
sh(f"{PY} scripts/run.py --config configs/etth1.yaml --seed 2023 --pred-len 96 --smoke --device {dev} --out {SMOKE_OUT}", cwd=REPO_DIR)"""),
("code", """# the real jobs (resumable; stops starting new jobs after MAX_HOURS)
extra = "--dry-run" if REHEARSAL else ""
sh(f"{PY} scripts/run_queue.py --jobs {JOB_SET} --out {RUNS} --max-hours {MAX_HOURS} {extra}", cwd=REPO_DIR)"""),
("code", """# collect results and package outputs (last.pt only for unfinished runs)
import json, zipfile
rows = []
for mp in sorted(glob.glob(os.path.join(RUNS, "*", "metrics.json"))):
    m = json.load(open(mp))
    rows.append(m)
    print(f"{m['dataset']:7s} H={m['pred_len']:<3d} seed={m['seed']} tag={m['tag'] or '-':6s} [{m['evidence']}] "
          f"MSE={m['test_mse']:.4f} MAE={m['test_mae']:.4f} epochs={m['epochs_run']} device={m['device']} "
          f"peak_mem_GB={(m['peak_cuda_mem_bytes'] or 0)/1e9:.2f}")
zpath = os.path.join(WORK, "mlanet_runs.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        finished = os.path.exists(os.path.join(d, "metrics.json"))
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            if os.path.basename(f) == "last.pt" and finished:
                continue
            z.write(f, os.path.relpath(f, RUNS))
print("package:", zpath, round(os.path.getsize(zpath) / 1e6, 1), "MB")"""),
]


def main() -> None:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = REPO / "notebooks" / "kaggle_mlanet.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
