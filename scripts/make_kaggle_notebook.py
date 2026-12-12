"""Generate notebooks/kaggle_mlanet.ipynb (pure-Python cells, no shell magics, so it can be rehearsed locally).

The notebook is meant to be run top to bottom with no edits except the JOB_SET line in cell 1. A failing step prints a
clear message and the notebook carries on, so the final packaging cell always runs and finished runs are never lost.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CELLS = [
("markdown", r"""# mLANet reproduction on Kaggle (free GPU, budget $0)

**Before you run anything (right-hand panel):**
1. *Input* must list: the **code** dataset (from `dist/mlanet-code.zip`), **mlanet-data** (the four ETT CSVs), and one dataset for each extra CSV you need
   (`weather.csv`, `electricity.csv`, `traffic.csv`; any dataset name works, the notebook finds the files by name).
   Optional: a dataset with earlier results (its name should start with `mlanet-runs`): finished runs in it are skipped.
2. *Settings*: Accelerator = **GPU** (not TPU), Internet = **Off**.
3. In cell 1 change only the `JOB_SET` line (table below). Then **Run All**, or **Save Version -> Save & Run All** to let it run in the background.

| `JOB_SET` | what it runs | needs |
|---|---|---|
| `h8b8_rest` | 8 heads / block 8 on ETTh1 at 192, 336, 720 | ETT |
| `no_aeccm` | ablation: ETTh1-96 without AECCM (paper Table 6), a few minutes | ETT |
| `weather` | Weather, 4 horizons | `weather.csv` |
| `etth2_seeds` | ETTh2 seeds 2024 and 2025, 4 horizons | ETT |
| `electricity_96`, `traffic_96` | one probe run each, to measure time and GPU memory | `electricity.csv` / `traffic.csv` |
| `electricity`, `traffic` | 4 horizons each | the matching CSV |
| `ett_rest`, `etth1_all`, `m7` | earlier job sets (already done) | ETT |

Several sets can be combined with commas, for example `h8b8_rest,weather,etth2_seeds`.

**What you get:** a table of every finished run (with the gap to the paper), `mlanet_results.zip` (metrics, logs, configs; no large checkpoints) and a text backup of every `metrics.json`.
If a step fails the notebook prints `!!!` and continues; finished runs are kept and re-running the same cell resumes the rest.
Every result is labelled by evidence type; nothing here is a paper-level reproduction claim."""),
("code", r"""import glob, os, shutil, subprocess, sys, time, json, zipfile
INPUT = os.environ.get("MLANET_INPUT", "/kaggle/input")
WORK = os.environ.get("MLANET_WORK", "/kaggle/working")
REHEARSAL = os.environ.get("MLANET_REHEARSAL") == "1"      # local dry rehearsal: CPU allowed, no long training

# ------------------------------------------------------------------ the only line you need to edit
JOB_SET = os.environ.get("MLANET_JOB_SET", "h8b8_rest,weather,etth2_seeds")
# ----------------------------------------------------------------------------------------------
MAX_HOURS = float(os.environ.get("MLANET_MAX_HOURS", "8"))   # no new job starts after this many hours

def sh(cmd, cwd=None):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    rc = p.wait()
    if rc:
        raise RuntimeError(f"command failed ({rc}): {cmd}")

def try_sh(cmd, cwd=None, what="step"):
    # like sh, but a failure is reported loudly and the notebook carries on
    try:
        sh(cmd, cwd=cwd)
        return True
    except Exception as e:
        print(f"\n!!! {what} FAILED: {e}\n!!! the notebook continues; read the lines above for the cause", flush=True)
        return False

import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| memory GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
elif not REHEARSAL:
    raise SystemExit("No GPU: set Settings -> Accelerator -> GPU and restart the session.")
print("JOB_SET =", JOB_SET)"""),
("code", r"""# find the attached datasets and copy code + data into the working directory
def find(pattern):
    return sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True))

hits = find("src/model.py")
assert hits, "code dataset not found: attach the dataset made from dist/mlanet-code.zip"
code_root = os.path.dirname(os.path.dirname(hits[0]))
REPO_DIR = os.path.join(WORK, "mlanet")
shutil.copytree(code_root, REPO_DIR, dirs_exist_ok=True)
print("code from:", code_root)

# ETT files
data_dir = os.path.join(REPO_DIR, "data", "ETT-small")
os.makedirs(data_dir, exist_ok=True)
for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
    h = find(f"{name}.csv")
    if h:
        shutil.copy2(h[0], data_dir)
    print(f"{name}.csv", "found" if h else "MISSING")

# the other CSVs (only needed for the matching job sets)
found_csv = {}
for name in ("weather", "electricity", "traffic"):
    h = find(f"{name}.csv")
    found_csv[name] = bool(h)
    if h:
        os.makedirs(os.path.join(REPO_DIR, "data", name), exist_ok=True)
        shutil.copy2(h[0], os.path.join(REPO_DIR, "data", name))
    print(f"{name}.csv", "found: " + h[0] if h else "not attached")

# stop early, with a clear message, if a job set needs a CSV that is not attached
needs = {"weather": "weather", "electricity_96": "electricity", "electricity": "electricity", "traffic_96": "traffic", "traffic": "traffic"}
missing = sorted({needs[j.strip()] for j in JOB_SET.split(",") if j.strip() in needs and not found_csv[needs[j.strip()]]})
if missing and not REHEARSAL:
    raise SystemExit(f"JOB_SET needs {missing}.csv but it is not attached: add a dataset containing it (right panel -> Add Input) and run this cell again.")

# earlier results: any dataset whose name starts with mlanet-runs and holds run folders
RUNS = os.path.join(WORK, "runs")
os.makedirs(RUNS, exist_ok=True)
restored = 0
for mp in find("*/metrics.json"):
    rd = os.path.dirname(mp)
    parent = os.path.dirname(rd)
    if os.path.basename(parent).startswith("mlanet-runs") or os.path.basename(parent) == "runs":
        dest = os.path.join(RUNS, os.path.basename(rd))
        if not os.path.exists(dest):
            shutil.copytree(rd, dest)
            restored += 1
print("earlier finished runs restored:", restored)
print("repo:", REPO_DIR)"""),
("code", r"""# sanity: data integrity and the unit tests (CPU only, about 1 minute). A failure here is reported but does not stop the notebook.
PY = f'"{sys.executable}"'
try_sh(f"{PY} scripts/check_data.py --require ETTh1", cwd=REPO_DIR, what="data check")
try_sh(f"{PY} -m pytest -q", cwd=REPO_DIR, what="unit tests")"""),
("code", r"""# GPU smoke test (labelled smoke_test; checks the CUDA code path before the long runs)
dev = "cpu" if not torch.cuda.is_available() else "cuda"
SMOKE_OUT = os.path.join(WORK, "runs_smoke")
shutil.rmtree(SMOKE_OUT, ignore_errors=True)          # smoke runs are throw-away; makes this cell safe to re-run
try_sh(f"{PY} scripts/run.py --config configs/etth1.yaml --seed 2023 --pred-len 96 --smoke --device {dev} --out {SMOKE_OUT}", cwd=REPO_DIR, what="GPU smoke test")"""),
("code", r"""# the real jobs (resumable; finished runs are skipped; a failing job is reported and the next one starts)
extra = "--dry-run" if REHEARSAL else ""
ok = try_sh(f"{PY} scripts/run_queue.py --jobs {JOB_SET} --out {RUNS} --max-hours {MAX_HOURS} {extra}", cwd=REPO_DIR, what="job queue")
print("\nqueue finished without failures" if ok else "\nqueue reported failures: run the cell again to retry them, or send the lines above")"""),
("code", r"""# results table, light zip for download, and a text backup of every metrics.json
rows = []
for mp in sorted(glob.glob(os.path.join(RUNS, "*", "metrics.json"))):
    m = json.load(open(mp))
    rows.append(m)
    print(f"{m['dataset']:11s} H={m['pred_len']:<3d} seed={m['seed']} tag={m['tag'] or '-':6s} [{m['evidence']}] "
          f"MSE={m['test_mse']:.4f} MAE={m['test_mae']:.4f} epochs={m['epochs_run']} device={m['device']} "
          f"min={m['wall_seconds_this_session'] / 60:.1f} peak_GB={(m['peak_cuda_mem_bytes'] or 0) / 1e9:.2f}")
unfinished = [os.path.basename(d) for d in sorted(glob.glob(os.path.join(RUNS, "*")))
              if not os.path.exists(os.path.join(d, "metrics.json"))]
print(f"\n{len(rows)} finished runs; unfinished or failed: {unfinished or 'none'}")

zpath = os.path.join(WORK, "mlanet_results.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        finished = os.path.exists(os.path.join(d, "metrics.json"))
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            name = os.path.basename(f)
            if name == "best.pt" or (name == "last.pt" and finished):     # large checkpoints are not needed for the report
                continue
            z.write(f, os.path.relpath(f, RUNS))
print("download:", zpath, round(os.path.getsize(zpath) / 1e6, 2), "MB  (open the Output panel on the right, or use the link below)")
try:
    from IPython.display import FileLink, display
    display(FileLink(os.path.relpath(zpath, WORK)))
except Exception:
    pass"""),
("code", r"""# text backup: if the zip cannot be downloaded, copy everything printed below and send it
for m in rows:
    print(json.dumps(m))"""),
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
