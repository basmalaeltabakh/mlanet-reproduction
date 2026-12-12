"""Run a named queue of experiments sequentially; resumable and safe to restart (built for Kaggle/Colab sessions).

    python scripts/run_queue.py --jobs m7 --out /kaggle/working/runs --max-hours 8
    python scripts/run_queue.py --jobs etth1_all --dry-run

Finished runs (metrics.json present) are skipped, unfinished ones resume from last.pt. No new job is started once
``--max-hours`` of wall time has elapsed, so a session ends cleanly; just re-run the same command in a new session.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_results import PAPER_TABLE3, TARGET_TOLERANCE  # noqa: E402
from src.train import load_config, run_dir_name, run_experiment, validate_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HORIZONS = (96, 192, 336, 720)
H8B8 = {"model.mlstm_num_heads": 8, "model.mlstm_qkv_block": 8}
NO_AECCM = {"model.use_aeccm": False}


def job(config, pred_len, seed=2023, tag="", evidence="primary_reproduction", sets=None):
    return {"config": config, "pred_len": pred_len, "seed": seed, "tag": tag, "evidence": evidence, "sets": sets or {}}


def job_sets() -> dict[str, list[dict]]:
    ett = ["etth1", "etth2", "ettm1", "ettm2"]
    return {
        # M7: first real result + the approved 8-heads/block-8 investigation of the Table 4 parameter hypothesis
        "m7": [job("configs/etth1.yaml", 96),
               job("configs/etth1.yaml", 96, tag="h8b8", evidence="optional_experiment", sets=H8B8)],
        # M8: ETTh1, all horizons, seeds 2023/2024/2025 (seed-major so a cut session still gives full seed 2023)
        "etth1_all": [job("configs/etth1.yaml", h, seed=s) for s in (2023, 2024, 2025) for h in HORIZONS],
        # M9a: the other ETT sets, primary seed only
        "ett_rest": [job(f"configs/{c}.yaml", h) for c in ett[1:] for h in HORIZONS],
        # optional_experiment: 8 heads / block 8 (the Table 4 parameter hypothesis) on the remaining ETTh1 horizons, seed 2023
        "h8b8_rest": [job("configs/etth1.yaml", h, tag="h8b8", evidence="optional_experiment", sets=H8B8) for h in HORIZONS[1:]],
        # optional_experiment: ablation A6, the paper's "w/o AECCM" variant (Table 6), ETTh1-96 seed 2023 (a few minutes)
        "no_aeccm": [job("configs/etth1.yaml", 96, tag="no_aeccm", evidence="optional_experiment", sets=NO_AECCM)],
        # M9b: Weather (needs data/weather/weather.csv attached as a private dataset), primary seed only
        "weather": [job("configs/weather.yaml", h) for h in HORIZONS],
        # M9c: more seeds for ETTh2 (cheap: a few minutes per run)
        "etth2_seeds": [job("configs/etth2.yaml", h, seed=sd) for sd in (2024, 2025) for h in HORIZONS],
        # M9d: Electricity and Traffic. The 96-horizon probes come first: they measure time and GPU memory before a full set is started.
        "electricity_96": [job("configs/electricity.yaml", 96)],
        "traffic_96": [job("configs/traffic.yaml", 96)],
        "electricity": [job("configs/electricity.yaml", h) for h in HORIZONS],
        "traffic": [job("configs/traffic.yaml", h) for h in HORIZONS],
    }


def build_config(j: dict) -> dict:
    cfg = load_config(REPO / j["config"])
    cfg["data"]["pred_len"] = j["pred_len"]
    cfg.setdefault("train", {})["seed"] = j["seed"]
    cfg["tag"] = j["tag"]
    cfg["evidence"] = j["evidence"]
    for key, val in j["sets"].items():
        section, _, name = key.partition(".")
        cfg.setdefault(section, {})[name] = val
    return validate_config(cfg)


def run_status(j: dict, out: Path) -> str:
    d = out / run_dir_name(build_config(j))
    if (d / "metrics.json").exists():
        return "done"
    return "resume" if (d / "last.pt").exists() else "new"


def compare_row(m: dict) -> str:
    ref = PAPER_TABLE3.get(m["dataset"], {}).get(m["pred_len"])
    base = f"{m['dataset']:7s} H={m['pred_len']:<3d} seed={m['seed']} {m['tag'] or 'primary':7s} [{m['evidence']}] " \
           f"MSE={m['test_mse']:.4f} MAE={m['test_mae']:.4f} ep={m['epochs_run']}"
    if ref is None or m["evidence"] == "smoke_test":
        return base
    dm, da = m["test_mse"] - ref[0], m["test_mae"] - ref[1]
    flag = "" if max(abs(dm), abs(da)) <= TARGET_TOLERANCE else "  <-- |delta| > 0.005: investigate and document"
    return base + f" | paper {ref[0]:.3f}/{ref[1]:.3f} delta {dm:+.4f}/{da:+.4f}{flag}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="comma-separated job-set names: " + ", ".join(job_sets()))
    ap.add_argument("--out", default="runs")
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    sets = job_sets()
    queue = [j for name in a.jobs.split(",") for j in sets[name.strip()]]
    out = Path(a.out)
    print(f"{len(queue)} jobs, output {out}")
    for i, j in enumerate(queue, 1):
        print(f"  [{i:2d}] {j['config']} H={j['pred_len']} seed={j['seed']} tag={j['tag'] or '-'} "
              f"evidence={j['evidence']} -> {run_status(j, out)}")
    if a.dry_run:
        return 0

    t0 = time.time()
    results, failures = [], []
    for i, j in enumerate(queue, 1):
        status = run_status(j, out)
        if status != "done" and (time.time() - t0) > a.max_hours * 3600:
            print(f"time budget of {a.max_hours} h used up; stopping before job {i}. Re-run to continue.")
            break
        print(f"\n=== job {i}/{len(queue)}: {status} ===", flush=True)
        try:
            m = run_experiment(build_config(j), out, resume=True, device=a.device)
        except Exception as e:
            msg = f"{j['config']} H={j['pred_len']} seed={j['seed']} tag={j['tag'] or '-'}: {type(e).__name__}: {e}"
            print(f"!!! job {i} FAILED, continuing with the next one: {msg}", flush=True)
            failures.append(msg)
            continue
        results.append(m)
        print(compare_row(m), flush=True)
    print("\n=== summary of this session ===")
    for m in results:
        print(compare_row(m))
    if failures:
        print("\n!!! failed jobs:")
        for f in failures:
            print("  -", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
