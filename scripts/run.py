"""Run one experiment: python scripts/run.py --config configs/etth1.yaml --seed 2023 --pred-len 96 [--smoke]

Results go to runs/<dataset>_H<h>_seed<s>[_tag]/ (config.yaml, log.csv, metrics.json, best.pt, last.pt).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import load_config, run_experiment  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--pred-len", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--tag")
    ap.add_argument("--evidence", help="primary_reproduction | optional_experiment | ...")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="section.key=value",
                    help="e.g. model.mlstm_num_heads=8 model.mlstm_qkv_block=8")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny local check: batch 32, 2 epochs, <=25 train batches, <=20 eval batches (labelled smoke_test)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    cfg.setdefault("train", {})
    if a.seed is not None:
        cfg["train"]["seed"] = a.seed
    if a.pred_len is not None:
        cfg["data"]["pred_len"] = a.pred_len
    if a.epochs is not None:
        cfg["train"]["epochs"] = a.epochs
    if a.batch_size is not None:
        cfg["train"]["batch_size"] = a.batch_size
    if a.tag is not None:
        cfg["tag"] = a.tag
    if a.evidence is not None:
        cfg["evidence"] = a.evidence
    for item in a.set:
        key, _, raw = item.partition("=")
        section, _, name = key.partition(".")
        cfg.setdefault(section, {})[name] = yaml_value(raw)
    if a.smoke:
        cfg["train"].update(batch_size=32, epochs=2)
        cfg["limits"] = {"max_train_batches": 25, "max_eval_batches": 20}
        cfg["tag"] = cfg.get("tag") or "smoke"
    m = run_experiment(cfg, a.out, resume=a.resume, device=a.device)
    print(json.dumps({k: m[k] for k in ("evidence", "dataset", "pred_len", "seed", "test_mse", "test_mae",
                                         "best_epoch", "epochs_run", "parameters", "seconds_per_train_step",
                                         "estimated_seconds_per_full_epoch", "device")}, indent=2))
    return 0


def yaml_value(raw: str):
    import yaml
    return yaml.safe_load(raw)


if __name__ == "__main__":
    sys.exit(main())
