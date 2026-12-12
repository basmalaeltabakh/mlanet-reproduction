"""Training / evaluation driver with run directories, resume support and evidence labelling.

Protocol = released training behaviour (docs/HYPERPARAMETER_REFERENCE.md section 4): Adam, MAE loss, LR schedule
``type3``, validation MAE (mean of per-batch losses, ``drop_last``) for early stopping that only counts from a start
epoch, best-validation checkpoint reloaded and evaluated once on the test split.
Documented deviations: the test split is evaluated once after training (not every epoch) and with a larger batch.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
from torch import nn

from src.data import load_dataset
from src.metrics import MetricAccumulator
from src.model import MLANet, ModelConfig

REPO = Path(__file__).resolve().parents[1]
PRIMARY_MODEL = {
    "share_weights": True, "use_aeccm": True, "aeccm_mode": "flat_reshape", "wiring": "released", "pre_mix_mode": "released",
    "mlstm_num_heads": 4, "mlstm_qkv_block": 4,
}
EVIDENCE_LABELS = {"primary_reproduction", "optional_experiment", "smoke_test", "runtime_validation", "static_analysis"}
DEFAULT_TRAIN = dict(optimizer="adam", lr=1e-4, lr_schedule="type3", batch_size=256, epochs=300, patience=50,
                     early_stop_start_epoch=5, loss="mae", seed=2023, amp=False)
DEFAULT_EVAL = dict(batch_size=256)
DATA_KEYS = {"name", "root", "file", "seq_len", "pred_len", "target", "features"}
TOP_KEYS = {"data", "model", "train", "eval", "evidence", "tag", "limits"}
LIMIT_KEYS = {"max_train_batches", "max_eval_batches"}


# --------------------------------------------------------------------------- config
def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_config(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    if set(cfg) - TOP_KEYS:
        raise ValueError(f"unknown top-level config keys: {sorted(set(cfg) - TOP_KEYS)}")
    d = cfg.get("data") or {}
    if set(d) - DATA_KEYS:
        raise ValueError(f"unknown data keys: {sorted(set(d) - DATA_KEYS)}")
    for key in ("name", "root", "file", "seq_len", "pred_len"):
        if key not in d:
            raise ValueError(f"data.{key} is required")
    d.setdefault("target", "OT")
    if d.setdefault("features", "M") != "M":
        raise ValueError("only features='M' (multivariate -> multivariate) is supported")
    cfg["data"] = d
    for section, defaults in (("train", DEFAULT_TRAIN), ("eval", DEFAULT_EVAL)):
        got = cfg.get(section) or {}
        if set(got) - set(defaults):
            raise ValueError(f"unknown {section} keys: {sorted(set(got) - set(defaults))}")
        cfg[section] = {**defaults, **got}
    t = cfg["train"]
    if t["optimizer"] != "adam" or t["loss"] != "mae" or t["amp"]:
        raise ValueError("only optimizer='adam', loss='mae', amp=false are implemented (released protocol)")
    if t["lr_schedule"] not in ("type3", "constant"):
        raise ValueError(f"unknown lr_schedule {t['lr_schedule']!r}")
    cfg["model"] = cfg.get("model") or {}
    for forbidden in ("seq_len", "pred_len", "enc_in"):
        if forbidden in cfg["model"]:
            raise ValueError(f"model.{forbidden} is derived from the data section; remove it")
    limits = cfg.get("limits") or {}
    if set(limits) - LIMIT_KEYS:
        raise ValueError(f"unknown limits keys: {sorted(set(limits) - LIMIT_KEYS)}")
    cfg["limits"] = limits
    cfg.setdefault("tag", "")
    ev = cfg.setdefault("evidence", "primary_reproduction")
    if ev not in EVIDENCE_LABELS:
        raise ValueError(f"evidence must be one of {sorted(EVIDENCE_LABELS)}")
    deviating = {k: cfg["model"][k] for k, v in PRIMARY_MODEL.items() if k in cfg["model"] and cfg["model"][k] != v}
    if deviating and ev == "primary_reproduction":
        raise ValueError(f"model options {deviating} deviate from the primary reproduction; "
                         f"set evidence: optional_experiment")
    if limits:
        cfg["evidence"] = "smoke_test"          # truncated runs can never be labelled as a reproduction/experiment
    return cfg


# --------------------------------------------------------------------------- schedule / early stopping
def lr_at(base_lr: float, schedule: str, completed_epochs: int) -> float:
    """LR to use after ``completed_epochs`` finished epochs (released ``type3``: 0.9 decay from epoch 4)."""
    if schedule == "constant" or completed_epochs < 3:
        return base_lr
    return base_lr * 0.9 ** (completed_epochs - 3)


class EarlyStopping:
    """Counts only from ``start_epoch`` (1-indexed). A tie with the best value counts as an improvement."""

    def __init__(self, patience: int, start_epoch: int):
        self.patience, self.start_epoch = patience, start_epoch
        self.best: Optional[float] = None
        self.counter = 0
        self.stop = False

    def step(self, epoch: int, val_loss: float) -> bool:
        if epoch < self.start_epoch:
            return False
        if self.best is None or val_loss <= self.best:
            self.best, self.counter = val_loss, 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.stop = True
        return False

    def state_dict(self) -> dict:
        return {"best": self.best, "counter": self.counter, "stop": self.stop}

    def load_state_dict(self, s: dict) -> None:
        self.best, self.counter, self.stop = s["best"], s["counter"], s["stop"]


# --------------------------------------------------------------------------- loops
def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(model, opt, windows, batch_size, seed, epoch, device, max_batches=None) -> tuple[float, int, float]:
    model.train()
    losses, steps, step_time = [], 0, 0.0
    for bi, (x, y) in enumerate(windows.batches(batch_size, shuffle_seed=seed * 100_003 + epoch, drop_last=True)):
        if max_batches is not None and bi >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        t0 = time.perf_counter()
        opt.zero_grad()
        loss = (model(x) - y).abs().mean()                       # MAE (L1) on the standardised scale
        loss.backward()
        opt.step()
        step_time += time.perf_counter() - t0
        losses.append(loss.item())
        steps += 1
    if not losses:
        raise ValueError("no training batches (batch_size larger than the training split?)")
    return float(np.mean(losses)), steps, step_time


@torch.no_grad()
def evaluate(model, windows, batch_size, device, drop_last, max_batches=None) -> dict:
    model.eval()
    acc, batch_losses = MetricAccumulator(), []
    for bi, (x, y) in enumerate(windows.batches(batch_size, None, drop_last)):
        if max_batches is not None and bi >= max_batches:
            break
        pred = model(x.to(device)).cpu()
        batch_losses.append(float((pred - y).abs().mean()))
        acc.update(pred, y)
    if not batch_losses:
        raise ValueError("no evaluation batches")
    return {"batch_mean_mae": float(np.mean(batch_losses)), "mse": acc.mse, "mae": acc.mae, "n_values": acc.count}


# --------------------------------------------------------------------------- run
def _git_info() -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True,
                                    timeout=10).stdout.strip())
        return {"commit": sha or "unknown", "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def run_dir_name(cfg: dict) -> str:
    d = cfg["data"]
    name = f"{d['name']}_H{d['pred_len']}_seed{cfg['train']['seed']}"
    return f"{name}_{cfg['tag']}" if cfg["tag"] else name


def run_experiment(cfg: dict, out_root: str | Path = "runs", resume: bool = False, device: str = "auto") -> dict:
    cfg = validate_config(cfg)
    d, t, lim = cfg["data"], cfg["train"], cfg["limits"]
    out = Path(out_root) / run_dir_name(cfg)
    if (out / "metrics.json").exists():
        if resume:
            return json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        raise FileExistsError(f"{out} already holds a finished run; choose another seed/tag or output folder")
    if (out / "last.pt").exists() and not resume:
        raise FileExistsError(f"{out} holds an unfinished run; pass resume=True to continue it")
    out.mkdir(parents=True, exist_ok=True)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    seed_all(t["seed"])
    root = Path(d["root"])
    root = root if root.is_absolute() else REPO / root
    bundle = load_dataset(root, d["file"], d["name"], d["seq_len"], d["pred_len"], d["target"])
    model_cfg = ModelConfig.from_dict({**cfg["model"], "seq_len": d["seq_len"], "pred_len": d["pred_len"],
                                       "enc_in": bundle.num_variates})
    model = MLANet(model_cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    es = EarlyStopping(t["patience"], t["early_stop_start_epoch"])
    history: list[dict] = []
    done_epochs = 0
    best_info = {"epoch": None, "val_mae": None}

    resolved = {**cfg, "model_resolved": model_cfg.__dict__ | {"conv_windows": list(model_cfg.conv_windows)}}
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    if resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        es.load_state_dict(ck["es"])
        history, done_epochs, best_info = ck["history"], ck["epoch"], ck["best_info"]
        torch.set_rng_state(ck["rng"].cpu())
        if dev.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])

    t_start = time.perf_counter()
    total_steps, total_step_time = 0, 0.0
    for epoch in range(done_epochs + 1, t["epochs"] + 1):
        if es.stop:
            break
        e0 = time.perf_counter()
        train_loss, steps, step_time = train_epoch(model, opt, bundle.splits["train"], t["batch_size"], t["seed"],
                                                   epoch, dev, lim.get("max_train_batches"))
        total_steps += steps
        total_step_time += step_time
        val = evaluate(model, bundle.splits["val"], t["batch_size"], dev, True, lim.get("max_eval_batches"))
        improved = es.step(epoch, val["batch_mean_mae"])
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_mae": val["batch_mean_mae"]}, out / "best.pt")
            best_info = {"epoch": epoch, "val_mae": val["batch_mean_mae"]}
        lr_used = opt.param_groups[0]["lr"]
        for g in opt.param_groups:
            g["lr"] = lr_at(t["lr"], t["lr_schedule"], epoch)
        history.append({"epoch": epoch, "train_mae": train_loss, "val_mae": val["batch_mean_mae"], "lr": lr_used,
                        "seconds": time.perf_counter() - e0, "steps": steps})
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "es": es.state_dict(), "epoch": epoch,
                    "history": history, "best_info": best_info, "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None}, out / "last.pt")
        with open(out / "log.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)

    fallback = best_info["epoch"] is None            # early stopping never active (e.g. fewer epochs than start epoch)
    if fallback:
        torch.save({"model": model.state_dict(), "epoch": len(history), "val_mae": history[-1]["val_mae"]}, out / "best.pt")
        best_info = {"epoch": len(history), "val_mae": history[-1]["val_mae"]}
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=False)["model"])
    test = evaluate(model, bundle.splits["test"], cfg["eval"]["batch_size"], dev, False, lim.get("max_eval_batches"))

    steps_per_epoch = len(bundle.splits["train"]) // t["batch_size"]
    sps = total_step_time / total_steps if total_steps else None
    metrics = {
        "evidence": cfg["evidence"], "dataset": d["name"], "pred_len": d["pred_len"], "seed": t["seed"], "tag": cfg["tag"],
        "test_mse": test["mse"], "test_mae": test["mae"], "best_epoch": best_info["epoch"], "best_val_mae": best_info["val_mae"],
        "best_checkpoint_fallback": fallback, "epochs_run": len(history), "early_stopped": es.stop,
        "parameters": n_params, "seconds_per_train_step": sps,
        "estimated_seconds_per_full_epoch": (sps * steps_per_epoch) if sps else None,
        "train_steps_per_full_epoch": steps_per_epoch,
        "wall_seconds_this_session": time.perf_counter() - t_start,
        "device": str(dev), "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
        "peak_cuda_mem_bytes": torch.cuda.max_memory_allocated() if dev.type == "cuda" else None,
        "git": _git_info(), "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest(),
        "limits": lim,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
