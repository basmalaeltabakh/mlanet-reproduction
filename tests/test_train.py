"""M5 tests: schedule, early stopping, config guards, tiny end-to-end runs, resume."""
import json
import math

import pytest

from conftest import small_cfg
from src.train import EarlyStopping, lr_at, run_experiment, validate_config


def test_type3_schedule_values():
    base = 1e-4
    assert [lr_at(base, "type3", e) for e in (0, 1, 2, 3)] == [base] * 4
    assert lr_at(base, "type3", 4) == pytest.approx(base * 0.9)
    assert lr_at(base, "type3", 10) == pytest.approx(base * 0.9 ** 7)
    assert lr_at(base, "constant", 50) == base


def test_early_stopping_start_epoch_patience_and_ties():
    es = EarlyStopping(patience=2, start_epoch=5)
    assert [es.step(e, 1.0) for e in (1, 2, 3, 4)] == [False] * 4 and es.best is None     # inactive before epoch 5
    assert es.step(5, 0.5) and es.best == 0.5
    assert es.step(6, 0.5)                                    # tie counts as improvement (released behaviour)
    assert not es.step(7, 0.6) and not es.stop
    assert not es.step(8, 0.6) and es.stop                    # patience 2 reached
    es2 = EarlyStopping(2, 1)
    es2.load_state_dict(es.state_dict())
    assert es2.stop and es2.best == 0.5


def test_config_validation_guards():
    base = small_cfg("x")
    with pytest.raises(ValueError):
        validate_config({**base, "bogus": 1})
    with pytest.raises(ValueError):
        validate_config(small_cfg("x", model={"seq_len": 5}))
    with pytest.raises(ValueError):                                         # variant labelled as primary
        validate_config(small_cfg("x", model={"mlstm_num_heads": 8, "mlstm_qkv_block": 8}))
    ok = validate_config(small_cfg("x", model={"mlstm_num_heads": 8, "mlstm_qkv_block": 8}, evidence="optional_experiment"))
    assert ok["evidence"] == "optional_experiment"
    assert validate_config({**base, "limits": {"max_train_batches": 3}})["evidence"] == "smoke_test"
    assert validate_config({**base, "limits": {"max_train_batches": 3}, "evidence": "optional_experiment"})["evidence"] == "smoke_test"
    with pytest.raises(ValueError):
        validate_config(small_cfg("x", train={"loss": "mse"}))


def test_end_to_end_tiny_run_learns_and_writes_artifacts(synth_dir, tmp_path):
    m = run_experiment(small_cfg(synth_dir), tmp_path / "runs")
    run = tmp_path / "runs" / "Synth_H8_seed2023"
    for f in ("config.yaml", "log.csv", "metrics.json", "best.pt", "last.pt"):
        assert (run / f).exists(), f
    assert m["evidence"] == "primary_reproduction" and m["epochs_run"] == 4 and not m["best_checkpoint_fallback"]
    assert math.isfinite(m["test_mse"]) and math.isfinite(m["test_mae"])
    rows = (run / "log.csv").read_text().strip().splitlines()
    first, last = rows[1].split(","), rows[-1].split(",")
    assert float(last[1]) < float(first[1])                    # training MAE decreased
    with pytest.raises(FileExistsError):                       # runs are never overwritten
        run_experiment(small_cfg(synth_dir), tmp_path / "runs")


def test_metrics_json_contents(synth_dir, tmp_path):
    run_experiment(small_cfg(synth_dir), tmp_path)
    m = json.loads((tmp_path / "Synth_H8_seed2023" / "metrics.json").read_text())
    for k in ("parameters", "git", "torch", "device", "seconds_per_train_step", "config_sha256", "best_val_mae"):
        assert k in m


def test_smoke_limits_label_and_fallback_checkpoint(synth_dir, tmp_path):
    cfg = small_cfg(synth_dir, train={"epochs": 2, "early_stop_start_epoch": 5}, limits={"max_train_batches": 3, "max_eval_batches": 2})
    m = run_experiment(cfg, tmp_path)
    assert m["evidence"] == "smoke_test" and m["best_checkpoint_fallback"] and m["epochs_run"] == 2


def test_resume_reproduces_uninterrupted_run(synth_dir, tmp_path):
    full = run_experiment(small_cfg(synth_dir), tmp_path / "A")
    cfg2 = small_cfg(synth_dir, train={"epochs": 2})
    run_experiment(cfg2, tmp_path / "B")
    (tmp_path / "B" / "Synth_H8_seed2023" / "metrics.json").unlink()      # emulate an interrupted session
    part = run_experiment(small_cfg(synth_dir), tmp_path / "B", resume=True)
    assert part["epochs_run"] == 4
    assert part["test_mse"] == pytest.approx(full["test_mse"], rel=1e-6)
    assert part["best_val_mae"] == pytest.approx(full["best_val_mae"], rel=1e-6)


def test_same_seed_same_result_different_seed_differs(synth_dir, tmp_path):
    a = run_experiment(small_cfg(synth_dir), tmp_path / "a")
    b = run_experiment(small_cfg(synth_dir), tmp_path / "b")
    c = run_experiment(small_cfg(synth_dir, train={"seed": 2024}), tmp_path / "c")
    assert a["test_mse"] == b["test_mse"] and a["test_mse"] != c["test_mse"]
