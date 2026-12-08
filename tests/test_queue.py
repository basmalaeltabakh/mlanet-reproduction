"""Tests for the cloud job queue (no training is run)."""
import sys
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_queue", ROOT / "scripts" / "run_queue.py")
rq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq)


def test_all_jobs_build_valid_configs():
    for name, jobs in rq.job_sets().items():
        assert jobs, name
        for j in jobs:
            cfg = rq.build_config(j)
            assert cfg["data"]["pred_len"] == j["pred_len"] and cfg["train"]["seed"] == j["seed"]


def test_job_set_contents():
    sets = rq.job_sets()
    assert [(j["pred_len"], j["tag"], j["evidence"]) for j in sets["m7"]] == [
        (96, "", "primary_reproduction"), (96, "h8b8", "optional_experiment")]
    all_ = sets["etth1_all"]
    assert len(all_) == 12 and {j["seed"] for j in all_} == {2023, 2024, 2025}
    assert [j["seed"] for j in all_[:4]] == [2023] * 4            # seed-major: a cut session still yields seed 2023
    assert all(j["evidence"] == "primary_reproduction" and not j["sets"] for j in all_)


def test_h8b8_job_changes_only_heads_and_block():
    cfg = rq.build_config(rq.job_sets()["m7"][1])
    assert cfg["model"]["mlstm_num_heads"] == 8 and cfg["model"]["mlstm_qkv_block"] == 8
    assert cfg["evidence"] == "optional_experiment" and cfg["tag"] == "h8b8"
    primary = rq.build_config(rq.job_sets()["m7"][0])
    assert "mlstm_num_heads" not in primary["model"]            # primary keeps the 4/4 defaults


def test_run_status_transitions(tmp_path):
    j = rq.job_sets()["m7"][0]
    assert rq.run_status(j, tmp_path) == "new"
    d = tmp_path / "ETTh1_H96_seed2023"
    d.mkdir()
    (d / "last.pt").write_bytes(b"x")
    assert rq.run_status(j, tmp_path) == "resume"
    (d / "metrics.json").write_text("{}")
    assert rq.run_status(j, tmp_path) == "done"


def _m(**kw):
    base = dict(dataset="ETTh1", pred_len=96, seed=2023, tag="", evidence="primary_reproduction",
                test_mse=0.352, test_mae=0.381, epochs_run=10)
    base.update(kw)
    return base


def test_compare_row_flags_only_large_deltas():
    assert "investigate" not in rq.compare_row(_m())
    assert "investigate" in rq.compare_row(_m(test_mse=0.40))
    assert "paper" not in rq.compare_row(_m(evidence="smoke_test"))
    assert "paper" not in rq.compare_row(_m(dataset="NoSuchDataset"))      # no paper reference recorded -> no comparison
    assert "paper 0.139/0.179" in rq.compare_row(_m(dataset="Weather", pred_len=96, test_mse=0.139, test_mae=0.179))


def test_failing_job_does_not_stop_the_queue(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_run(cfg, out, resume=True, device="auto"):
        calls.append(cfg["data"]["pred_len"])
        if cfg["data"]["pred_len"] == 192:
            raise FileNotFoundError("no such csv")
        return _m(pred_len=cfg["data"]["pred_len"])

    monkeypatch.setattr(rq, "run_experiment", fake_run)
    monkeypatch.setattr(rq, "job_sets", lambda: {"x": [rq.job("configs/etth1.yaml", h) for h in (96, 192, 336)]})
    monkeypatch.setattr(sys, "argv", ["run_queue.py", "--jobs", "x", "--out", str(tmp_path)])
    assert rq.main() == 1                                     # a failure is reported through the exit code
    assert calls == [96, 192, 336]                           # but the jobs after it still ran
    assert "FAILED" in capsys.readouterr().out
