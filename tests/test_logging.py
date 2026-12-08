import csv
import io

import numpy as np
import pytest
import torch

from mmasc.common import read_jsonl
from mmasc.probe import fit
from mmasc.run_logging import PredictionProgress, TrainingLog


def settings(**overrides):
    return dict(dict(hidden_size=8, dropout=.1, epochs=1, patience=3,
                     batch_size=4, learning_rate=.01, weight_decay=.01, log_every_steps=20), **overrides)


def toy(n):
    rng = np.random.default_rng(12)
    return rng.normal(size=(n, 3)).astype(np.float32), [i % 3 for i in range(n)]


def test_every_step_saved_and_weighted_tail_logged(tmp_path):
    x, y = toy(83)  # 21 batches; final batch is smaller.
    with TrainingLog(tmp_path) as logger:
        _, _, _, history, _ = fit(x, y, x[:6], y[:6], settings(), 42, logger=logger)
    rows = read_jsonl(tmp_path / "steps.jsonl")
    assert [r["global_step"] for r in rows] == list(range(1, 22))
    assert rows[-1]["batch_size"] == 3 and rows[-1]["window_samples"] == 3
    assert rows[19]["window_loss"] == pytest.approx(sum(r["loss"] * r["batch_size"] for r in rows[:20]) / 80)
    assert history[0]["train_loss"] == pytest.approx(sum(r["loss"] * r["batch_size"] for r in rows) / 83)
    assert sorted(i for r in rows for i in r["batch_indices"]) == list(range(83))
    lines = (tmp_path / "train.log").read_text().splitlines()
    step_lines = [line for line in lines if "window_loss=" in line]
    assert len(step_lines) == 2 and "step=20 " in step_lines[0] and "step=21 " in step_lines[1]
    with (tmp_path / "steps.csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert [float(r["loss"]) for r in csv_rows] == [r["loss"] for r in rows]
    assert read_jsonl(tmp_path / "history.jsonl") == history
    assert all(r["step_seconds"] >= 0 and r["elapsed_seconds"] >= r["step_seconds"] for r in rows)


def test_logging_does_not_change_optimization_or_selection(tmp_path):
    x, y = toy(15)
    cfg = settings(epochs=3, log_every_steps=2)
    bare = fit(x, y, x[:6], y[:6], cfg, 42)
    with TrainingLog(tmp_path, console=False) as logger:
        logged = fit(x, y, x[:6], y[:6], cfg, 42, logger=logger)
    assert bare[-1] == logged[-1]
    for key, value in bare[0].state_dict().items():
        assert torch.equal(value, logged[0].state_dict()[key])
    for a, b in zip(bare[3], logged[3]):
        for key in ("train_loss", "train_accuracy", "train_eval_loss", "dev_loss", "dev", "is_best", "best_epoch"):
            assert a[key] == b[key]
    assert all(row["dev_minus_train_eval_loss"] == row["dev_loss"] - row["train_eval_loss"] for row in logged[3])


def test_interruption_keeps_step_logs(tmp_path):
    x, y = toy(15)
    with pytest.raises(KeyboardInterrupt):
        with TrainingLog(tmp_path, console=False) as logger:
            original = logger.step

            def interrupt(row, display=False):
                original(row, display)
                if row["global_step"] == 2:
                    raise KeyboardInterrupt("synthetic interruption")

            logger.step = interrupt
            fit(x, y, x[:6], y[:6], settings(), 42, logger=logger)
    assert len(read_jsonl(tmp_path / "steps.jsonl")) == 2
    assert "STOPPED KeyboardInterrupt" in (tmp_path / "train.log").read_text()


def test_progress_counts_failures_and_does_not_fake_completion():
    output = io.StringIO()
    with PredictionProgress(5, "synthetic", file=output) as progress:
        for status in ("ok", "abstain", "parse_error", "runtime_error", "ok"):
            progress.update({"status": status})
        assert progress.bar.n == 5
        assert progress.counts["ok"] == 2
    assert "100%" in output.getvalue() and "failed=2" in output.getvalue()
    output = io.StringIO()
    with PredictionProgress(5, "partial", file=output) as progress:
        progress.update({"status": "runtime_error"})
    assert progress.bar.n == 1
    assert "100%" not in output.getvalue()
