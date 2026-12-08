from copy import deepcopy
from pathlib import Path

import pytest

from mmasc.common import ROOT, environment, file_hash, load_json, save_json
from mmasc.training_run import (check_same_training, checked_output, output_lock,
                                training_code, training_identity, training_run)


@pytest.fixture
def planned(tmp_path, monkeypatch):
    monkeypatch.setattr("mmasc.training_run.ROOT", tmp_path)
    return dict(kind="probe_training", dataset="toy", condition="target", seed=42,
                encoder_signature="encoder", train_feature_sha256="train", dev_feature_sha256="dev",
                train_labels_sha256="gold", dev_labels_sha256="devgold", selection="dev",
                train_ids=["a", "b"], dev_ids=["c"], environment=environment(),
                config=dict(view="group_clean", probe=dict(hidden_size=8, dropout=.1, epochs=2,
                    patience=2, batch_size=3, learning_rate=.01, weight_decay=.01)))


def snapshot(folder):
    return {str(p.relative_to(folder)): file_hash(p) for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("key,value", [
    ("seed", 13), ("condition", "image"), ("dataset", "other"),
    ("encoder_signature", "new"), ("train_feature_sha256", "new"),
    ("dev_feature_sha256", "new"), ("train_labels_sha256", "new"),
    ("dev_labels_sha256", "new"), ("train_ids", ["b", "a"]), ("selection", "other"),
])
def test_changed_training_keeps_entire_old_directory(tmp_path, planned, key, value):
    out = tmp_path / "train"
    with training_run(out, planned):
        pass
    before = snapshot(out)
    with pytest.raises(ValueError, match="Training differs"):
        with training_run(out, dict(planned, **{key: value})):
            pytest.fail("Must not overwrite")
    assert snapshot(out) == before


def test_learning_rate_code_and_environment_are_part_of_identity(tmp_path, planned):
    out = tmp_path / "train"
    with training_run(out, planned):
        pass
    code = training_code(ROOT / "src/mmasc")
    for field in ("learning_rate", "code", "environment"):
        other, changed_code = deepcopy(planned), dict(code)
        if field == "learning_rate":
            other["config"]["probe"][field] = .1
        elif field == "code":
            changed_code["probe.py:fit"] = "changed_optimizer"
        else:
            other["environment"]["packages"]["torch"] = "different"
        with pytest.raises(ValueError, match="Training differs"):
            check_same_training(out, training_identity(other, changed_code))


def test_partial_run_restarts_and_siblings_survive(tmp_path, planned):
    out, sibling = tmp_path / "train", tmp_path / "test"
    sibling.mkdir()
    (sibling / "predictions.jsonl").write_text("keep")
    with pytest.raises(KeyboardInterrupt):
        with training_run(out, planned):
            (out / "steps.jsonl").write_text("partial")
            raise KeyboardInterrupt
    before = load_json(out / "run.json")
    with training_run(out, planned) as run:
        assert run["replaced_run"]["status"] == "started"
        assert run["created_utc"] != before["created_utc"]
        assert not (out / "steps.jsonl").exists()
    assert (sibling / "predictions.jsonl").read_text() == "keep"


def test_missing_metadata_and_changed_source_are_not_erased(tmp_path, planned):
    out = tmp_path / "train"
    out.mkdir()
    (out / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match="Cannot verify"):
        with training_run(out, planned):
            pytest.fail("Must not overwrite unknown directory")
    assert (out / "notes.txt").read_text() == "keep"
    out2 = tmp_path / "other"
    with training_run(out2, planned):
        pass
    (out2 / "source/probe.py").write_text("changed")
    before = snapshot(out2)
    with pytest.raises(ValueError, match="source changed"):
        with training_run(out2, planned):
            pytest.fail("Must not overwrite unknown implementation")
    assert snapshot(out2) == before


def test_output_scope_and_active_lock(tmp_path, planned):
    with pytest.raises(ValueError, match="inside the project"):
        checked_output(tmp_path, ())
    with pytest.raises(ValueError, match="inside the project"):
        checked_output(tmp_path.parent / "outside", ())
    with pytest.raises(ValueError, match="contains an input"):
        checked_output(tmp_path / "run", [tmp_path / "run/input.json"])
    out = tmp_path / "train"
    with training_run(out, planned):
        before = snapshot(out)
        with pytest.raises(RuntimeError, match="in use"):
            with training_run(out, planned):
                pytest.fail("Must not overwrite active training")
        assert snapshot(out) == before
    # Closing a failed/completed process's handle releases the lock.
    with output_lock(out):
        pass


def test_invalid_logging_config_does_not_delete_previous_run(tmp_path, planned):
    out = tmp_path / "train"
    with training_run(out, planned):
        pass
    before = snapshot(out)
    planned["config"]["probe"]["log_every_steps"] = 0
    with pytest.raises(ValueError, match="positive integer"):
        with training_run(out, planned):
            pytest.fail("Must validate before overwriting")
    assert snapshot(out) == before
