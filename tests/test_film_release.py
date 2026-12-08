import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from experiment import build_requests, parse_answer
from release_data import ROOT, records


def test_frame_and_caption_membership():
    frames = records("frames.jsonl")
    images = {r["image_sha256"] for r in frames}
    queries = records("queries.jsonl")
    assert len(images) == len(frames) == 211
    assert len({r["id"] for r in queries}) == len(queries) == 227
    assert {r["image_sha256"] for r in queries} == images
    index = json.loads((ROOT / "metadata/captions/index.json").read_text("utf8"))
    assert len(index) == 12
    for name in index:
        bank = records(f"captions/{name}.jsonl")
        assert len(bank) == len(images)
        assert {r["image_sha256"] for r in bank} == images
        assert all(hashlib.sha256(r["raw_output"].encode()).hexdigest() == r["caption_sha256"] for r in bank)


@pytest.mark.parametrize(("condition", "layout"), [
    ("P-Q", ["text"]), ("P-H", ["image", "text"]), ("DS", ["text", "text"]),
    ("V_full_DS", ["image", "text", "text"]), ("V_full_DV_text_first", ["text", "image", "text"]),
])
def test_visible_inputs(condition, layout):
    args = SimpleNamespace(condition=condition, dv="qwen3vl", strict_json=False)
    requests = list(build_requests(args))
    assert len(requests) == 227
    for row in requests:
        parts = row["messages"][-1]["content"]
        assert [p["type"] for p in parts] == layout
        assert ("Holder: " in parts[-1]["text"]) == (condition != "P-H")


def test_scoring_reference():
    output = subprocess.check_output([sys.executable, str(ROOT / "score.py"),
                                      str(ROOT / "metadata/examples/qwen3vl_ds.jsonl")])
    metrics = json.loads(output)
    assert metrics["queries"] == 227
    assert metrics["accuracy"] == pytest.approx(116 / 227)
    assert metrics["macro_f1"] == pytest.approx(0.34926673014964144)


def test_parse_final_answer():
    assert parse_answer('{"label":"positive"}') == "positive"
    assert parse_answer('{"label":"negative","label":"positive"}') is None
    assert parse_answer("unclear") is None

