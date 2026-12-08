"""Read the UTF-8 data tables shared by the public experiment commands."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ("negative", "neutral", "positive")


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def records(name):
    return read_jsonl(ROOT / "metadata" / name)

