from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

# This project uses local model snapshots. Never silently fetch missing assets.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

LABELS = ("negative", "neutral", "positive")
CONDITIONS = ("target", "text", "image")
ROOT = Path(__file__).resolve().parents[2]


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def append_jsonl(file, row):
    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    file.flush()


def indexed(rows):
    result = {}
    for row in rows:
        if row["id"] in result:
            raise ValueError(f"Duplicate ID: {row['id']}")
        result[row["id"]] = row
    return result


def config(path="configs/round1.json"):
    return load_json(ROOT / path)


def prepared(cfg, dataset, split, kind="inputs"):
    if dataset not in cfg["datasets"] or split not in ("train", "dev", "test", "pilot"):
        raise ValueError("Unknown dataset or split")
    return ROOT / cfg["prepared_root"] / cfg["view"] / dataset / f"{split}.{kind}.jsonl"


def visible(row, condition):
    """The single allowlist between the manifest and prediction code."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    result = {"target": row["target"]}
    if condition == "text":
        result["text"] = row["text"]
    elif condition == "image":
        result.update(image_path=row["image_path"], image_sha256=row["image_sha256"])
    return result


def model_identity(cfg, name):
    inventory = load_json(ROOT / cfg["model_inventory"])
    record = inventory["models"][name]
    folder = ROOT / cfg["models"][name]
    if record["path"] != cfg["models"][name]:
        raise ValueError("Model path changed; rerun preflight inventory")
    current = {p.name for p in folder.iterdir() if p.is_file()}
    if current != set(record["files"]):
        raise ValueError("Model file set changed; rerun preflight inventory")
    for name, info in record["files"].items():
        stat = (folder / name).stat()
        if stat.st_size != info["bytes"] or stat.st_mtime_ns != info["mtime_ns"]:
            raise ValueError(f"Model file changed: {name}; rebuild hash inventory")
    return record["fingerprint"]


def environment():
    names = ("torch", "torchvision", "transformers", "accelerate", "numpy", "pillow", "scikit-learn", "safetensors")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def start_run(output, metadata):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source_dir = output / "source"
    source_dir.mkdir()
    hashes = {}
    for p in sorted((ROOT / "src/mmasc").glob("*.py")):
        shutil.copy2(p, source_dir / p.name)
        hashes[p.name] = file_hash(p)
    meta = dict(metadata, created_utc=datetime.now(timezone.utc).isoformat(),
                environment=environment(), source_hashes=hashes, status="started")
    save_json(output / "run.json", meta)
    return meta


def finish_run(output, meta, **extra):
    now = datetime.now(timezone.utc)
    elapsed = (now - datetime.fromisoformat(meta["created_utc"])).total_seconds()
    save_json(Path(output) / "run.json", dict(meta, status="complete", finished_utc=now.isoformat(),
                                            wall_seconds=elapsed, **extra))


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def resolve_device(value):
    import torch
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    return torch.device(value)
