"""Replace a probe run only after verifying the same training experiment."""
from __future__ import annotations

import ast
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from .common import ROOT, LABELS, digest, environment, file_hash, load_json, start_run

# This one logging-only migration was checked with identical weights, losses and
# selection on synthetic data; see reports/logging_verification.json. Do not
# add aliases for scientific/optimizer changes or unverified code revisions.
FIT_EQUIVALENCE = {
    "5edb76e6222cefe09d56d1055e698d90f725d4905b9de017a232d7fdb04e03f9":
    "00747c82a09384fca218ea1b3b0038957067010c2a92f2064039bbf58f4ed425",
}


def training_code(source, expected_hashes=None):
    """Read saved code as data, never import/execute an old run's snapshot."""
    result = {}
    for filename, names in {"probe.py": ("head", "fit"),
                            "common.py": ("seed_everything",),
                            "evaluate.py": ("metrics",)}.items():
        path = Path(source) / filename
        if expected_hashes is not None and file_hash(path) != expected_hashes[filename]:
            raise ValueError(f"Saved training source changed: {filename}")
        nodes = {node.name: node for node in ast.parse(path.read_text(encoding="utf-8-sig")).body
                 if isinstance(node, ast.FunctionDef)}
        for name in names:
            sha = digest(ast.dump(nodes[name], include_attributes=False))
            result[f"{filename}:{name}"] = FIT_EQUIVALENCE.get(sha, sha) if name == "fit" else sha
    return result


def training_identity(meta, code):
    """Ignore display frequency and unrelated Qwen/path settings, not training."""
    keys = ("kind", "dataset", "condition", "seed", "encoder_signature",
            "train_feature_sha256", "dev_feature_sha256", "train_labels_sha256",
            "dev_labels_sha256", "selection")
    result = {key: meta[key] for key in keys}
    if result["kind"] != "probe_training":
        raise ValueError("Existing output is not a probe training run")
    result.update(view=meta["config"]["view"], class_order=list(LABELS), code=code,
                  train_ids_sha256=digest(meta["train_ids"]), dev_ids_sha256=digest(meta["dev_ids"]))
    result.update({f"probe.{k}": v for k, v in meta["config"]["probe"].items() if k != "log_every_steps"})
    env = meta["environment"]
    result.update(python=env["python"], platform=env["platform"])
    result.update({f"package.{k}": env["packages"][k] for k in ("torch", "numpy", "scikit-learn")})
    return result


def check_same_training(output, planned):
    """Read-only check, also supports the original run.json without a signature."""
    output = Path(output)
    try:
        old = load_json(output / "run.json")
        previous = training_identity(old, training_code(output / "source", old["source_hashes"]))
        if "training_signature" in old and old["training_signature"] != digest(previous):
            raise ValueError("Saved training signature does not match its metadata/source")
    except (OSError, KeyError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Cannot verify existing training in {output}; nothing overwritten: {exc}") from exc
    differences = sorted(k for k in previous.keys() | planned.keys() if previous.get(k) != planned.get(k))
    if differences:
        raise ValueError("Training differs; nothing overwritten. Changed: " + ", ".join(differences)
                         + ". Use a different output directory / RUNS_ROOT.")
    return old


def checked_output(output, protected):
    """Bound recursive replacement to the explicitly selected project directory."""
    output = Path(output).absolute()
    resolved = output.resolve()
    root = ROOT.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"Training output must be a directory inside the project: {resolved}")
    for path in (output, *output.parents):
        if path.is_symlink() or (path.exists() and getattr(path.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError(f"Training output must not traverse a symlink/junction: {path}")
        if path == root:
            break
    for path in protected:
        if Path(path).resolve().is_relative_to(resolved):
            raise ValueError(f"Training output contains an input/source path: {path}")
    return resolved


@contextmanager
def output_lock(output):
    # Keep the lock beside the directory being replaced. OS locks release on
    # interruption/crash; the persistent one-byte file is not a stale lock.
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Training output is in use by another process: {output}") from exc
        yield


@contextmanager
def training_run(output, metadata, protected=()):
    output = checked_output(output, protected)
    log_every = metadata["config"]["probe"].get("log_every_steps", 20)
    if type(log_every) is not int or log_every < 1:
        raise ValueError("log_every_steps must be a positive integer")
    metadata = dict(metadata, environment=environment())
    identity = training_identity(metadata, training_code(Path(__file__).parent))
    with output_lock(output):
        replaced = None
        if output.exists():
            previous = check_same_training(output, identity)
            replaced = {"created_utc": previous.get("created_utc"), "status": previous.get("status"),
                        "run_json_sha256": file_hash(output / "run.json")}
            # Recheck the exact target immediately before recursive deletion.
            checked_output(output, protected)
            print(f"Identical training verified; overwriting: {output}", flush=True)
            shutil.rmtree(output)
        run = start_run(output, dict(metadata, training_signature=digest(identity), replaced_run=replaced))
        yield run
