"""Verify saved independent features and concatenate by ID; never run encoders."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import (ROOT, config, digest, file_hash, finish_run, indexed, load_json,
                     model_identity, prepared, read_jsonl, start_run, visible, write_jsonl)


def joint_visible(row):
    return {**visible(row, "text"), **visible(row, "image")}


def feature_folder(cfg, joint_root, dataset, condition, split):
    root = cfg["independent_feature_root"] if condition != "joint" else joint_root
    return ROOT / root / dataset / condition / split


def verified(cfg, folder, dataset, condition, split):
    """Check cache bytes, scope, trace and model identity before reusing values."""
    from .probe import load_features
    folder = Path(folder)
    x, ids, meta = load_features(folder)
    if condition not in ("text", "image") or x.shape[1] != {"text": 768, "image": 1280}[condition]:
        raise ValueError("Unexpected independent encoder dimensions")
    path = prepared(cfg, dataset, split)
    rows = indexed(read_jsonl(path))
    expected = dict(kind="frozen_features", dataset=dataset, condition=condition,
                    split=split, input_manifest_sha256=file_hash(path))
    if any(meta.get(k) != v for k, v in expected.items()) or set(ids) != set(rows):
        raise ValueError(f"Cache scope/input mismatch: {folder}")
    for key in ("models", "max_text_length", "view"):
        if meta["config"][key] != cfg[key]:
            raise ValueError(f"Cache {key} mismatch: {folder}")
    if file_hash(folder / "records.jsonl") != meta["records_sha256"]:
        raise ValueError("Feature records changed")
    traces = indexed(read_jsonl(folder / "records.jsonl"))
    if set(traces) != set(ids):
        raise ValueError("Feature trace IDs mismatch")
    for id_, row in rows.items():
        payload, record = visible(row, condition), traces[id_]
        if (record.get("condition") != condition or record.get("status") != "ok"
                or record.get("visible_input") != payload or record.get("visible_input_hash") != digest(payload)):
            raise ValueError(f"Feature trace input mismatch: {id_}")
    identity = {"text": model_identity(cfg, "text")}
    if condition == "image":
        identity["vision"] = model_identity(cfg, "vision")
    for name in ("common.py", "features.py"):
        if file_hash(folder / "source" / name) != meta["source_hashes"][name]:
            raise ValueError("Saved feature source changed")
    signature = digest(dict(condition=condition, models=identity, max_length=cfg["max_text_length"],
        pooling="non_special_masked_mean", exif_transpose=True, precision="float32", device=meta["device"],
        batch_size=meta["batch_size"], versions=meta["environment"], code=meta["source_hashes"]["features.py"],
        common_code=meta["source_hashes"]["common.py"]))
    if signature != meta["encoder_signature"] or x.dtype != np.float32:
        raise ValueError("Cache encoder identity/precision mismatch")
    return x, ids, meta, traces


def concatenate(tx, tids, vx, vids, ordered_ids):
    if (len(set(tids)) != len(tids) or len(set(vids)) != len(vids)
            or len(set(ordered_ids)) != len(ordered_ids) or set(tids) != set(vids)
            or set(tids) != set(ordered_ids) or len(tx) != len(tids) or len(vx) != len(vids)):
        raise ValueError("Cannot concatenate missing/duplicate/unmatched IDs")
    ti, vi = {id_: i for i, id_ in enumerate(tids)}, {id_: i for i, id_ in enumerate(vids)}
    return np.concatenate([tx[[ti[i] for i in ordered_ids]], vx[[vi[i] for i in ordered_ids]]], axis=1)


def prepare_features(cfg, joint_root, dataset, condition, split, check_only=False):
    conditions = ("text", "image") if condition == "joint" else (condition,)
    parts, sources = {}, {}
    for c in conditions:
        folder = feature_folder(cfg, joint_root, dataset, c, split)
        parts[c] = verified(cfg, folder, dataset, c, split)
        for name in ("run.json", "features.npz", "records.jsonl"):
            sources[str((folder / name).resolve())] = file_hash(folder / name)
    if condition != "joint" or check_only:
        print(f"Verified saved features: {dataset}/{condition}/{split}; no encoder inference")
        return
    tx, tids, tm, tr = parts["text"]
    vx, vids, vm, vr = parts["image"]
    if (tx.shape[1], vx.shape[1]) != (768, 1280):
        raise ValueError("Expected RoBERTa 768 + target/CLIP 1280 dimensions")
    manifest = prepared(cfg, dataset, split)
    rows = read_jsonl(manifest)
    ids = [r["id"] for r in rows]
    x = concatenate(tx, tids, vx, vids, ids)
    signature = digest(dict(operation="concat_text_then_target_clip_v1",
                            text=tm["encoder_signature"], image=vm["encoder_signature"]))
    metadata = dict(kind="composed_frozen_features", dataset=dataset, condition="joint", split=split,
        config=cfg, encoder_signature=signature, input_manifest_sha256=file_hash(manifest),
        planned_ids=ids, sources_sha256=sources, inference_performed=False, dimensions=x.shape[1])
    output = feature_folder(cfg, joint_root, dataset, condition, split)
    records = [dict(id=r["id"], condition="joint", status="ok", visible_input=joint_visible(r),
                    visible_input_hash=digest(joint_visible(r)), text_trace=tr[r["id"]], image_trace=vr[r["id"]]) for r in rows]
    if any(file_hash(p) != sha for p, sha in sources.items()):
        raise ValueError("Source changed during feature composition")
    if output.exists():
        from .probe import load_features
        old_x, old_ids, old = load_features(output)
        if (any(old.get(k) != v for k, v in metadata.items() if k != "config")
                or old_ids != ids or not np.array_equal(old_x, x)
                or file_hash(output / "records.jsonl") != old["records_sha256"]
                or read_jsonl(output / "records.jsonl") != records):
            raise ValueError("Existing joint cache differs; choose a new feature root")
        print(f"Reusing verified joint cache: {output}")
        return
    run = start_run(output, metadata)
    np.savez_compressed(output / "features.npz", features=x, ids=np.array(ids))
    write_jsonl(output / "records.jsonl", records)
    finish_run(output, run, features_sha256=file_hash(output / "features.npz"),
               records_sha256=file_hash(output / "records.jsonl"), n=len(ids))
    print(f"Joined {len(ids)} saved feature pairs: {output}; no encoder inference")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/joint_baseline.json")
    p.add_argument("--joint-root", default="cache/features/joint_baseline_v1")
    p.add_argument("--dataset", required=True)
    p.add_argument("--condition", choices=("text", "image", "joint"), required=True)
    p.add_argument("--split", choices=("train", "dev", "test"), required=True)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    prepare_features(config(a.config), a.joint_root, a.dataset, a.condition, a.split, a.check_only)


if __name__ == "__main__":
    main()
