"""Export saved dev predictions by manifest ID; never load or run a model."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import (CONDITIONS, config, file_hash, finish_run, indexed, load_json,
                     prepared, read_jsonl, start_run, write_jsonl)


def select_predictions(dev_inputs, requested_inputs, predictions, dev_ids, condition):
    dev, requested, outputs = map(indexed, (dev_inputs, requested_inputs, predictions))
    if len(dev_ids) != len(set(dev_ids)) or set(dev_ids) != set(dev) or set(outputs) != set(dev):
        raise ValueError("Saved dev prediction IDs must exactly match the training run and dev manifest")
    if not requested or set(requested) - set(dev):
        raise ValueError("Requested samples must be a nonempty subset of dev")
    if any(row != dev[id_] for id_, row in requested.items()):
        raise ValueError("Requested input content differs from dev, despite matching IDs")
    if any(row.get("condition") != condition for row in outputs.values()):
        raise ValueError("Saved dev prediction condition differs")
    # Keep all original fields/statuses, including failures; use manifest order.
    return [outputs[id_] for id_ in requested]


def export(args):
    if args.split not in ("pilot", "dev"):
        raise ValueError("Only pilot/dev can be exported from saved dev predictions")
    cfg, checkpoint = config(args.config), Path(args.checkpoint)
    source = checkpoint / "dev_predictions.jsonl"
    source_run = checkpoint / "run.json"
    run_sha = file_hash(source_run)
    training = load_json(source_run)
    if training["kind"] != "probe_training" or training["status"] != "complete":
        raise ValueError("A complete probe training run is required")
    for key in ("dataset", "condition", "seed"):
        if training[key] != getattr(args, key):
            raise ValueError(f"Training {key} differs from requested export")
    if training["config"]["view"] != cfg["view"]:
        raise ValueError("Training data view differs from requested export")
    prediction_sha = file_hash(source)
    if prediction_sha != training["files_sha256"]["dev_predictions.jsonl"]:
        raise ValueError("Saved dev predictions changed")

    dev_path = prepared(cfg, args.dataset, "dev")
    requested_path = prepared(cfg, args.dataset, args.split)
    dev_sha, requested_sha = file_hash(dev_path), file_hash(requested_path)
    # Original training records did not save the input manifest hash directly.
    # Their dev feature metadata links that hash to the feature hash in run.json.
    # Read metadata only: no feature array, encoder, checkpoint or label loading.
    feature_run = Path(args.dev_features) / "run.json"
    feature_run_sha = file_hash(feature_run)
    features = load_json(feature_run)
    if (features["status"] != "complete" or features["split"] != "dev"
            or features["dataset"] != args.dataset or features["condition"] != args.condition
            or features["encoder_signature"] != training["encoder_signature"]
            or features["features_sha256"] != training["dev_feature_sha256"]
            or features["planned_ids"] != training["dev_ids"]
            or features["input_manifest_sha256"] != dev_sha):
        raise ValueError("Dev manifest/feature provenance differs from the saved training run")
    requested = read_jsonl(requested_path)
    rows = select_predictions(read_jsonl(dev_path), requested, read_jsonl(source),
                              training["dev_ids"], args.condition)
    # Detect a source being replaced while reading, before publishing an export.
    for path, sha in ((source_run, run_sha), (source, prediction_sha), (dev_path, dev_sha),
                      (requested_path, requested_sha), (feature_run, feature_run_sha)):
        if file_hash(path) != sha:
            raise ValueError(f"Export source changed while reading: {path}")
    metadata = dict(kind="probe_prediction_export", dataset=args.dataset, condition=args.condition,
                    seed=args.seed, split=args.split, planned_ids=[r["id"] for r in requested],
                    input_manifest_sha256=requested_sha, source_dev_manifest_sha256=dev_sha,
                    source_run=str(source_run.resolve()), source_run_sha256=run_sha,
                    source_predictions=str(source.resolve()), source_predictions_sha256=prediction_sha,
                    source_feature_metadata_sha256=feature_run_sha, inference_performed=False)
    out = Path(args.output)
    if out.exists():
        previous = load_json(out / "run.json")
        if (previous.get("status") == "complete" and all(previous.get(k) == v for k, v in metadata.items())
                and file_hash(out / "predictions.jsonl") == previous.get("predictions_sha256")
                and read_jsonl(out / "predictions.jsonl") == rows):
            print(f"Reusing verified {args.split} export: {out} ({len(rows)} records; no inference)")
            return
        raise ValueError(f"Existing export differs or predates extraction; use a new output directory: {out}")
    run = start_run(out, metadata)
    write_jsonl(out / "predictions.jsonl", rows)
    finish_run(out, run, predictions_sha256=file_hash(out / "predictions.jsonl"))
    print(f"Exported {len(rows)} saved dev predictions to {out} ({args.split}; no inference)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/round1.json")
    p.add_argument("--dataset", required=True)
    p.add_argument("--condition", required=True, choices=(*CONDITIONS, "joint"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dev-features", required=True)
    p.add_argument("--split", choices=("pilot", "dev"), required=True)
    p.add_argument("--output", required=True)
    export(p.parse_args())


if __name__ == "__main__":
    main()
