"""Summarize complete dev/test runs without training, inference or seed selection."""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from .common import (CONDITIONS, config, file_hash, indexed, load_json, prepared,
                     read_jsonl, save_json)
from .evaluate import score

METRICS = ("accuracy", "macro_f1", "balanced_error", "coverage")


def feature_path(cfg, feature_root, dataset, condition, split):
    root = cfg.get("independent_feature_root", feature_root) if condition != "joint" else feature_root
    return Path(root) / dataset / condition / split / "run.json"


class IncompleteSourcesError(ValueError):
    """All missing/unfinished prerequisites, collected before reading predictions."""


def check_sources(cfg, runs_root, feature_root, split, seeds, include_qwen):
    issues = []

    def check(label, files, run_path=None):
        missing = [str(p) for p in files if not p.is_file()]
        if missing:
            issues.append(f"- {label}: missing " + ", ".join(missing))
        if run_path is not None and run_path.is_file():
            try:
                status = load_json(run_path).get("status")
            except (ValueError, OSError, AttributeError) as exc:
                issues.append(f"- {label}: cannot read {run_path}: {exc}")
            else:
                if status != "complete":
                    issues.append(f"- {label}: status={status!r} in {run_path} (unfinished or interrupted)")

    for dataset in cfg["datasets"]:
        check(f"{dataset}/{split} manifests",
              [prepared(cfg, dataset, split), prepared(cfg, dataset, split, "labels")])
        for condition in cfg.get("conditions", CONDITIONS):
            feature = feature_path(cfg, feature_root, dataset, condition, split)
            check(f"features {dataset}/{condition}/{split}", [feature], feature)
            for seed in seeds:
                folder = runs_root / "probe" / dataset / condition / f"s{seed}"
                train_path = folder / "train/run.json"
                train_files = [train_path]
                if split == "dev":
                    train_files.append(folder / "train/dev_predictions.jsonl")
                check(f"probe {dataset}/{condition}/s{seed}/train", train_files, train_path)
                if split == "test":
                    run_path = folder / "test/run.json"
                    check(f"probe {dataset}/{condition}/s{seed}/test",
                          [run_path, folder / "test/predictions.jsonl"], run_path)
            if include_qwen:
                folder = runs_root / "qwen" / dataset / condition / split
                check(f"qwen {dataset}/{condition}/{split}",
                      [folder / "run.json", folder / "predictions.jsonl"], folder / "run.json")
    if issues:
        message = "Summary inputs are not ready:\n" + "\n".join(issues)
        message += "\nComplete the missing runs in the selected runs root; keep completed runs."
        if include_qwen:
            message += "\nFor encoder-only results, omit --include-qwen and choose a separate output directory."
        message += "\nNo predictions were scored and no summary files were written."
        raise IncompleteSourcesError(message)


def mean_std(reports):
    """Average per-run metrics, never pooled predictions or a seed ensemble."""
    if len(reports) < 2 or len({r["n"] for r in reports}) != 1:
        raise ValueError("Need repeated runs on the same sample count")
    return {key: {"mean": statistics.mean(r[key] for r in reports),
                  "std": statistics.stdev(r[key] for r in reports)} for key in METRICS}


def summarize(cfg, runs_root, feature_root, split, seeds, include_qwen=False):
    if split not in ("dev", "test") or len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Use dev/test and exactly three distinct seeds")
    runs_root, feature_root = Path(runs_root), Path(feature_root)
    check_sources(cfg, runs_root, feature_root, split, seeds, include_qwen)
    sources, per_run, table = {}, [], []

    def track(path):
        path = Path(path)
        sha = file_hash(path)
        sources[str(path.resolve())] = sha
        return sha

    def metadata(path, expected):
        track(path)
        value = load_json(path)
        if value.get("status") != "complete" or any(value.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Incomplete or mismatched run: {path}")
        return value

    for dataset in cfg["datasets"]:
        qwen_identity = None
        input_path, label_path = prepared(cfg, dataset, split), prepared(cfg, dataset, split, "labels")
        manifest_hash = track(input_path)
        track(label_path)
        inputs, labels = read_jsonl(input_path), read_jsonl(label_path)
        inputs_by_id = indexed(inputs)
        ids = list(inputs_by_id)
        for condition in cfg.get("conditions", CONDITIONS):
            reports, training_identity = [], None
            feature = metadata(feature_path(cfg, feature_root, dataset, condition, split),
                               dict(dataset=dataset, condition=condition, split=split,
                                    input_manifest_sha256=manifest_hash, planned_ids=ids))
            for method, seed in [("probe", s) for s in seeds] + ([("qwen", None)] if include_qwen else []):
                expected = dict(dataset=dataset, condition=condition)
                if method == "probe":
                    folder = runs_root / method / dataset / condition / f"s{seed}"
                    train = metadata(folder / "train/run.json",
                                     dict(expected, kind="probe_training", seed=seed))
                    if train["config"]["view"] != cfg["view"]:
                        raise ValueError("Training data view differs from requested view")
                    if cfg.get("experiment") == "joint_baseline_v1" and train["config"]["probe"] != cfg["probe"]:
                        raise ValueError("Baseline controls must use the requested identical head training settings")
                    if cfg.get("experiment") == "joint_baseline_v1":
                        for key in ("models", "max_text_length", "experiment"):
                            if train["config"][key] != cfg[key]:
                                raise ValueError(f"Baseline training {key} differs from requested configuration")
                    # Seeds may differ; all three must share the actual training inputs and settings.
                    identity = {k: train[k] for k in ("encoder_signature", "train_feature_sha256",
                        "dev_feature_sha256", "train_labels_sha256", "dev_labels_sha256", "selection")}
                    identity["settings"] = {k: v for k, v in train["config"]["probe"].items()
                                            if k != "log_every_steps"}
                    if training_identity is not None and identity != training_identity:
                        raise ValueError("Seeds use different training conditions")
                    training_identity = identity
                    if train["encoder_signature"] != feature["encoder_signature"]:
                        raise ValueError("Encoder differs between training and evaluation")
                    if split == "dev":
                        run, prediction_path = train, folder / "train/dev_predictions.jsonl"
                        planned = train["dev_ids"]
                        expected_hash = train["files_sha256"]["dev_predictions.jsonl"]
                        if train["dev_feature_sha256"] != feature["features_sha256"]:
                            raise ValueError("Dev features changed since training")
                    else:
                        run = metadata(folder / "test/run.json", dict(expected, kind="probe_prediction", split=split))
                        if run["checkpoint_sha256"] != train["files_sha256"]:
                            raise ValueError("Test predictions refer to a replaced checkpoint")
                        if Path(run["checkpoint"]).resolve() != (folder / "train").resolve():
                            raise ValueError("Test checkpoint path differs from requested seed")
                        if run["feature_sha256"] != feature["features_sha256"]:
                            raise ValueError("Test features differ from recorded predictions")
                        prediction_path = folder / "test/predictions.jsonl"
                        planned, expected_hash = run["planned_ids"], run["predictions_sha256"]
                else:
                    folder = runs_root / method / dataset / condition / split
                    kind = "qwen_classification" if cfg.get("qwen_protocol") == "masc3" else "qwen_observation"
                    run = metadata(folder / "run.json", dict(expected, kind=kind, split=split,
                        input_manifest_sha256=manifest_hash))
                    if kind == "qwen_classification":
                        if run.get("protocol") != "masc3":
                            raise ValueError("Qwen baseline requires matched MASC3 controls")
                        identity = {k: run[k] for k in ("protocol", "model_fingerprint", "prompt_protocol_hash",
                            "system_prompt", "schema_prompt", "task_prompt", "decoding", "device", "precision")}
                        identity["implementation"] = run["source_hashes"]["observe.py"]
                        if qwen_identity is not None and identity != qwen_identity:
                            raise ValueError("Qwen conditions use different models/prompts/decoding/precision/code")
                        qwen_identity = identity
                    for key in ("view", "qwen"):
                        if run["config"][key] != cfg[key]:
                            raise ValueError(f"Qwen {key} differs from requested configuration")
                    prediction_path = folder / "predictions.jsonl"
                    planned, expected_hash = run["planned_ids"], run["predictions_sha256"]
                predictions = read_jsonl(prediction_path)
                if planned != ids or set(indexed(predictions)) != set(ids):
                    raise ValueError(f"Missing, extra or mismatched planned IDs: {prediction_path}")
                if track(prediction_path) != expected_hash:
                    raise ValueError(f"Predictions changed: {prediction_path}")
                if any(r.get("condition") != condition for r in predictions):
                    raise ValueError(f"Wrong input condition: {prediction_path}")
                if method == "qwen" and cfg.get("qwen_protocol") == "masc3":
                    from .observe import input_payload, parse_output
                    for record in predictions:
                        if record.get("protocol") != "masc3":
                            raise ValueError("Mixed Qwen record protocols")
                        if record.get("status") != "runtime_error":
                            parsed = parse_output(record["raw_text"], "masc3")
                            if any(record.get(k) != parsed[k] for k in ("status", "prediction")):
                                raise ValueError("Qwen parsing differs from raw output")
                            original = inputs_by_id[record["id"]]
                            if record["visible_input"] != input_payload(original, condition, "masc3"):
                                raise ValueError("Qwen visible input differs from requested modality")
                report, _ = score(inputs, labels, predictions)
                per_run.append(dict(dataset=dataset, condition=condition, method=method, seed=seed,
                    predictions=str(prediction_path.resolve()), metrics=report,
                    best_epoch=train.get("best_epoch") if method == "probe" else None,
                    trainable_parameters=train.get("parameters") if method == "probe" else 0,
                    training_wall_seconds=train.get("wall_seconds") if method == "probe" else None,
                    prediction_wall_seconds=run.get("wall_seconds") if method == "qwen" or split == "test" else None,
                    peak_cuda_bytes=max((r.get("peak_cuda_bytes") or 0 for r in predictions), default=0) if method == "qwen" else None))
                if method == "probe":
                    reports.append(report)
                else:
                    table.append(dict(dataset=dataset, condition=condition, method="qwen", n=report["n"],
                        runs=1, **{f"{k}_{stat}": report[k] if stat == "mean" else None
                                  for k in METRICS for stat in ("mean", "std")}))
            aggregate = mean_std(reports)
            table.append(dict(dataset=dataset, condition=condition, method="probe", n=len(ids), runs=len(seeds),
                **{f"{k}_{stat}": value for k, values in aggregate.items() for stat, value in values.items()}))
    # Detect changes while files were being read; all outputs are derived, source files stay untouched.
    if any(file_hash(path) != sha for path, sha in sources.items()):
        raise ValueError("A source changed while summarizing")
    return dict(split=split, view=cfg["view"], seeds=list(seeds), std_ddof=1,
        note="Per-run metric mean and sample SD; not an ensemble. All planned IDs including failures count. "
             + ("Qwen is one fixed-decoding run; no SD is estimated. " if include_qwen else "Qwen is not included. ")
             + "Values are proportions, not percentages.",
        inference_performed=False, qwen_included=include_qwen, per_run=per_run, table=table, sources_sha256=sources)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/round1.json")
    p.add_argument("--runs-root", default="runs/round1")
    p.add_argument("--feature-root", default="cache/features/round1")
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--seeds", type=int, nargs=3, default=[42, 13, 87])
    p.add_argument("--include-qwen", action="store_true")
    p.add_argument("--local-effects", action="store_true", help="Also record joint gain/harm, probability mean and seed stability")
    p.add_argument("--output", required=True, help="New directory for summary.json, summary.csv and SUMMARY.md")
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Choose a new summary directory; raw results are never overwritten")
    try:
        cfg = config(args.config)
        result = summarize(cfg, args.runs_root, args.feature_root, args.split, args.seeds, args.include_qwen)
        if args.local_effects:
            from .joint_effects import build_effects
            effects = build_effects(cfg, result)
    except IncompleteSourcesError as exc:
        p.exit(2, f"{exc}\n")
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "summary.json", result)
    if args.local_effects:
        from .joint_effects import write_effects
        write_effects(output, effects)
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["table"][0]))
        writer.writeheader()
        writer.writerows(result["table"])
    lines = [f"# {cfg.get('experiment', 'Round1')} full {args.split}: {result['view']}", "",
        f"Probe seeds: {args.seeds}; mean +/- sample SD (ddof=1), not an ensemble.",
        "Qwen: one fixed-decoding run." if args.include_qwen else "Qwen: not included.",
        "Failures/abstentions remain in the denominator.", "",
        "All displayed metrics are percentages; SD is in percentage points. JSON/CSV use proportions.", "",
        "| Dataset | Condition | Method | N | Runs | Accuracy | Macro-F1 | Balanced error | Coverage |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in result["table"]:
        values = []
        for metric in METRICS:
            value = f"{row[metric + '_mean'] * 100:.2f}"
            if row[metric + '_std'] is not None:
                value += f" +/- {row[metric + '_std'] * 100:.2f}"
            values.append(value)
        lines.append("| " + " | ".join([row["dataset"], row["condition"], row["method"],
                     str(row["n"]), str(row["runs"]), *values]) + " |")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved complete {args.split} summary to {output}; no model inference performed.")


if __name__ == "__main__":
    main()
