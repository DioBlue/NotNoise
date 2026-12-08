"""Offline full-anchor metrics and local gain/harm, with mandatory baseline controls."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .anchor_models import CONDITIONS
from .anchors import check_hashes, checkpoint, protocol
from .common import ROOT, LABELS, file_hash, indexed, load_json, prepared, read_jsonl, save_json, write_jsonl
from .evaluate import score
from .joint_effects import change, decision, disagreement, probability_mean, validated_probabilities
from .summarize import IncompleteSourcesError, METRICS, check_sources, mean_std, summarize


def prerequisites(cfg, base, runs, split):
    issues = []
    for ds in base["datasets"]:
        for condition in CONDITIONS:
            for seed in cfg["seeds"]:
                folder = runs / ds / condition / f"s{seed}"
                paths = [folder / "train/run.json", folder / "train/model.safetensors",
                         folder / "train/selected_dev/predictions.jsonl"]
                if split == "test":
                    paths += [folder / "test/run.json", folder / "test/predictions.jsonl"]
                for path in paths:
                    if not path.is_file():
                        issues.append(f"missing {path}")
                    elif path.name == "run.json" and load_json(path).get("status") != "complete":
                        issues.append(f"unfinished {path}")
    try:
        check_sources(base, ROOT / cfg["baseline_runs_root"], ROOT / cfg["baseline_feature_root"], split, cfg["seeds"], False)
    except IncompleteSourcesError as exc:
        issues.append(str(exc))
    if issues:
        raise IncompleteSourcesError("Anchor summary is not ready:\n- " + "\n- ".join(issues)
                                     + "\nNo results written. Complete missing runs; keep completed runs.")


def collect(cfg, base, runs, split):
    prerequisites(cfg, base, runs, split)
    baseline = summarize(base, ROOT / cfg["baseline_runs_root"], ROOT / cfg["baseline_feature_root"], split, cfg["seeds"], False)
    sources = dict(baseline["sources_sha256"])

    def add_sources(items):
        for path, sha in items.items():
            path = str(Path(path).resolve())
            if path in sources and sources[path] != sha:
                raise ValueError(f"Runs reference different versions of {path}")
            sources[path] = sha

    controls = {(r["dataset"], r["seed"], r["condition"]): r for r in baseline["per_run"]}
    reports, paired, counters, stability = [], [], defaultdict(Counter), defaultdict(dict)
    table = list(baseline["table"])
    for ds in base["datasets"]:
        inputs = indexed(read_jsonl(prepared(base, ds, split)))
        gold = indexed(read_jsonl(prepared(base, ds, split, "labels")))
        ids = list(inputs)
        for seed in cfg["seeds"]:
            for control in ("text", "image", "joint"):
                folder = ROOT / cfg["baseline_runs_root"] / "probe" / ds / control / f"s{seed}" / "train"
                control_run = load_json(folder / "run.json")
                for phase in ("train", "dev"):
                    label_path = prepared(base, ds, phase, "labels")
                    if control_run[f"{phase}_labels_sha256"] != file_hash(label_path):
                        raise ValueError("Baseline control used different supervision")
                    add_sources({str(label_path): control_run[f"{phase}_labels_sha256"]})
                add_sources({str(folder / k):v for k,v in control_run["files_sha256"].items()})
            outputs = {c: indexed(read_jsonl(controls[(ds, seed, c)]["predictions"])) for c in ("text", "image", "joint")}
            outputs["probmean"] = {i: probability_mean(outputs["text"][i], outputs["image"][i]) for i in ids}
            for condition in CONDITIONS:
                folder = runs / ds / condition / f"s{seed}"
                train = checkpoint(folder / "train", check_sources=False)
                if (train["condition"] != condition or train["dataset"] != ds or train["seed"] != seed
                        or train["config"] != cfg or train["data_config"] != base):
                    raise ValueError(f"Anchor training protocol mismatch: {folder}")
                add_sources(train["sources_sha256"])
                add_sources({str(folder / "train/run.json"): file_hash(folder / "train/run.json")})
                add_sources({str(folder / "train" / k):v for k,v in train["files_sha256"].items()})
                add_sources({str(folder / "train/source" / k):v for k,v in train["source_hashes"].items()})
                if split == "dev":
                    if train["dev_ids"] != ids:
                        raise ValueError("Anchor dev IDs mismatch")
                    pred_path = folder / "train/selected_dev/predictions.jsonl"
                else:
                    test = load_json(folder / "test/run.json")
                    expected = dict(kind="anchor_prediction", dataset=ds, condition=condition, seed=seed,
                                    split="test", status="complete", planned_ids=ids, checkpoint=str((folder / "train").resolve()))
                    if any(test.get(k) != v for k,v in expected.items()):
                        raise ValueError("Anchor test metadata mismatch")
                    expected_ckpt = {k:train["files_sha256"][k] for k in ("model.safetensors", "normalizer.npz", "model_config.json")}
                    if test["checkpoint_artifacts"] != expected_ckpt:
                        raise ValueError("Anchor test refers to a replaced checkpoint")
                    add_sources(test["sources_sha256"])
                    add_sources({str(folder / "test/run.json"):file_hash(folder / "test/run.json")})
                    add_sources({str(folder / "test" / k):v for k,v in test["files_sha256"].items()})
                    pred_path = folder / "test/predictions.jsonl"
                raw = indexed(read_jsonl(pred_path))
                if list(raw) != ids or any(r.get("condition") != condition for r in raw.values()):
                    raise ValueError("Missing/extra/reordered anchor predictions")
                for row in raw.values():
                    validated_probabilities(row)
                outputs[condition] = raw
                report, _ = score(list(inputs.values()), list(gold.values()), list(raw.values()))
                reports.append(dict(dataset=ds, seed=seed, condition=condition, role="joint", metrics=report,
                    predictions=str(pred_path.resolve()), best_epoch=train["best_epoch"], parameters=train["parameters"]))
                if condition.startswith("C-"):
                    for branch in ("text", "image"):
                        branch_rows = []
                        for i in ids:
                            r = raw[i]["internal"][branch]
                            item = dict(id=i, condition=f"{condition}:{branch}", status="ok", class_order=list(LABELS),
                                        prediction=r["prediction"], probabilities=r["probabilities"])
                            validated_probabilities(item); branch_rows.append(item)
                        report, _ = score(list(inputs.values()), list(gold.values()), branch_rows)
                        reports.append(dict(dataset=ds, seed=seed, condition=f"{condition}:{branch}",
                            role="internal_auxiliary_head", metrics=report, predictions=str(pred_path.resolve()), best_epoch=train["best_epoch"]))
            report, _ = score(list(inputs.values()), list(gold.values()), list(outputs["probmean"].values()))
            reports.append(dict(dataset=ds, seed=seed, condition="probmean", role="existing_control", metrics=report))
            for i in ids:
                truth = gold[i]["label"]
                group = disagreement(outputs["text"][i], outputs["image"][i])
                correctness = f"T{int(decision(outputs['text'][i]) == truth)}V{int(decision(outputs['image'][i]) == truth)}"
                comparisons = {}
                for method in CONDITIONS:
                    anchors = ["text", "image", "joint", "probmean"]
                    if method == "C-A10":
                        anchors.append("C-A50")
                    elif method == "F-full":
                        anchors += ["C-A50", "C-A10"]
                    for anchor in anchors:
                        effect = change(outputs[anchor][i], outputs[method][i], truth)
                        name = f"{method}_vs_{anchor}"
                        comparisons[name] = effect
                        for stratum in ("all", f"disagreement:{group}", f"correctness:{correctness}", f"gold:{LABELS[truth]}"):
                            c = counters[(ds, seed, name, stratum)]
                            c["n"] += 1; c[effect["outcome"]] += 1; c["changed"] += effect["changed"]
                        stability[(ds, i, name)][seed] = effect["outcome"]
                internal = {}
                for method in ("C-A50", "C-A10"):
                    a = outputs[method][i]["internal"]
                    t, v = a["text"]["prediction"], a["image"]["prediction"]
                    internal[method] = dict(text_prediction=t, image_prediction=v, agree=t == v,
                        correctness=f"T{int(t == truth)}V{int(v == truth)}", external_to_internal_text_changed=t != decision(outputs["text"][i]),
                        external_to_internal_image_changed=v != decision(outputs["image"][i]))
                paired.append(dict(dataset=ds, seed=seed, id=i, group_id=inputs[i]["group_id"], task_gold=truth,
                    external_disagreement=group, external_correctness=correctness,
                    outputs={k:v[i] for k,v in outputs.items()}, internal_ecml=internal, changes=comparisons))
    for ds in base["datasets"]:
        for name in sorted({r["condition"] for r in reports if r["dataset"] == ds}):
            selected = [r for r in reports if r["dataset"] == ds and r["condition"] == name]
            if {r["seed"] for r in selected} != set(cfg["seeds"]):
                raise ValueError("All three seeds are required")
            agg = mean_std([r["metrics"] for r in selected])
            table.append(dict(dataset=ds, condition=name, method="anchor" if name != "probmean" else "probe", n=selected[0]["metrics"]["n"], runs=3,
                **{f"{k}_{s}":agg[k][s] for k in METRICS for s in ("mean", "std")}))
    counts = []
    for (ds, seed, name, stratum), c in sorted(counters.items()):
        counts.append(dict(dataset=ds, seed=seed, comparison=name, stratum=stratum,
            **{k:c[k] for k in ("n", "gain", "harm", "both_correct", "both_wrong", "changed")}, net=c["gain"]-c["harm"]))
    stable = [dict(dataset=ds, id=i, comparison=name, outcomes=values,
        all_gain=all(v == "gain" for v in values.values()), all_harm=all(v == "harm" for v in values.values()),
        mixed_gain_harm="gain" in values.values() and "harm" in values.values()) for (ds,i,name),values in stability.items()]
    check_hashes(sources)
    return dict(split=split, config=cfg, view=base["view"], seeds=cfg["seeds"], std_ddof=1,
        inference_performed=False, optional_metrics_computed=False, sources_sha256=sources,
        baseline_per_run=baseline["per_run"], per_run=reports, table=table), paired, counts, stable


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/mechanism_anchors.json")
    p.add_argument("--runs-root", default="runs/mechanism_anchors_v1")
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    output = Path(a.output)
    if output.exists():
        p.exit(2, "Choose a new summary directory; existing reports are preserved.\n")
    try:
        cfg, base = protocol(a.config)
        result, paired, counts, stable = collect(cfg, base, Path(a.runs_root).resolve(), a.split)
    except (ValueError, OSError) as exc:
        p.exit(2, f"{exc}\n")
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "summary.json", result)
    write_jsonl(output / "paired_records.jsonl", paired)
    write_jsonl(output / "seed_stability.jsonl", stable)
    for name, rows in (("summary.csv", result["table"]), ("local_effects.csv", counts)):
        with (output / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = [f"# Full ECML/MISA anchors — {a.split}", "", "Three seeds: mean ± sample SD (ddof=1); no ensemble.",
        "Existing matched T/V/J and ProbMean controls included. ECML internal heads are auxiliary heads of the same checkpoint.",
        "No mechanism interventions or optional metrics. Percentages below; JSON/CSV use proportions.", "",
        "| Dataset | Condition | N | Accuracy | Macro-F1 |", "|---|---|---:|---:|---:|"]
    for r in result["table"]:
        lines.append(f"| {r['dataset']} | {r['condition']} | {r['n']} | {100*r['accuracy_mean']:.2f} ± {100*r['accuracy_std']:.2f} | {100*r['macro_f1_mean']:.2f} ± {100*r['macro_f1_std']:.2f} |")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved complete {a.split} anchor/control summary: {output}; no model inference")


if __name__ == "__main__":
    main()
