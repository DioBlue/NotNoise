"""Read-only paired joint effects from validated predictions, with every planned ID."""
from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict

import numpy as np

from .common import LABELS, file_hash, indexed, prepared, read_jsonl, save_json, write_jsonl
from .evaluate import score


def decision(row):
    p = row.get("prediction")
    return p if row.get("status") == "ok" and type(p) is int and 0 <= p < 3 else -1


def validated_probabilities(record):
    p = np.asarray(record.get("probabilities"), dtype=np.float64)
    if (record.get("class_order") != list(LABELS) or decision(record) < 0 or p.shape != (3,)
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.isclose(p.sum(), 1, atol=1e-6, rtol=0) or int(p.argmax()) != decision(record)):
        raise ValueError("Invalid/mismatched encoder probabilities")
    return p


def probability_mean(text, image):
    arrays = [validated_probabilities(record) for record in (text, image)]
    if text["id"] != image["id"]:
        raise ValueError("Probability mean IDs differ")
    p = (arrays[0] + arrays[1]) / 2
    return dict(id=text["id"], condition="probmean", status="ok", prediction=int(p.argmax()),
                probabilities=p.tolist(), class_order=list(LABELS), derived=True,
                rule="equal arithmetic mean of matched T/V probabilities; no labels; ties first class")


def change(anchor, joint, gold):
    a, j = decision(anchor), decision(joint)
    gain, harm = a != gold and j == gold, a == gold and j != gold
    state = "gain" if gain else "harm" if harm else "both_correct" if a == gold else "both_wrong"
    result = dict(anchor_prediction=a, joint_prediction=j, anchor_valid=a >= 0, joint_valid=j >= 0,
                  outcome=state, changed=a != j, net=int(gain) - int(harm))
    if anchor.get("probabilities") is not None and joint.get("probabilities") is not None:
        # Clipping is only a stated diagnostic NLL convention, never a decision rule.
        ap, jp = validated_probabilities(anchor)[gold], validated_probabilities(joint)[gold]
        result.update(delta_gold_probability=jp - ap,
                      delta_nll=-math.log(max(jp, 1e-12)) + math.log(max(ap, 1e-12)))
    return result


def disagreement(text, image):
    t, v = decision(text), decision(image)
    if min(t, v) < 0:
        return "invalid"
    if t == v:
        return "agree"
    return "neutral_vs_valenced" if 1 in (t, v) else "negative_vs_positive"


def build_effects(cfg, summary):
    if cfg.get("qwen_protocol") != "masc3" or cfg.get("conditions") != ["text", "image", "joint"]:
        raise ValueError("Local joint effects require the matched joint baseline configuration")
    sources = summary["sources_sha256"]
    if any(file_hash(path) != sha for path, sha in sources.items()):
        raise ValueError("Summary source changed before local comparison")
    records, counters, stability, mean_metrics = [], defaultdict(Counter), defaultdict(dict), []
    groups = defaultdict(dict)
    for run in summary["per_run"]:
        groups[(run["dataset"], run["method"], run["seed"])][run["condition"]] = run
    for (dataset, method, seed), runs in groups.items():
        if set(runs) != {"text", "image", "joint"}:
            raise ValueError("Local comparison needs all three matched conditions")
        inputs = indexed(read_jsonl(prepared(cfg, dataset, summary["split"])))
        labels = indexed(read_jsonl(prepared(cfg, dataset, summary["split"], "labels")))
        outputs = {c: indexed(read_jsonl(r["predictions"])) for c, r in runs.items()}
        if any(set(o) != set(inputs) for o in outputs.values()) or set(labels) != set(inputs):
            raise ValueError("Local comparison ID mismatch")
        means = []
        for id_, source in inputs.items():
            raw = {c: outputs[c][id_] for c in runs}
            if method == "probe":
                raw["probmean"] = probability_mean(raw["text"], raw["image"])
                means.append(raw["probmean"])
            gold = labels[id_]["label"]
            pair = disagreement(raw["text"], raw["image"])
            correct = f"T{int(decision(raw['text']) == gold)}V{int(decision(raw['image']) == gold)}"
            changes = {a: change(raw[a], raw["joint"], gold) for a in raw if a != "joint"}
            records.append(dict(dataset=dataset, method=method, seed=seed, id=id_, input=source,
                task_gold=gold, disagreement=pair, independent_correctness=correct,
                outputs=raw, changes=changes, source_predictions={c: r["predictions"] for c, r in runs.items()}))
            for anchor, effect in changes.items():
                for stratum in ("all", f"disagreement:{pair}", f"correctness:{correct}", f"gold:{LABELS[gold]}"):
                    counts = counters[(dataset, method, seed, anchor, stratum)]
                    counts["n"] += 1
                    counts[effect["outcome"]] += 1
                    counts["changed"] += effect["changed"]
                    counts["anchor_invalid"] += not effect["anchor_valid"]
                    counts["joint_invalid"] += not effect["joint_valid"]
                if method == "probe":
                    stability[(dataset, id_, anchor)][seed] = effect["outcome"]
        if means:
            metrics, _ = score(list(inputs.values()), list(labels.values()), means)
            mean_metrics.append(dict(dataset=dataset, method="probe_probmean", seed=seed, metrics=metrics))
    counts = []
    for (dataset, method, seed, anchor, stratum), c in counters.items():
        row = dict(dataset=dataset, method=method, seed=seed, anchor=anchor, stratum=stratum,
            **{key: c[key] for key in ("n", "gain", "harm", "both_correct", "both_wrong", "changed", "anchor_invalid", "joint_invalid")})
        row.update(net=row["gain"] - row["harm"], gain_rate=row["gain"] / row["n"], harm_rate=row["harm"] / row["n"],
                   net_accuracy_change=(row["gain"] - row["harm"]) / row["n"])
        counts.append(row)
    stable = []
    for (dataset, id_, anchor), outcomes in stability.items():
        if set(outcomes) != set(summary["seeds"]):
            raise ValueError("Seed stability needs all three seeds")
        values = list(outcomes.values())
        stable.append(dict(dataset=dataset, id=id_, anchor=anchor, outcomes=outcomes,
                           all_gain=all(v == "gain" for v in values), all_harm=all(v == "harm" for v in values),
                           mixed_gain_harm="gain" in values and "harm" in values))
    from .summarize import METRICS, mean_std
    for dataset in cfg["datasets"]:
        metrics = [r["metrics"] for r in mean_metrics if r["dataset"] == dataset]
        agg = mean_std(metrics)
        summary["table"].append(dict(dataset=dataset, condition="probmean", method="probe", n=metrics[0]["n"],
            runs=len(metrics), **{f"{k}_{s}": agg[k][s] for k in METRICS for s in ("mean", "std")}))
    if any(file_hash(path) != sha for path, sha in sources.items()):
        raise ValueError("Source changed during local comparison")
    return dict(records=records, counts=counts, stability=stable, probability_mean_metrics=mean_metrics,
                sources_sha256=sources)


def write_effects(output, effects):
    write_jsonl(output / "paired_records.jsonl", effects["records"])
    write_jsonl(output / "seed_stability.jsonl", effects["stability"])
    save_json(output / "local_effects.json", {k: v for k, v in effects.items() if k not in ("records", "stability")})
    with (output / "local_effects.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(effects["counts"][0]))
        writer.writeheader()
        writer.writerows(effects["counts"])
