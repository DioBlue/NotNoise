"""ID-aligned evaluation with every planned row in the denominator."""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .common import LABELS, indexed, read_jsonl, save_json, write_jsonl


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if len(y) == 0 or len(y) != len(pred) or not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Invalid gold labels or empty/misaligned arrays")
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1, 2], zero_division=0)
    return {"n": len(y), "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1.mean()), "balanced_error": float(1 - recall.mean()),
            "coverage": float(np.isin(pred, [0, 1, 2]).mean()),
            "class_order": list(LABELS), "per_class": {
                name: {"precision": float(precision[i]), "recall": float(recall[i]),
                       "f1": float(f1[i]), "support": int(support[i])} for i, name in enumerate(LABELS)}}


def score(inputs, labels, predictions):
    inputs, labels, predictions = indexed(inputs), indexed(labels), indexed(predictions)
    if set(inputs) != set(labels):
        raise ValueError("Gold IDs must exactly equal planned input IDs")
    if set(predictions) - set(inputs):
        raise ValueError("Predictions contain unplanned IDs")
    y, guesses, joined = [], [], []
    for id_, row in inputs.items():
        out = predictions.get(id_, {"status": "missing"})
        guess = out.get("prediction")
        status = out.get("status", "invalid")
        if status == "ok" and (type(guess) is not int or guess not in (0, 1, 2)):
            status = "invalid_prediction"
        if out.get("status") != "ok" or type(guess) is not int or guess not in (0, 1, 2):
            guess = -1
        gold = labels[id_]["label"]
        y.append(gold)
        guesses.append(guess)
        joined.append({"id": id_, "group_id": row.get("group_id"), "gold": gold,
                       "prediction": guess, "status": status,
                       "correct": guess == gold})
    result = metrics(y, guesses)
    result["status_counts"] = dict(Counter(r["status"] for r in joined))
    result["n_received"] = len(predictions)
    result["note"] = "All planned IDs counted; invalid/abstain/missing are incorrect. Task gold, not independent visual gold."
    return result, joined


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result, joined = score(read_jsonl(args.inputs), read_jsonl(args.labels), read_jsonl(args.predictions))
    save_json(args.output, result)
    write_jsonl(args.output + ".rows.jsonl", joined)
    print(result)


if __name__ == "__main__":
    main()
