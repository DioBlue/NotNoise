"""Score one prediction per query across label tracks, subsets and weighting schemes."""
import argparse
import json
from collections import Counter
from pathlib import Path

from release_data import LABELS, read_jsonl, records

TRACKS = {"C1": "C1_all227", "H1_completed": "H1_completed_all227",
          "C1_214": "strict214/C1", "A0_214": "strict214/A0", "H1_raw_214": "strict214/H1_raw"}


def summarize(gold, entries, predictions, weight_by):
    counts = Counter(row[weight_by] for row in entries)
    confusion = [[0.0] * 4 for _ in LABELS]
    failures = 0
    for row in entries:
        qid = row["id"]
        record = predictions[qid]
        label = record["prediction"]
        if label is not None and label not in LABELS:
            raise ValueError(f"Unknown prediction for {qid}: {label!r}")
        if record.get("status", "ok") != "ok" or label is None:
            col = 3
            failures += 1
        else:
            col = LABELS.index(label)
        confusion[gold[qid]][col] += 1 / counts[row[weight_by]]
    f1 = []
    for i in range(3):
        denominator = sum(confusion[i]) + sum(r[i] for r in confusion)
        f1.append(2 * confusion[i][i] / denominator if denominator else 0.0)
    return {"queries": len(entries), "failures": failures,
            "accuracy": sum(confusion[i][i] for i in range(3)) / sum(map(sum, confusion)),
            "macro_f1": sum(f1) / 3, "confusion": confusion}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--track", choices=TRACKS, default="C1")
    parser.add_argument("--subset", choices=["all", "zero_overlap", "background_only"], default="all")
    parser.add_argument("--weight", choices=["query", "image", "film"], default="query")
    args = parser.parse_args()
    queries = records("queries.jsonl")
    gold = {r["id"]: r["label"] for r in records("labels/" + TRACKS[args.track] + ".jsonl")}
    regions = {r["query_id"]: r for r in records("regions.jsonl")}
    entries = [q for q in queries if q["id"] in gold and
               (args.subset == "all" or regions[q["id"]][args.subset])]
    rows = read_jsonl(args.predictions)
    predictions = {r["id"]: r for r in rows}
    known = {q["id"] for q in queries}
    if len(rows) != len(predictions) or predictions.keys() - known:
        parser.error("Prediction IDs must be unique and belong to queries.jsonl")
    for identity in ("condition", "model", "dv", "strict_json"):
        if len({r.get(identity) for r in rows}) > 1:
            parser.error("Input contains multiple values of " + identity)
    missing = {r["id"] for r in entries} - predictions.keys()
    if missing:
        parser.error(f"Missing {len(missing)} predictions in the selected evaluation pool")
    weight_by = {"query":"id", "image":"image_sha256", "film":"film_id"}[args.weight]
    print(json.dumps(dict(track=args.track, subset=args.subset, weight=args.weight,
                          **summarize(gold, entries, predictions, weight_by)), indent=2))


if __name__ == "__main__":
    main()

