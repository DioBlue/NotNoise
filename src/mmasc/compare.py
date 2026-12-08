"""Align all independent outputs for observation; do not preassign scientific patterns."""
import argparse
from collections import Counter
from pathlib import Path

from .common import indexed, read_jsonl, save_json, write_jsonl


def align(inputs, outputs, labels=None):
    source = indexed(inputs)
    gold = indexed(labels) if labels is not None else None
    if gold is not None and set(gold) != set(source):
        raise ValueError("Gold/input IDs disagree")
    mapped = {name: indexed(rows) for name, rows in outputs.items()}
    for name, data in mapped.items():
        if set(data) - set(source):
            raise ValueError(f"Unplanned IDs in {name}")
    rows = []
    for id_, original in source.items():
        row = dict(original)
        row["outputs"] = {name: data.get(id_, {"status": "missing", "prediction": None}) for name, data in mapped.items()}
        if gold is not None:
            row["task_gold"] = gold[id_]["label"]
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True)
    p.add_argument("--labels")
    p.add_argument("--prediction", action="append", required=True, help="name=path; repeat for each condition")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Choose a new comparison output path")
    pairs = [s.split("=", 1) for s in args.prediction]
    if len({x[0] for x in pairs}) != len(pairs):
        raise ValueError("Duplicate comparison names")
    outputs = {name: read_jsonl(path) for name, path in pairs}
    rows = align(read_jsonl(args.inputs), outputs, read_jsonl(args.labels) if args.labels else None)
    write_jsonl(args.output, rows)
    counts = {name: dict(Counter(f"{r['outputs'][name].get('status')}:{r['outputs'][name].get('prediction')}" for r in rows)) for name in outputs}
    save_json(args.output + ".summary.json", {"n": len(rows), "counts": counts,
        "note": "All planned rows retained. Raw output descriptions are model observations, not independent human annotations."})


if __name__ == "__main__":
    main()
