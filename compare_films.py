"""Paired film-cluster bootstrap and leave-one-film-out analysis on C1."""
import argparse
import json
from pathlib import Path

import numpy as np

from release_data import LABELS, read_jsonl, records


def by_film(path, gold, film_ids, films):
    rows = read_jsonl(path)
    if len(rows) != len(gold) or {r["id"] for r in rows} != gold.keys():
        raise ValueError(f"{path} must contain exactly one prediction per query")
    for name in ("model", "condition", "strict_json", "dv"):
        if len({r.get(name) for r in rows}) != 1:
            raise ValueError(f"{path} mixes values of {name}")
    matrices = np.zeros((len(films), 3, 4), dtype=int)
    for row in rows:
        qid = row["id"]
        label = row["prediction"]
        col = LABELS.index(label) if label is not None and row.get("status", "ok") == "ok" else 3
        matrices[films.index(film_ids[qid]), gold[qid], col] += 1
    return matrices


def macro_f1(matrix):
    tp = np.diagonal(matrix[..., :3], axis1=-2, axis2=-1)
    denominator = matrix.sum(axis=-1) + matrix[..., :3].sum(axis=-2)
    return np.divide(2 * tp, denominator, out=np.zeros(tp.shape), where=denominator != 0).mean(axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path, help="Subtracted from the first condition")
    args = parser.parse_args()
    gold = {r["id"]: r["label"] for r in records("labels/C1_all227.jsonl")}
    film_ids = {r["id"]: r["film_id"] for r in records("queries.jsonl")}
    films = sorted(set(film_ids.values()))
    left, right = [by_film(path, gold, film_ids, films) for path in (args.first, args.second)]
    samples = np.random.default_rng(42).integers(len(films), size=(10000, len(films)))
    draws = np.stack([(samples == i).sum(axis=1) for i in range(len(films))], axis=1)
    def metrics(matrices):
        full = matrices.sum(axis=0)
        return macro_f1(full), macro_f1(np.einsum("bf,fij->bij", draws, matrices)), macro_f1(full - matrices)
    a, boot_a, loo_a = metrics(left)
    b, boot_b, loo_b = metrics(right)
    print(json.dumps({"macro_f1_difference": a - b,
                      "film_bootstrap_ci95": np.percentile(boot_a - boot_b, [2.5, 97.5]).tolist(),
                      "leave_one_film_out": dict(zip(films, loo_a - loo_b))}, indent=2))


if __name__ == "__main__":
    main()

