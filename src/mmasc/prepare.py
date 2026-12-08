"""Audit originals; build label-separated manifests without model inference."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .common import ROOT, config, digest, file_hash, save_json, write_jsonl


def parse_tsv(path, dataset, split):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader)
        # Released test files omit Label in the header, while every data row
        # still has five columns. TXT cross-check below validates the mapping.
        legacy_test_header = split == "test" and header == ["index", "#1 ImageID", "#2 String", "#2 String"]
        if not legacy_test_header and (len(header) != 5 or header[0] != "index"):
            raise ValueError(f"Unexpected header: {path}")
        for line, cells in enumerate(reader, 2):
            if len(cells) != 5:
                raise ValueError(f"{path}:{line}: expected 5 columns")
            source_id, label, image, masked, target = cells
            if label not in ("0", "1", "2") or not target.strip() or masked.count("$T$") != 1:
                raise ValueError(f"{path}:{line}: invalid label, target or placeholder")
            if Path(image).name != image or "/" in image or "\\" in image:
                raise ValueError("Unsafe image basename")
            text = masked.replace("$T$", target)
            start = masked.index("$T$")
            rows.append(dict(id=f"{dataset}:{split}:{source_id}", dataset=dataset, split=split,
                             original_index=source_id, source_line=line, masked_text=masked,
                             text=text, target=target, target_span=[start, start + len(target)],
                             image_id=image, label=int(label)))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated source IDs")
    return rows


def check_txt(path, rows):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 4 * len(rows):
        raise ValueError(f"TXT/TSV row count mismatch: {path}")
    whitespace_differences = 0
    for i, row in enumerate(rows):
        text, target, label, image = lines[i * 4:i * 4 + 4]
        if label not in ("-1", "0", "1"):
            raise ValueError(f"Invalid TXT label: {path}, record {i}")
        if (text.strip(), target.strip(), int(label) + 1, image.strip()) != (row["masked_text"].strip(), row["target"].strip(), row["label"], row["image_id"]):
            raise ValueError(f"TXT/TSV disagree: {path}, record {i}")
        whitespace_differences += (text, target, image) != (row["masked_text"], row["target"], row["image_id"])
    return whitespace_differences


def assign_groups(rows):
    """Connected components by normalized restored tweet OR exact image bytes."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        keys = [("text", digest(" ".join(row["text"].split()).casefold()))]
        if row.get("image_sha256"):
            keys.append(("image", row["image_sha256"]))
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            seen[key] = i
    members = defaultdict(list)
    for i, row in enumerate(rows):
        members[find(i)].append(row)
    for group in members.values():
        group_id = digest(sorted(r["id"] for r in group))[:20]
        for row in group:
            row["group_id"] = group_id
    return list(members.values())


def clean_rows(groups):
    priority = {"train": 0, "dev": 1, "test": 2}
    kept, removed = [], []
    for group in groups:
        highest = max(priority[r["split"]] for r in group)
        for row in group:
            if priority[row["split"]] == highest:
                kept.append(row)
            else:
                removed.append({"id": row["id"], "group_id": row["group_id"],
                                "reason": "overlap_with_later_official_split"})
    return kept, removed


def pilot_rows(rows, budget, seed):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["group_id"]].append(r)
    ordered = sorted(grouped, key=lambda g: digest([seed, g]))
    selected = []
    for g in ordered:
        if len(selected) >= budget:
            break
        selected.extend(grouped[g])
    return selected


def prepare(cfg):
    from PIL import Image
    root = ROOT / cfg["data_root"]
    out = ROOT / cfg["prepared_root"]
    if out.exists():
        raise FileExistsError(f"Manifest already exists: {out}. Use a new prepared_root for a new version.")
    all_rows, source_hashes, image_info, format_differences, headers = [], {}, {}, {}, {}
    for ds in cfg["datasets"]:
        for split in ("train", "dev", "test"):
            tsv, txt = root / ds / f"{split}.tsv", root / ds / f"{split}.txt"
            rows = parse_tsv(tsv, ds, split)
            headers[f"{ds}/{split}"] = tsv.read_text(encoding="utf-8-sig").splitlines()[0]
            format_differences[f"{ds}/{split}"] = check_txt(txt, rows)
            source_hashes[str(tsv.relative_to(ROOT))] = file_hash(tsv)
            source_hashes[str(txt.relative_to(ROOT))] = file_hash(txt)
            for row in rows:
                path = root / f"{ds}_images" / row["image_id"]
                key = str(path)
                if key not in image_info:
                    info = {"image_path": str(path.relative_to(ROOT)).replace("\\", "/")}
                    try:
                        info["image_sha256"] = file_hash(path)
                        with Image.open(path) as im:
                            info.update(image_size=list(im.size), image_mode=im.mode)
                            im.load()
                        info["image_status"] = "ok"
                    except (OSError, ValueError) as exc:
                        info.update(image_status="error", image_error=str(exc))
                    image_info[key] = info
                row.update(image_info[key])
            all_rows.extend(rows)
    report = {"config": cfg, "source_hashes": source_hashes, "datasets": {},
              "txt_tsv_edge_whitespace_differences": format_differences,
              "original_tsv_headers": headers,
              "image_files_checked": len(image_info), "missing_or_corrupt": [v for v in image_info.values() if v["image_status"] != "ok"]}
    for ds in cfg["datasets"]:
        rows = [r for r in all_rows if r["dataset"] == ds]
        groups = assign_groups(rows)
        clean, removed = clean_rows(groups)
        ds_report = {"cross_split_groups": [{"group_id": g[0]["group_id"], "ids": [r["id"] for r in g]} for g in groups if len({r["split"] for r in g}) > 1], "removed_from_clean_view": removed, "views": {}}
        for view, chosen in (("official", rows), ("group_clean", clean)):
            ds_report["views"][view] = {}
            for split in ("train", "dev", "test", "pilot"):
                part = sorted([r for r in chosen if r["split"] == ("dev" if split == "pilot" else split)], key=lambda r: r["id"])
                if split == "pilot":
                    part = pilot_rows(part, cfg["pilot_records"], cfg["seed"])
                labels = [{"id": r["id"], "label": r["label"], "label_source": "TomBERT_MASC_task"} for r in part]
                inputs = [{k: v for k, v in r.items() if k != "label"} for r in part]
                dest = out / view / ds
                write_jsonl(dest / f"{split}.inputs.jsonl", inputs)
                write_jsonl(dest / f"{split}.labels.jsonl", labels)
                ds_report["views"][view][split] = {"records": len(part), "groups": len({r["group_id"] for r in part}), "labels": dict(Counter(r["label"] for r in part))}
        report["datasets"][ds] = ds_report
    report["manifest_files"] = {str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*.jsonl"))}
    # Cross-dataset duplicates are reported; datasets are trained separately.
    image_sets = {ds: {r.get("image_sha256") for r in all_rows if r["dataset"] == ds} - {None} for ds in cfg["datasets"]}
    if len(image_sets) == 2:
        a, b = image_sets.values()
        report["cross_dataset_identical_images"] = len(a & b)
    save_json(out / "audit.json", report)
    save_json(ROOT / "reports/data_audit.json", report)
    print({ds: x["views"] for ds, x in report["datasets"].items()})
    print("No model inference or training performed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/round1.json")
    args = p.parse_args()
    prepare(config(args.config))


if __name__ == "__main__":
    main()
