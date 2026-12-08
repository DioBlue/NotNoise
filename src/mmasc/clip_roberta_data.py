"""Input allowlists, audited frozen CLIP cache, and RoBERTa templates."""
from __future__ import annotations

import time
import numpy as np
import torch
from PIL import Image, ImageOps

from .common import (ROOT, digest, environment, file_hash, finish_run, indexed,
                     load_json, prepared, read_jsonl, save_json, start_run, write_jsonl)
from .training_run import output_lock


def code_identity():
    names = ("clip_roberta.py", "clip_roberta_data.py", "clip_roberta_model.py",
             "common.py", "evaluate.py", "training_run.py")
    return {n: file_hash(ROOT / "src/mmasc" / n) for n in names}


def asset_identity(c, base):
    # Full hashes, rather than file names or unverified timestamps. Existing
    # model inventory is left untouched; tokenizer assets live separately.
    paths = [ROOT / base["models"][n] for n in ("text", "vision")]
    paths.append(ROOT / c["tokenizer_path"])
    result = {}
    for folder in paths:
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing asset directory: {folder}")
        for p in sorted(folder.iterdir()):
            if p.is_file():
                result[str(p.relative_to(ROOT))] = file_hash(p)
    return result


def load_rows(base, dataset, split):
    rows = read_jsonl(prepared(base, dataset, split))
    if not rows:
        raise ValueError("Empty inputs")
    indexed(rows)
    if any(r["dataset"] != dataset or r["split"] != split or not r["target"].strip() for r in rows):
        raise ValueError("Invalid input manifest")
    return rows


def labels_for(base, dataset, split, ids):
    p = prepared(base, dataset, split, "labels")
    rows = indexed(read_jsonl(p))
    if set(rows) != set(ids) or any(type(r["label"]) is not int or r["label"] not in (0, 1, 2) for r in rows.values()):
        raise ValueError("Label IDs/classes differ from inputs")
    return np.array([rows[i]["label"] for i in ids]), {str(p): file_hash(p)}


def check_disjoint(parts):
    # Shared text/image across aspects is allowed *within* a split.
    keys = {name: {"id": {r["id"] for r in rows},
                   "group": {r["group_id"] for r in rows},
                   "text": {r["text"].strip().lower() for r in rows},
                   "image": {r["image_sha256"] for r in rows}}
            for name, rows in parts.items()}
    for a in keys:
        for b in keys:
            if a >= b:
                continue
            for k in keys[a]:
                overlap = keys[a][k] & keys[b][k]
                if overlap:
                    raise ValueError(f"Split overlap {a}/{b} {k}: {len(overlap)}")


def payload(row, condition):
    # Neither task labels nor aspect are sent to CLIP. The query enters later.
    if condition == "T":
        return {"text": row["text"]}
    if condition == "V":
        return {"image_path": row["image_path"], "image_sha256": row["image_sha256"]}
    raise ValueError(condition)


def extract(c, base, rows, condition, device):
    from transformers import AutoImageProcessor, CLIPTokenizerFast, CLIPModel
    model, info = CLIPModel.from_pretrained(
        ROOT / base["models"]["vision"], local_files_only=True,
        attn_implementation="eager", output_loading_info=True)
    if info["missing_keys"] or info.get("mismatched_keys"):
        raise ValueError(f"Incomplete CLIP towers: {info}")
    if model.config.projection_dim != 512:
        raise ValueError("v1 expects the 512-dimensional CLIP-B/32 projection")
    model.requires_grad_(False).to(device).eval()
    if condition == "T":
        processor = CLIPTokenizerFast.from_pretrained(ROOT / c["tokenizer_path"], local_files_only=True)
        if len(processor) != model.config.text_config.vocab_size or processor.eos_token_id != 49407:
            raise ValueError("CLIP tokenizer does not match the local checkpoint")
    else:
        processor = AutoImageProcessor.from_pretrained(ROOT / base["models"]["vision"],
                                                       local_files_only=True, use_fast=False)
    payloads = [payload(r, condition) for r in rows]
    unique = {digest(p): p for p in payloads}
    keys, vectors, traces = list(unique), {}, {}
    start_time = time.perf_counter()
    for start in range(0, len(keys), c["feature_batch_size"]):
        batch_keys = keys[start:start + c["feature_batch_size"]]
        batch = [unique[k] for k in batch_keys]
        if condition == "T":
            full = processor([p["text"] for p in batch], truncation=False)["input_ids"]
            tokens = processor([p["text"] for p in batch], padding="max_length", truncation=True,
                               max_length=c["clip_length"], return_tensors="pt")
            with torch.no_grad():
                features = model.get_text_features(**tokens.to(device))
            bt = [dict(input_token_ids=tokens["input_ids"][j].tolist(), original_tokens=len(f),
                       truncated=len(f) > c["clip_length"]) for j, f in enumerate(full)]
        else:
            images = []
            for p in batch:
                path = ROOT / p["image_path"]
                if file_hash(path) != p["image_sha256"]:
                    raise ValueError(f"Image hash mismatch: {path}")
                with Image.open(path) as im:
                    images.append(ImageOps.exif_transpose(im).convert("RGB").copy())
            pixels = processor(images=images, return_tensors="pt")["pixel_values"]
            with torch.no_grad():
                features = model.get_image_features(pixel_values=pixels.to(device))
            from .clip_roberta_model import tensor_state_hash
            bt = [dict(pixel_sha256=tensor_state_hash({"pixels": p}), original_size=list(im.size),
                       processed_shape=list(p.shape), exif_transpose=True)
                  for p, im in zip(pixels, images)]
        if not torch.isfinite(features).all() or (features.norm(dim=-1) <= 1e-12).any():
            raise ValueError("Nonfinite or zero CLIP embedding")
        features = torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()
        for k, x, tr in zip(batch_keys, features, bt):
            vectors[k], traces[k] = x, tr
        print(f"CLIP {condition}: {min(start + len(batch), len(keys))}/{len(keys)} unique", flush=True)
    ordered = [digest(p) for p in payloads]
    records = [dict(id=r["id"], condition=condition, visible_input=p, visible_input_hash=k,
                    status="ok", **traces[k]) for r, p, k in zip(rows, payloads, ordered)]
    return np.stack([vectors[k] for k in ordered]), records, dict(
        unique_inputs=len(unique), seconds=time.perf_counter() - start_time,
        truncated=sum(r.get("truncated", False) for r in records))


def cache_path(c, dataset, split, condition):
    return ROOT / c["cache_root"] / dataset / condition / split


def cache_identity(c, base, dataset, split, condition, device, assets):
    return dict(kind="clip_roberta_features_v1", dataset=dataset, split=split, condition=condition,
                manifest_sha256=file_hash(prepared(base, dataset, split)), assets=assets,
                code=code_identity(), environment=environment(), device=str(device),
                feature_batch_size=c["feature_batch_size"], clip_length=c["clip_length"],
                normalization="l2", precision="float32", exif_transpose=True)


def verify_files(folder, meta):
    if meta.get("status") != "complete":
        raise ValueError(f"Incomplete artifact; use a new version directory: {folder}")
    for name, sha in meta["files"].items():
        if file_hash(folder / name) != sha:
            raise ValueError(f"Artifact hash mismatch: {folder / name}")


def ensure_cache(c, base, dataset, split, condition, device, assets):
    folder = cache_path(c, dataset, split, condition)
    identity = cache_identity(c, base, dataset, split, condition, device, assets)
    with output_lock(folder):
        if folder.exists():
            meta = load_json(folder / "run.json")
            verify_files(folder, meta)
            if meta["identity"] != identity:
                raise ValueError(f"Cache contract changed; choose a new cache_root: {folder}")
            return
        rows = load_rows(base, dataset, split)
        meta = start_run(folder, dict(identity=identity))
        try:
            x, records, stats = extract(c, base, rows, condition, device)
            np.savez_compressed(folder / "features.npz", features=x, ids=np.array([r["id"] for r in rows]))
            write_jsonl(folder / "records.jsonl", records)
            finish_run(folder, meta, files={n: file_hash(folder / n) for n in ("features.npz", "records.jsonl")}, **stats)
        except BaseException as exc:
            save_json(folder / "failure.json", dict(error=repr(exc)))
            raise


class Bank:
    def __init__(self, c, base, dataset, split, condition, device, assets):
        self.rows = load_rows(base, dataset, split)
        self.ids = [r["id"] for r in self.rows]
        self.condition, self.features = condition, None
        p = prepared(base, dataset, split)
        self.sources = {str(p): file_hash(p)}
        if condition != "N":
            folder = cache_path(c, dataset, split, condition)
            meta = load_json(folder / "run.json")
            verify_files(folder, meta)
            if meta["identity"] != cache_identity(c, base, dataset, split, condition, device, assets):
                raise ValueError("Cache identity mismatch")
            with np.load(folder / "features.npz", allow_pickle=False) as saved:
                if saved["ids"].tolist() != self.ids:
                    raise ValueError("Cached IDs differ from input manifest")
                self.features = saved["features"].copy()
            if self.features.shape != (len(self.ids), 512) or not np.isfinite(self.features).all():
                raise ValueError("Bad CLIP feature shape/values")
            if not np.allclose(np.linalg.norm(self.features, axis=1), 1, atol=2e-5):
                raise ValueError("CLIP features must be L2 normalized")
            self.sources.update({str(folder / n): file_hash(folder / n) for n in ("run.json", "features.npz", "records.jsonl")})

    def __len__(self):
        return len(self.ids)


class Collator:
    def __init__(self, c, tokenizer):
        self.c, self.tokenizer = c, tokenizer

    def __call__(self, bank, indices, device):
        tok, c = self.tokenizer, self.c
        rows = [bank.rows[int(i)] for i in indices]
        aspects = tok([r["target"] for r in rows], add_special_tokens=False)["input_ids"]
        if any(not a or len(a) > c["aspect_length"] for a in aspects):
            raise ValueError("Aspect empty/over budget; never silently truncate query")
        if bank.condition == "N":
            batch = tok([r["target"] for r in rows], [r["text"] for r in rows],
                        padding=True, truncation="only_second", max_length=c["native_length"], return_tensors="pt")
            return {k: v.to(device) for k, v in batch.items() if k in ("input_ids", "attention_mask")}
        sequences = [[tok.bos_token_id] + a + [tok.eos_token_id, tok.eos_token_id]
                     + [tok.unk_token_id] * c["prefix_tokens"] + [tok.eos_token_id] for a in aspects]
        width = max(map(len, sequences))
        ids = torch.full((len(rows), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, seq in enumerate(sequences):
            ids[j, :len(seq)] = torch.tensor(seq); mask[j, :len(seq)] = 1
        return dict(input_ids=ids.to(device), attention_mask=mask.to(device),
                    features=torch.as_tensor(bank.features[np.asarray(indices)], device=device))


def roberta_tokenizer(base):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ROOT / base["models"]["text"], local_files_only=True, use_fast=True)
