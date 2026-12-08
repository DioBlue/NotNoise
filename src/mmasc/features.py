"""Frozen, label-blind feature extraction with content deduplication."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .common import (ROOT, CONDITIONS, config, digest, environment, file_hash, finish_run,
                     load_json, model_identity, prepared, read_jsonl, resolve_device,
                     seed_everything, start_run, visible, write_jsonl)


def load_text(cfg, device):
    from transformers import AutoTokenizer, RobertaModel
    path = ROOT / cfg["models"]["text"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    model, info = RobertaModel.from_pretrained(path, local_files_only=True,
        add_pooling_layer=False, output_loading_info=True)
    if info["missing_keys"] or info.get("mismatched_keys"):
        raise ValueError(f"Incomplete text encoder: {info}")
    return tokenizer, model.to(device).eval()


def encode_texts(tokenizer, model, pairs, max_length, device, batch_size):
    import torch
    vectors, traces = [], []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        first = [p[0] for p in batch]
        second = None if batch[0][1] is None else [p[1] for p in batch]
        full = tokenizer(first, text_pair=second, truncation=False)
        if any(len(tokenizer(q, add_special_tokens=True)["input_ids"]) >= max_length - 3 for q in first):
            raise ValueError("Target exceeds token budget; increase max_text_length explicitly")
        encoded = tokenizer(first, text_pair=second, padding=True, max_length=max_length,
            truncation="only_second" if second is not None else True,
            return_special_tokens_mask=True, return_tensors="pt")
        special = encoded.pop("special_tokens_mask").to(device)
        encoded = encoded.to(device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"] * (1 - special)
            if (mask.sum(1) == 0).any():
                raise ValueError("Empty non-special token sequence")
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        vectors.append(pooled.float().cpu().numpy())
        for i, original in enumerate(full["input_ids"]):
            n = int(encoded["attention_mask"][i].sum())
            traces.append({"input_token_ids": encoded["input_ids"][i, :n].tolist(),
                           "original_tokens": len(original), "truncated": len(original) > n})
    return np.concatenate(vectors), traces


def extract(cfg, rows, condition, device, batch_size=32):
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoImageProcessor, CLIPVisionModelWithProjection
    payloads = [visible(r, condition) for r in rows]
    pairs = [(p["target"], p.get("text")) for p in payloads]
    unique_pairs = list(dict.fromkeys(pairs))
    tokenizer, text_model = load_text(cfg, device)
    text_vectors, text_traces = encode_texts(tokenizer, text_model, unique_pairs,
        cfg["max_text_length"], device, batch_size)
    text_lookup = {p: i for i, p in enumerate(unique_pairs)}
    indices = [text_lookup[p] for p in pairs]
    features = text_vectors[indices]
    traces = [dict(text_traces[i]) for i in indices]
    del text_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if condition == "image":
        folder = ROOT / cfg["models"]["vision"]
        processor = AutoImageProcessor.from_pretrained(folder, local_files_only=True, use_fast=False)
        model, info = CLIPVisionModelWithProjection.from_pretrained(folder, local_files_only=True, output_loading_info=True)
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise ValueError(f"Incomplete visual encoder: {info}")
        model.to(device).eval()
        images = {p["image_sha256"]: p["image_path"] for p in payloads}
        keys = list(images)
        visual, pixel_hashes = {}, {}
        from .observe import tensor_hash
        for start in range(0, len(keys), batch_size):
            batch = keys[start:start + batch_size]
            pixels = []
            for key in batch:
                path = ROOT / images[key]
                if file_hash(path) != key:
                    raise ValueError(f"Image changed: {path}")
                with Image.open(path) as im:
                    pixels.append(ImageOps.exif_transpose(im).convert("RGB").copy())
            values = processor(images=pixels, return_tensors="pt")["pixel_values"]
            with torch.inference_mode():
                encoded = model(pixel_values=values.to(device)).image_embeds.float().cpu().numpy()
            for i, key in enumerate(batch):
                visual[key] = encoded[i]
                pixel_hashes[key] = tensor_hash(values[i])
        features = np.concatenate([features, np.stack([visual[p["image_sha256"]] for p in payloads])], axis=1)
        for trace, p in zip(traces, payloads):
            trace["pixel_tensor_sha256"] = pixel_hashes[p["image_sha256"]]
    records = [{"id": r["id"], "condition": condition, "status": "ok", "visible_input": p,
                "visible_input_hash": digest(p), **trace} for r, p, trace in zip(rows, payloads, traces)]
    if not np.isfinite(features).all():
        raise ValueError("Non-finite encoder features")
    return features.astype(np.float32), records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/round1.json")
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", required=True, choices=["train", "dev", "test", "pilot"])
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    cfg = config(args.config)
    device = resolve_device(args.device)
    seed_everything(cfg["seed"])
    path = prepared(cfg, args.dataset, args.split)
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("Empty manifest")
    if args.condition == "image" and any(r.get("image_status") != "ok" for r in rows):
        raise ValueError("Unreadable images in manifest. Inspect data audit; never substitute a fallback image.")
    identity = {"text": model_identity(cfg, "text")}
    if args.condition == "image":
        identity["vision"] = model_identity(cfg, "vision")
    signature = digest({"condition": args.condition, "models": identity, "max_length": cfg["max_text_length"],
        "pooling": "non_special_masked_mean", "exif_transpose": True, "precision": "float32",
        "device": args.device, "batch_size": args.batch_size,
        "versions": environment(), "code": file_hash(__file__), "common_code": file_hash(Path(__file__).with_name("common.py"))})
    metadata = {"kind": "frozen_features", "dataset": args.dataset, "split": args.split,
        "condition": args.condition, "config": cfg, "encoder_signature": signature,
        "device": args.device, "batch_size": args.batch_size,
        "input_manifest_sha256": file_hash(path), "planned_ids": [r["id"] for r in rows]}
    output = Path(args.output)
    if output.exists():
        existing = load_json(output / "run.json")
        if (existing.get("status") != "complete" or any(existing[k] != metadata[k] for k in ("encoder_signature", "input_manifest_sha256", "planned_ids"))
            or file_hash(output / "features.npz") != existing["features_sha256"]):
            raise ValueError("Existing feature cache differs or is incomplete; choose a new output path")
        print("Reusing verified feature cache:", output)
        return
    meta = start_run(output, metadata)
    import torch
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    features, records = extract(cfg, rows, args.condition, device, args.batch_size)
    np.savez_compressed(output / "features.npz", features=features, ids=np.array([r["id"] for r in rows]))
    write_jsonl(output / "records.jsonl", records)
    finish_run(output, meta, features_sha256=file_hash(output / "features.npz"),
        records_sha256=file_hash(output / "records.jsonl"),
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        n=len(rows), dimensions=features.shape[1], seconds=time.perf_counter() - start,
        n_truncated=sum(r["truncated"] for r in records))


if __name__ == "__main__":
    main()
