"""Engineering checks using synthetic inputs only; no benchmark predictions."""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from .common import (ROOT, config, digest, environment, file_hash, load_json,
                     save_json, seed_everything)


def inventory(cfg):
    result = {"models": {}, "environment": environment()}
    for name, relative in cfg["models"].items():
        folder = ROOT / relative
        files = {}
        for p in sorted(folder.iterdir()):
            if p.is_file():
                stat = p.stat()
                files[p.name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": file_hash(p)}
        if not files:
            raise ValueError(f"Empty model: {folder}")
        if name == "qwen":
            index = load_json(folder / "model.safetensors.index.json")
            from safetensors import safe_open
            for shard in set(index["weight_map"].values()):
                with safe_open(folder / shard, framework="pt", device="cpu") as f:
                    expected = {k for k, v in index["weight_map"].items() if v == shard}
                    if set(f.keys()) != expected:
                        raise ValueError(f"Weight index/shard mismatch: {shard}")
        result["models"][name] = {"path": relative, "files": files,
            "fingerprint": digest({k: v["sha256"] for k, v in files.items()})}
        print(f"Inventoried {name}: {len(files)} files", flush=True)
    save_json(ROOT / cfg["model_inventory"], result)
    return result


def smoke(cfg):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, CLIPVisionModelWithProjection
    from .features import encode_texts, load_text
    from .observe import encode, load_qwen, tensor_hash
    from .common import model_identity

    for name in cfg["models"]:
        model_identity(cfg, name)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    seed_everything(cfg["seed"])
    device = torch.device("cuda")
    report = {"kind": "synthetic_engineering_verification", "environment": environment(),
              "gpu": torch.cuda.get_device_name(), "cuda_runtime": torch.version.cuda,
              "capability": list(torch.cuda.get_device_capability()),
              "compiled_architectures": torch.cuda.get_arch_list(), "checks": {}}
    started = time.perf_counter()
    with torch.inference_mode():
        x = torch.ones((64, 64), device=device, dtype=torch.bfloat16)
        assert bool(((x @ x) == 64).all())
    report["checks"]["cuda_bf16"] = True
    tokenizer, model = load_text(cfg, device)
    pairs = [("camera", "The camera works well."), ("screen", "The screen is broken.")]
    batch, _ = encode_texts(tokenizer, model, pairs, cfg["max_text_length"], device, 2)
    single, _ = encode_texts(tokenizer, model, pairs, cfg["max_text_length"], device, 1)
    if not np.allclose(batch, single, rtol=1e-4, atol=1e-4):
        raise ValueError("Text features change materially with batch size")
    report["checks"]["roberta"] = {"shape": list(batch.shape), "batch_max_delta": float(np.abs(batch - single).max()), "fast_tokenizer": tokenizer.is_fast}
    del model, batch, single, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    synthetic = ROOT / "tmp/engineering_inputs"
    synthetic.mkdir(parents=True, exist_ok=True)
    images = [Image.new("RGB", (320, 256), color) for color in ("red", "blue")]
    for name, im in zip(("red", "blue"), images):
        im.save(synthetic / f"{name}.png")
    processor = AutoImageProcessor.from_pretrained(ROOT / cfg["models"]["vision"], local_files_only=True, use_fast=False)
    model, info = CLIPVisionModelWithProjection.from_pretrained(ROOT / cfg["models"]["vision"], local_files_only=True, output_loading_info=True)
    if info["missing_keys"] or info.get("mismatched_keys"):
        raise ValueError(f"Incomplete CLIP model: {info}")
    model.to(device).eval()
    pixels = processor(images=images, return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        embeds = model(pixel_values=pixels.to(device)).image_embeds
    if not torch.isfinite(embeds).all() or torch.allclose(embeds[0], embeds[1]):
        raise ValueError("Image encoder did not distinguish synthetic images")
    report["checks"]["clip"] = {"shape": list(embeds.shape), "pixel_hashes": [tensor_hash(p) for p in pixels], "preprocessor": processor.to_dict()}
    del model, processor, embeds, pixels
    gc.collect()
    torch.cuda.empty_cache()
    processor, model = load_qwen(cfg, device)
    qwen = {"processor": processor.image_processor.to_dict(), "conditions": {}}
    actual_size = processor.image_processor.size
    if actual_size["shortest_edge"] != cfg["qwen"]["min_pixels"] or actual_size["longest_edge"] != cfg["qwen"]["max_pixels"]:
        raise ValueError("Qwen image pixel budget was not applied")
    for condition in ("text", "image"):
        path = synthetic / "red.png"
        payload = {"target": "colored square", "text": "A red square is displayed.",
                   "image_path": str(path.relative_to(ROOT)), "image_sha256": file_hash(path)}
        rendered, inputs = encode(processor, payload, condition, device)
        if ("pixel_values" in inputs) != (condition == "image"):
            raise ValueError("Qwen modality isolation failed")
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=2)
        torch.cuda.synchronize()
        qwen["conditions"][condition] = {"input_shapes": {k: list(v.shape) for k, v in inputs.items()},
            "new_token_count": output.shape[1] - inputs["input_ids"].shape[1],
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "prompt_hash": digest(rendered)}
    original_hash = tensor_hash(inputs["pixel_values"])
    large_path = synthetic / "large_blue.png"
    Image.new("RGB", (1024, 1024), "blue").save(large_path)
    changed = dict(payload, image_path=str(large_path.relative_to(ROOT)), image_sha256=file_hash(large_path))
    _, replacement = encode(processor, changed, "image", device)
    grid = replacement["image_grid_thw"][0].tolist()
    resized_pixels = grid[1] * grid[2] * processor.image_processor.patch_size ** 2
    if tensor_hash(replacement["pixel_values"]) == original_hash or resized_pixels > cfg["qwen"]["max_pixels"]:
        raise ValueError("Image replacement or pixel budget check failed")
    qwen["image_replacement"] = {"tensor_changed": True, "large_source_resized_pixels": resized_pixels}
    qwen["note"] = "Two generated tokens per synthetic condition verify execution only; not a sentiment evaluation or throughput benchmark."
    report["checks"]["qwen"] = qwen
    report.update(status="passed", total_seconds=time.perf_counter() - started)
    save_json(ROOT / "reports/preflight.json", report)
    print("Synthetic model checks passed; no Twitter samples were evaluated.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/round1.json")
    p.add_argument("--inventory", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if not args.inventory and not args.smoke:
        p.error("Choose --inventory and/or --smoke")
    cfg = config(args.config)
    if args.inventory:
        inventory(cfg)
    if args.smoke:
        smoke(cfg)


if __name__ == "__main__":
    main()
