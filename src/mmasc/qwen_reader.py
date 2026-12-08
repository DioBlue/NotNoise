"""Native Qwen3-VL reader for the film experiments."""
import hashlib
import time

from .common import ROOT, file_hash


def require(value, message):
    if not value:
        raise ValueError(message)


def text_hash(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


class QwenBackend:
    def __init__(self, config, device):
        import torch
        from .observe import load_qwen
        self.device = torch.device(device)
        self.processor, self.model = load_qwen({"models": {"qwen": config["vlm_path"]}, "qwen": config["pixel_budget"]}, self.device)
        self.model.requires_grad_(False)

    def generate(self, messages, expected_image_sha256, max_new_tokens):
        import torch
        from PIL import Image, ImageOps
        from .observe import tensor_hash
        wire, images = [], []
        for message in messages:
            content = []
            for item in message["content"]:
                if item["type"] == "image":
                    path = ROOT / item["path"]
                    require(file_hash(path) == expected_image_sha256, "Model image differs from frozen input")
                    with Image.open(path) as im:
                        images.append(ImageOps.exif_transpose(im).convert("RGB").copy())
                    content.append({"type": "image"})
                else:
                    require(item["type"] == "text", "Unknown message content")
                    content.append({"type": "text", "text": item["text"]})
            wire.append({"role": message["role"], "content": content})
        rendered = self.processor.apply_chat_template(wire, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[rendered], images=images or None, return_tensors="pt", padding=False).to(self.device)
        require(bool(images) == ("pixel_values" in inputs), "VLM modality isolation failed")
        trace = {"messages": messages, "rendered_prompt": rendered, "image_count": len(images),
                 "input_token_ids": inputs["input_ids"][0].tolist(),
                 "tensor_hashes": {k: tensor_hash(v) for k, v in inputs.items()},
                 "tensor_shapes": {k: list(v.shape) for k, v in inputs.items()}}
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ids = output[0, inputs["input_ids"].shape[1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        return {"raw_output": self.processor.tokenizer.decode(ids, skip_special_tokens=True),
                "generated_token_ids": ids, "raw_with_special_tokens": self.processor.tokenizer.decode(ids, skip_special_tokens=False),
                "rendered_prompt_sha256": text_hash(rendered), "input_trace": trace,
                "hit_token_limit": len(ids) >= max_new_tokens and (not ids or ids[-1] not in eos),
                "latency": time.perf_counter() - start}


