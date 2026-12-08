"""Online preprocessing only: no fixed embedding cache in any matrix cell."""
import numpy as np
import torch
from PIL import Image, ImageOps

from .common import ROOT, digest, file_hash, prepared
from .clip_roberta_data import Collator, load_rows, payload, roberta_tokenizer
from .clip_roberta_model import tensor_state_hash


class OnlineBank:
    def __init__(self, base, dataset, split, condition):
        if condition not in ("T", "V"):
            raise ValueError(condition)
        self.rows = load_rows(base, dataset, split)
        self.ids = [r["id"] for r in self.rows]
        self.condition = condition
        self.sources = {str(prepared(base, dataset, split)): file_hash(prepared(base, dataset, split))}
        # Only a dummy argument for the immutable v1 template builder; these
        # values are discarded before forwarding, never used as representations.
        self.features = np.zeros((len(self.rows), 1), dtype=np.float32)

    def __len__(self):
        return len(self.rows)


class OnlineCollator:
    def __init__(self, c, tokenizer, clip_tokenizer=None, image_processor=None):
        self.c, self.template = c, Collator(c, tokenizer)
        self.clip_tokenizer, self.image_processor = clip_tokenizer, image_processor

    def batch(self, bank, indices, device, trace=False):
        batch = self.template(bank, indices, device)
        batch.pop("features")
        rows = [bank.rows[int(i)] for i in indices]
        visible = [payload(r, bank.condition) for r in rows]
        traces = []
        if bank.condition == "T":
            tokens = self.clip_tokenizer([p["text"] for p in visible], padding="max_length",
                truncation=True, max_length=self.c["clip_length"], return_tensors="pt")
            clip_inputs = {k: tokens[k] for k in ("input_ids", "attention_mask")}
            if trace:
                full = self.clip_tokenizer([p["text"] for p in visible], truncation=False)["input_ids"]
                traces = [dict(clip_input_ids=ids.tolist(), clip_attention_mask=mask.tolist(),
                               original_tokens=len(f), truncated=len(f) > self.c["clip_length"])
                          for ids, mask, f in zip(tokens["input_ids"], tokens["attention_mask"], full)]
        else:
            images = []
            for p in visible:
                path = ROOT / p["image_path"]
                if file_hash(path) != p["image_sha256"]:
                    raise ValueError(f"Image hash mismatch: {path}")
                with Image.open(path) as im:
                    images.append(ImageOps.exif_transpose(im).convert("RGB").copy())
            pixels = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
            clip_inputs = dict(pixel_values=pixels)
            if trace:
                traces = [dict(pixel_sha256=tensor_state_hash({"pixels": p}),
                               processed_shape=list(p.shape), original_size=list(im.size), exif_transpose=True)
                          for p, im in zip(pixels, images)]
        batch["clip_inputs"] = {k: v.to(device) for k, v in clip_inputs.items()}
        if not trace:
            return batch
        return batch, [dict(id=r["id"], condition=bank.condition, visible_input=v,
                           visible_input_hash=digest(v), input_ids=ids.tolist(),
                           attention_mask=mask.tolist(), **tr)
                       for r, v, tr, ids, mask in zip(rows, visible, traces,
                                                     batch["input_ids"].cpu(), batch["attention_mask"].cpu())]

    def __call__(self, bank, indices, device):
        return self.batch(bank, indices, device)


def collator(c, base, condition):
    from transformers import CLIPTokenizerFast, AutoImageProcessor
    tok = img = None
    if condition == "T":
        tok = CLIPTokenizerFast.from_pretrained(ROOT / c["tokenizer_path"], local_files_only=True)
        if len(tok) != 49408 or tok.eos_token_id != 49407:
            raise ValueError("CLIP tokenizer mismatch")
    else:
        img = AutoImageProcessor.from_pretrained(ROOT / base["models"]["vision"], local_files_only=True, use_fast=False)
    return OnlineCollator(c, roberta_tokenizer(base), tok, img)
