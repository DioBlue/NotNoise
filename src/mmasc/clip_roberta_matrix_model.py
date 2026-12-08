"""v2: online active CLIP tower + unchanged v1 projector/RoBERTa reader."""
from contextlib import nullcontext

import torch
from torch.nn import functional as F

from .clip_roberta_model import ClipRoberta, build_model as build_reader

BLOCKS = {"FF": (False, False), "FU": (False, True),
          "UF": (True, False), "UU": (True, True)}


class MatrixModel(ClipRoberta):
    def __init__(self, reader, clip, condition, block):
        # Reuse exactly the v1 downstream modules, without reinitializing them.
        torch.nn.Module.__init__(self)
        if condition not in ("T", "V") or block not in BLOCKS:
            raise ValueError("Unknown modality/block")
        cu, ru = BLOCKS[block]
        if reader.mode != ("finetune" if ru else "frozen"):
            raise ValueError("Reader update scope disagrees with matrix")
        self.roberta, self.projector, self.classifier = reader.roberta, reader.projector, reader.classifier
        self.prefix_tokens, self.mode, self.native = reader.prefix_tokens, reader.mode, False
        self.clip, self.condition, self.block, self.clip_update = clip, condition, block, cu
        self.clip.requires_grad_(cu)
        if cu:
            self.clip.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if not self.clip_update:
            self.clip.eval()
        return self

    def forward(self, input_ids, attention_mask, clip_inputs):
        allowed = {"input_ids", "attention_mask"} if self.condition == "T" else {"pixel_values"}
        if set(clip_inputs) != allowed:
            raise ValueError("Unexpected CLIP input fields")
        # Never put frozen RoBERTa under no_grad: it must backpropagate into CLIP/projector.
        with nullcontext() if self.clip_update else torch.no_grad():
            outputs = self.clip(**clip_inputs)
            features = outputs.text_embeds if self.condition == "T" else outputs.image_embeds
            if not torch.isfinite(features).all() or (features.norm(dim=-1) <= 1e-12).any():
                raise FloatingPointError("Invalid CLIP representation")
            features = F.normalize(features.float(), dim=-1)
        return super().forward(input_ids, attention_mask, features)


def build_model(c, base, condition, block):
    from transformers import CLIPTextModelWithProjection, CLIPVisionModelWithProjection
    from .common import ROOT
    # CLIP construction consumes different RNG streams for T/V. Isolate both
    # pretrained loads so downstream/dropout RNG begins identically in paired runs.
    with torch.random.fork_rng(devices=[]):
        reader = build_reader(dict(c, roberta_mode="finetune" if BLOCKS[block][1] else "frozen"), base)
    cls = CLIPTextModelWithProjection if condition == "T" else CLIPVisionModelWithProjection
    with torch.random.fork_rng(devices=[]):
        clip, info = cls.from_pretrained(ROOT / base["models"]["vision"], local_files_only=True,
                                        attn_implementation="eager", output_loading_info=True)
    if info["missing_keys"] or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError(f"Incomplete active CLIP tower: {info}")
    if clip.config.projection_dim != 512:
        raise ValueError("Expected CLIP-B/32 projected dimension 512")
    return MatrixModel(reader, clip, condition, block)


def optimizer_for(model, c):
    groups = []
    for scope, lr in (("clip", c["clip_lr"]), ("roberta", c["roberta_lr"]), ("head", c["projector_lr"])):
        for decay in (False, True):
            params = [p for n, p in model.named_parameters() if p.requires_grad
                      and ("clip" if n.startswith("clip.") else "roberta" if n.startswith("roberta.") else "head") == scope
                      and (p.ndim > 1) == decay]
            if params:
                groups.append(dict(params=params, lr=lr, scope=scope,
                                   weight_decay=c["weight_decay"] if decay else 0.0))
    return torch.optim.AdamW(groups)


def parameter_counts(model):
    return {scope: dict(total=sum(p.numel() for p in module.parameters()),
                        trainable=sum(p.numel() for p in module.parameters() if p.requires_grad))
            for scope, module in (("clip", model.clip), ("roberta", model.roberta),
                                  ("projector", model.projector), ("classifier", model.classifier))}
