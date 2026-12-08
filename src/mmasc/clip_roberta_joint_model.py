"""J v3: two global CLIP embeddings, independent projectors, one joint reader."""
from contextlib import nullcontext
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .clip_roberta_model import ClipRoberta, build_model as build_reader
from .clip_roberta_matrix_model import BLOCKS, optimizer_for


def scope_modules(model):
    # Disjoint scopes: neither tower/projector may hide a disconnected partner.
    return {name: model.get_submodule(name) for name in
            ("clip.text", "clip.vision", "roberta", "projector.T", "projector.V", "classifier")}


def parameter_counts(model):
    return {name: dict(total=sum(p.numel() for p in module.parameters()),
                       trainable=sum(p.numel() for p in module.parameters() if p.requires_grad))
            for name, module in scope_modules(model).items()}


class JointModel(ClipRoberta):
    def __init__(self, reader, text, vision, block):
        nn.Module.__init__(self)
        cu, ru = BLOCKS[block]
        if reader.mode != ("finetune" if ru else "frozen"):
            raise ValueError("Reader update scope disagrees with matrix")
        if text.config.projection_dim != vision.config.projection_dim:
            raise ValueError("CLIP tower dimensions disagree")
        self.roberta, self.classifier = reader.roberta, reader.classifier
        self.projector = nn.ModuleDict({"T": reader.projector, "V": deepcopy(reader.projector)})
        self.clip = nn.ModuleDict({"text": text, "vision": vision})
        self.prefix_tokens, self.mode, self.native = reader.prefix_tokens, reader.mode, False
        self.block, self.condition, self.clip_update = block, "J", cu
        self.clip.requires_grad_(cu)
        if cu:
            for tower in self.clip.values():
                tower.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if not self.clip_update:
            self.clip.eval()
        return self

    def forward(self, input_ids, attention_mask, clip_inputs):
        if (set(clip_inputs) != {"T", "V"}
                or set(clip_inputs["T"]) != {"input_ids", "attention_mask"}
                or set(clip_inputs["V"]) != {"pixel_values"}):
            raise ValueError("Unexpected joint CLIP input fields")
        if input_ids.shape != attention_mask.shape or input_ids.ndim != 2:
            raise ValueError("Invalid reader shape")
        lengths = attention_mask.sum(1)
        right = torch.arange(input_ids.shape[1], device=input_ids.device)[None] < lengths[:, None]
        if not torch.equal(attention_mask, right.to(attention_mask.dtype)):
            raise ValueError("Reader requires a right-padded binary mask")
        k = self.prefix_tokens
        start_t, start_v = lengths - 2*k - 3, lengths - k - 1
        if (start_t < 4).any():
            raise ValueError("Invalid joint aspect/prefix template")
        features = {}
        with nullcontext() if self.clip_update else torch.no_grad():
            for co, tower, field in (("T", "text", "text_embeds"), ("V", "vision", "image_embeds")):
                f = getattr(self.clip[tower](**clip_inputs[co]), field)
                if f.shape[0] != len(input_ids):
                    raise ValueError("Evidence batch does not match query batch")
                if not torch.isfinite(f).all() or (f.norm(dim=-1) <= 1e-12).any():
                    raise FloatingPointError("Invalid CLIP representation")
                features[co] = F.normalize(f.float(), dim=-1)
        emb = self.roberta.get_input_embeddings()(input_ids)
        for co, starts in (("T", start_t), ("V", start_v)):
            prefix = self.projector[co](features[co]).reshape(len(input_ids), k, -1)
            positions = starts[:, None] + torch.arange(k, device=emb.device)
            emb = emb.scatter(1, positions[..., None].expand_as(prefix), prefix)
        pad = self.roberta.config.pad_token_id
        pos = attention_mask.long().cumsum(1) * attention_mask.long() + pad
        # Do not detach a frozen reader: both projectors and active towers need its gradient.
        hidden = self.roberta(inputs_embeds=emb, attention_mask=attention_mask,
                              position_ids=pos).last_hidden_state
        return self.classifier(hidden[:, 0])


def build_model(c, base, condition, block):
    from transformers import CLIPTextModelWithProjection, CLIPVisionModelWithProjection
    from .common import ROOT
    if condition != "J":
        raise ValueError("Joint v3 accepts J only")
    with torch.random.fork_rng(devices=[]):
        reader = build_reader(dict(c, roberta_mode="finetune" if BLOCKS[block][1] else "frozen"), base)
    towers = []
    for cls in (CLIPTextModelWithProjection, CLIPVisionModelWithProjection):
        with torch.random.fork_rng(devices=[]):
            tower, info = cls.from_pretrained(ROOT / base["models"]["vision"], local_files_only=True,
                                             attn_implementation="eager", output_loading_info=True)
        if info["missing_keys"] or info.get("mismatched_keys") or info.get("error_msgs"):
            raise ValueError(f"Incomplete CLIP tower: {info}")
        if tower.config.projection_dim != 512:
            raise ValueError("Expected CLIP-B/32 projection dimension 512")
        towers.append(tower)
    return JointModel(reader, *towers, block)
