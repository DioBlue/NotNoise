"""Matched CLIP global embedding -> soft tokens -> aspect-conditioned RoBERTa.

Only CLIP extraction uses no_grad. A frozen RoBERTa must still propagate
gradients into the projector. This is an independent MASC adaptation, inspired
by ClipCap's embedding interface, not a reproduction of its captioning model.
"""
from __future__ import annotations

import hashlib
import torch
from torch import nn


def tensor_state_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        a = value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str((a.dtype, a.shape)).encode())
        h.update(a.numpy().tobytes())
    return h.hexdigest()


class ClipRoberta(nn.Module):
    def __init__(self, roberta, prefix_tokens=8, projector_hidden=512,
                 clip_dim=512, mode="frozen", dropout=0.1, native=False):
        super().__init__()
        if mode not in ("frozen", "finetune"):
            raise ValueError(mode)
        self.roberta, self.mode, self.native = roberta, mode, native
        self.prefix_tokens = prefix_tokens
        h = roberta.config.hidden_size
        self.projector = None if native else nn.Sequential(
            nn.Linear(clip_dim, projector_hidden), nn.GELU(),
            nn.Linear(projector_hidden, prefix_tokens * h))
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(h, 3))
        self.roberta.requires_grad_(mode == "finetune")
        if mode == "finetune":
            self.roberta.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "frozen":
            self.roberta.eval()
        return self

    def forward(self, input_ids, attention_mask, features=None):
        # Templates: <s> aspect </s></s> SOFT_1...SOFT_K </s> (right pad).
        # Collator places placeholders where the prefix belongs; substitution
        # occurs before RoBERTa adds position/type embeddings and LayerNorm.
        if self.native:
            if features is not None:
                raise ValueError("Native reference must not receive CLIP features")
            hidden = self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        else:
            if features is None or features.ndim != 2:
                raise ValueError("A batch of CLIP embeddings is required")
            emb = self.roberta.get_input_embeddings()(input_ids)
            prefix = self.projector(features).reshape(len(features), self.prefix_tokens, -1)
            # The prefix is always immediately before the final </s>.
            lengths = attention_mask.sum(1)
            starts = lengths - self.prefix_tokens - 1
            if (starts < 4).any():
                raise ValueError("Invalid aspect/prefix template")
            offsets = starts[:, None] + torch.arange(self.prefix_tokens, device=emb.device)
            emb = emb.scatter(1, offsets[..., None].expand_as(prefix), prefix)
            pad = self.roberta.config.pad_token_id
            pos = attention_mask.long().cumsum(1) * attention_mask.long() + pad
            hidden = self.roberta(inputs_embeds=emb, attention_mask=attention_mask,
                                  position_ids=pos).last_hidden_state
        return self.classifier(hidden[:, 0])

    def trainable_state(self):
        return {n: p.detach().cpu().contiguous().clone()
                for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, state):
        expected = set(self.trainable_state())
        if set(state) != expected:
            raise ValueError("Checkpoint keys do not match trainable scope")
        for n, p in self.named_parameters():
            if n in state and p.shape != state[n].shape:
                raise ValueError(f"Checkpoint shape mismatch: {n}")
        self.load_state_dict(state, strict=False)


def build_model(c, base, native=False):
    from transformers import RobertaModel
    from .common import ROOT
    roberta, info = RobertaModel.from_pretrained(
        ROOT / base["models"]["text"], local_files_only=True,
        add_pooling_layer=False, attn_implementation="eager", output_loading_info=True)
    if info["missing_keys"] or info.get("mismatched_keys"):
        raise ValueError(f"Incomplete RoBERTa: {info}")
    return ClipRoberta(roberta, c["prefix_tokens"], c["projector_hidden"],
                       mode=c["roberta_mode"], dropout=c["dropout"], native=native)


def optimizer_for(model, c):
    groups = []
    for is_backbone, lr in [(False, c["projector_lr"]), (True, c["roberta_lr"])]:
        for decay in (False, True):
            params = [p for n, p in model.named_parameters() if p.requires_grad
                      and n.startswith("roberta.") == is_backbone
                      and (p.ndim > 1) == decay]
            if params:
                groups.append(dict(params=params, lr=lr,
                                   weight_decay=c["weight_decay"] if decay else 0.0))
    return torch.optim.AdamW(groups)
