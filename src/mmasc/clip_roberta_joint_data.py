"""Reuse v2 tokenization/image preprocessing; pair T/V by the same row indices."""
from types import SimpleNamespace
import torch

from .common import ROOT, digest
from .clip_roberta_matrix_data import OnlineBank as SingleBank, OnlineCollator
from .clip_roberta_data import roberta_tokenizer


class OnlineBank(SingleBank):
    def __init__(self, base, dataset, split, condition):
        if condition != "J":
            raise ValueError("Joint bank requires J")
        super().__init__(base, dataset, split, "T")
        self.condition = "J"
        for row in self.rows:
            path = str((ROOT / row["image_path"]).resolve())
            if path in self.sources and self.sources[path] != row["image_sha256"]:
                raise ValueError("Inconsistent image identity")
            self.sources[path] = row["image_sha256"]


class JointCollator(OnlineCollator):
    def batch(self, bank, indices, device, trace=False):
        if bank.condition != "J":
            raise ValueError("Joint collator requires J")
        parts, traces = {}, {}
        for co in ("T", "V"):
            view = SimpleNamespace(rows=bank.rows, features=bank.features, condition=co)
            result = super().batch(view, indices, device, trace=trace)
            if trace:
                parts[co], traces[co] = result
            else:
                parts[co] = result
        tok, k = self.template.tokenizer, self.c["prefix_tokens"]
        seqs = []
        for ids, mask in zip(parts["T"]["input_ids"], parts["T"]["attention_mask"]):
            seqs.append(ids[:int(mask.sum())-1].tolist() +
                        [tok.eos_token_id, tok.eos_token_id] + [tok.unk_token_id]*k + [tok.eos_token_id])
        width = max(map(len, seqs))
        ids = torch.tensor([s+[tok.pad_token_id]*(width-len(s)) for s in seqs], device=device)
        mask = torch.tensor([[1]*len(s)+[0]*(width-len(s)) for s in seqs], device=device)
        batch = dict(input_ids=ids, attention_mask=mask,
                     clip_inputs={co: parts[co]["clip_inputs"] for co in ("T", "V")})
        if not trace:
            return batch
        rows = []
        for i, (t, v, s) in enumerate(zip(traces["T"], traces["V"], seqs)):
            if t["id"] != v["id"]:
                raise ValueError("T/V ID mismatch")
            visible = dict(T=t["visible_input"], V=v["visible_input"])
            rows.append(dict(id=t["id"], condition="J", visible_input=visible,
                visible_input_hash=digest(visible), input_ids=ids[i].tolist(), attention_mask=mask[i].tolist(),
                text_trace=t, image_trace=v, order="aspect,T,V",
                soft_positions=dict(T=list(range(len(s)-2*k-3, len(s)-k-3)),
                                    V=list(range(len(s)-k-1, len(s)-1)))))
        return batch, rows


def collator(c, base, condition):
    from transformers import CLIPTokenizerFast, AutoImageProcessor
    if condition != "J":
        raise ValueError("Joint collator requires J")
    tok = CLIPTokenizerFast.from_pretrained(ROOT / c["tokenizer_path"], local_files_only=True)
    if len(tok) != 49408 or tok.eos_token_id != 49407:
        raise ValueError("CLIP tokenizer mismatch")
    img = AutoImageProcessor.from_pretrained(ROOT / base["models"]["vision"], local_files_only=True, use_fast=False)
    return JointCollator(c, roberta_tokenizer(base), tok, img)
