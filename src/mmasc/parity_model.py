"""CE-only heads. Backbone states/q0 are data, never trainable parameters."""
from __future__ import annotations

import math
import torch
from torch import nn


class Readout(nn.Module):
    def __init__(self, reading, constant_q, dim=768, hidden=128, dropout=.1):
        super().__init__()
        if reading not in ('Rcls','Rmean','Rconst','Rq','Q'):
            raise ValueError('Unknown reading')
        self.reading = reading
        self.register_buffer('constant_q', torch.as_tensor(constant_q, dtype=torch.float32).detach().clone())
        if self.constant_q.shape != (dim,):
            raise ValueError('Constant query dimensions')
        self.q_projection = nn.Sequential(nn.Linear(dim,hidden),nn.LayerNorm(hidden))
        if reading != 'Q':
            self.content_projection = nn.Linear(dim,hidden)
            self.content_norm = nn.LayerNorm(hidden)
        if reading in ('Rq','Rconst'):
            self.query_projection = nn.Sequential(nn.Linear(dim,hidden),nn.LayerNorm(hidden))
        self.classifier = nn.Sequential(nn.Linear(hidden if reading=='Q' else hidden*2,hidden),
                                        nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,3))

    def forward(self, q0, units=None, weights=None, cls=None):
        q = self.q_projection(q0)
        out = {'q_projected':q}
        if self.reading == 'Q':
            content = q
        else:
            if self.reading == 'Rcls':
                raw = cls.unsqueeze(1)
                weights = torch.ones(raw.shape[:2], dtype=raw.dtype, device=raw.device)
            else:
                raw = units
            if raw is None or weights is None or raw.shape[:2] != weights.shape:
                raise ValueError('Missing/misaligned content')
            if (not torch.isfinite(raw).all() or not torch.isfinite(weights).all()
                    or (weights<0).any() or (weights>1).any() or (weights.sum(1)<=0).any()):
                raise ValueError('Invalid content/mask; no empty-unit fallback')
            projected = self.content_projection(raw)
            normalized = self.content_norm(projected)
            if self.reading in ('Rq','Rconst'):
                query_input = q0 if self.reading=='Rq' else self.constant_q.expand_as(q0)
                query = self.query_projection(query_input)
                score = (normalized*query.unsqueeze(1)).sum(-1)/math.sqrt(normalized.shape[-1])
                score = score + weights.clamp_min(torch.finfo(weights.dtype).tiny).log()
                attention = score.masked_fill(weights==0, -torch.inf).softmax(-1)
                out['query_projected'] = query
            else:
                attention = weights/weights.sum(1,keepdim=True)
            pooled = (normalized*attention.unsqueeze(-1)).sum(1)
            content = torch.cat([q,pooled],dim=-1)
            out.update(projected_units=projected, normalized_units=normalized,
                       reading_weights=attention, pooled_content=pooled)
        hidden = self.classifier[:3](content)
        logits = self.classifier[3](hidden)
        out.update(head_hidden=hidden, logits=logits, log_probabilities=logits.log_softmax(-1),
                   probabilities=logits.softmax(-1))
        return out
