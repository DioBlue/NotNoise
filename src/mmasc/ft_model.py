"""Online content encoders + unchanged nonlinear/ECML/MISA heads. q0 is data, never a parameter."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .anchor_models import ECML, MISA, objective
from .probe import head


def update_scope(block, condition):
    return (block in ('H','U') and condition != 'V', block == 'U' and condition != 'T')


def masked_mean(hidden, attention, special):
    mask = attention * (1-special)
    if (mask.sum(1) == 0).any():
        raise ValueError('Empty non-special token sequence')
    return (hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)


class EncoderExperiment(nn.Module):
    def __init__(self, block, condition, c, mean, std, text=None, vision=None, dims=(768,1280), qdim=768):
        super().__init__()
        self.block, self.condition, self.dims, self.qdim = block, condition, dims, qdim
        self.text, self.vision = text, vision
        scope = update_scope(block, condition)
        if (text is not None, vision is not None) != scope:
            raise ValueError('Encoder objects do not match declared gradient scope')
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32))
        hidden = c['hidden_size']
        if condition == 'F-full': self.backend = MISA(dims,hidden,c['misa'])
        elif condition.startswith('C-'): self.backend = ECML(dims,hidden,c['ecml']['dropout'])
        else:
            dim = dims[0] if condition == 'T' else dims[1] if condition == 'V' else sum(dims)
            self.backend = head(dim,hidden,.1,'relu')

    def encode(self, batch):
        raw = batch['features']
        zt, zv = raw[:,:self.dims[0]], raw[:,self.dims[0]:]
        if self.text is not None:
            hidden = self.text(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
            zt = masked_mean(hidden,batch['attention_mask'],batch['special_mask'])
        if self.vision is not None:
            image = self.vision(pixel_values=batch['pixel_values']).image_embeds
            zv = torch.cat((zv[:,:self.qdim].detach(),image),dim=-1)
        return zt, zv

    def forward(self, batch):
        zt, zv = self.encode(batch)
        x = (torch.cat((zt,zv),dim=-1)-self.mean)/self.std
        t,v = x[:,:self.dims[0]],x[:,self.dims[0]:]
        if self.condition in ('T','V','J'):
            logits = self.backend(t if self.condition == 'T' else v if self.condition == 'V' else x)
            lp = logits.log_softmax(-1)
            out = dict(logits=logits,log_probabilities=lp,probabilities=lp.exp())
        else: out = self.backend(t,v)
        # Raw pre-head coordinates allow later fixed-representation diagnostics.
        if self.condition != 'V': out['z_text'] = zt
        if self.condition != 'T': out['z_image'] = zv
        return out


def loss_for(condition, c, out, labels, epoch):
    if condition in ('T','V','J'):
        ce = F.nll_loss(out['log_probabilities'],labels)
        return ce, {'ce':ce}
    return objective(condition,c,out,labels,epoch)


def weighted_parts(condition,c,parts):
    if condition.startswith('C-'):
        return dict(edl=parts['edl_mean'],conflict=c['ecml']['conflict_weight']*parts['conflict'])
    if condition == 'F-full':
        return dict(ce=parts['ce'],**{k:c['misa'][k+'_weight']*parts[k] for k in ('cmd','diff','recon')})
    return dict(ce=parts['ce'])


def optimizer_for(model,c):
    groups=[]
    for name,module,lr in [('text',model.text,c['training']['text_lr']),
                           ('vision',model.vision,c['training']['vision_lr']),
                           ('backend',model.backend,c['training']['head_lr'])]:
        if module is not None:
            groups.append(dict(params=list(module.parameters()),lr=lr,name=name))
    ids=[id(p) for g in groups for p in g['params']]
    if len(ids)!=len(set(ids)) or set(ids)!={id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('Optimizer parameters missing or shared across groups')
    return torch.optim.AdamW(groups,weight_decay=c['training']['weight_decay'],
                             betas=(.9,.999),eps=1e-8,foreach=False)


def load_encoders(base,block,condition,checkpointing=True):
    from transformers import RobertaModel,CLIPVisionModelWithProjection
    from .common import ROOT
    text = vision = None
    use_t,use_v = update_scope(block,condition)
    if use_t:
        text,info = RobertaModel.from_pretrained(ROOT/base['models']['text'],add_pooling_layer=False,
                     local_files_only=True,output_loading_info=True,attn_implementation='sdpa')
        if info['missing_keys'] or info.get('mismatched_keys'): raise ValueError('Incomplete RoBERTa')
    if use_v:
        vision,info = CLIPVisionModelWithProjection.from_pretrained(ROOT/base['models']['vision'],
                       local_files_only=True,output_loading_info=True,attn_implementation='sdpa')
        if info['missing_keys'] or info.get('mismatched_keys'): raise ValueError('Incomplete CLIP')
    for model in (text,vision):
        if model is not None and checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={
                'use_reentrant':False,'preserve_rng_state':True})
    return text,vision


def gradient_audit(model):
    result={}
    for name,module in [('text',model.text),('vision',model.vision),('backend',model.backend)]:
        if module is None: continue
        grads=[p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        missing=[n for n,p in module.named_parameters() if p.requires_grad and p.grad is None]
        if missing or not grads or any(not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f'Invalid/missing gradients in {name}: {missing}')
        norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach()) for g in grads]))
        result[name]=float(norm)
    return result
