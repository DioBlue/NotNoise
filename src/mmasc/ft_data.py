"""Label-blind visible inputs; immutable q0 and fixed-feature bank provenance."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .anchors import pair
from .common import ROOT, digest, file_hash, indexed, read_jsonl, visible
from .ft_model import update_scope
from .ft_protocol import completed


class Inputs:
    def __init__(self,base,c,dataset,split,block,condition,seed):
        self.x,self.ids,self.rows,self.signatures,self.sources = pair(base,dataset,split)
        self.c,self.base,self.block,self.condition = c,base,block,condition
        self.tokens=None
        self.processor=None
        self.pixel_cache=OrderedDict()
        self.traces={}
        for view in ('text','image'):
            p=ROOT/base['independent_feature_root']/dataset/view/split/'records.jsonl'
            self.traces[view]=indexed(read_jsonl(p))
        self.upstream={}
        if block == 'S':
            bank=ROOT/c['feature_root']/dataset/f's{seed}'/split
            meta=completed(bank)
            if (meta['kind']!='ft_feature_bank' or meta['dataset']!=dataset or meta['split']!=split
                    or meta['seed']!=seed or meta['config']!=c or meta['planned_ids']!=self.ids):
                raise ValueError('Adapted bank scope/protocol differs')
            with np.load(bank/'features.npz',allow_pickle=False) as d:
                if d['ids'].tolist()!=self.ids: raise ValueError('Bank IDs differ')
                adapted=d['features'].copy()
            if adapted.shape!=self.x.shape or adapted.dtype!=np.float32 or not np.isfinite(adapted).all():
                raise ValueError('Invalid adapted bank features')
            if not np.array_equal(adapted[:,768:1536],self.x[:,768:1536]):
                raise ValueError('q0 changed in adapted feature bank')
            self.x=adapted
            self.sources.update(meta['sources_sha256'])
            self.sources.update({str(bank/k):v for k,v in meta['files_sha256'].items()})
            self.sources[str(bank/'run.json')]=file_hash(bank/'run.json')
            self.upstream=meta['upstream']
        use_t,use_v=update_scope(block,condition)
        if use_t:
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained(ROOT/base['models']['text'],local_files_only=True,use_fast=True)
            payloads=[visible(r,'text') for r in self.rows]
            encoded=tokenizer([p['target'] for p in payloads],text_pair=[p['text'] for p in payloads],
                max_length=base['max_text_length'],truncation='only_second',return_special_tokens_mask=True)
            self.tokens=[{k:encoded[k][i] for k in ('input_ids','attention_mask','special_tokens_mask')}
                         for i in range(len(self.ids))]
            self.pad_id=tokenizer.pad_token_id
            for id_,t in zip(self.ids,self.tokens):
                if t['input_ids']!=self.traces['text'][id_]['input_token_ids']:
                    raise ValueError('Tokenization changed from original frozen interface')
        if use_v:
            from transformers import AutoImageProcessor
            self.processor=AutoImageProcessor.from_pretrained(ROOT/base['models']['vision'],local_files_only=True,use_fast=False)
        if condition!='T':
            for r in self.rows:
                path=ROOT/r['image_path']
                if str(path) not in self.sources:
                    sha=file_hash(path)
                    if sha!=r['image_sha256']: raise ValueError(f'Image changed: {path}')
                    self.sources[str(path)]=sha
        self.q_hash=digest(self.x[:,768:1536].tolist())

    def __len__(self): return len(self.ids)

    def pixel(self,i):
        from PIL import Image,ImageOps
        from .observe import tensor_hash
        row=self.rows[i]
        key=row['image_sha256']
        if key not in self.pixel_cache:
            with Image.open(ROOT/row['image_path']) as im:
                image=ImageOps.exif_transpose(im).convert('RGB')
                value=self.processor(images=image,return_tensors='pt')['pixel_values'][0]
            if tensor_hash(value)!=self.traces['image'][row['id']]['pixel_tensor_sha256']:
                raise ValueError('Pixel preprocessing changed from frozen interface')
            self.pixel_cache[key]=value
            if len(self.pixel_cache)>128: self.pixel_cache.popitem(last=False)
        self.pixel_cache.move_to_end(key)
        return self.pixel_cache[key]

    def batch(self,indices,device):
        indices=list(indices)
        result={'features':torch.from_numpy(self.x[indices]).to(device)}
        if self.tokens is not None:
            n=max(len(self.tokens[i]['input_ids']) for i in indices)
            for src,dst,fill in [('input_ids','input_ids',self.pad_id),('attention_mask','attention_mask',0),
                                 ('special_tokens_mask','special_mask',1)]:
                result[dst]=torch.tensor([self.tokens[i][src]+[fill]*(n-len(self.tokens[i][src]))
                                          for i in indices],dtype=torch.long,device=device)
        if self.processor is not None:
            result['pixel_values']=torch.stack([self.pixel(i) for i in indices]).to(device)
        return result

    def records(self):
        views=('text',) if self.condition=='T' else ('image',) if self.condition=='V' else ('text','image')
        for i,r in enumerate(self.rows):
            yield dict(id=r['id'],group_id=r['group_id'],visible_inputs={v:visible(r,v) for v in views},
                       trace={v:self.traces[v][r['id']] for v in views},
                       q_source='original_verified_image_feature_prefix_768',q0_hash=digest(self.x[i,768:1536].tolist()))
