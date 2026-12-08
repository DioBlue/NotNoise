"""Deduplicated FP32 local states; separate Q/T/C0/C1 banks and traceable rows."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .common import (ROOT, digest, file_hash, model_identity, read_jsonl, resolve_device,
                     seed_everything, visible, write_jsonl)
from .features import load_text
from .observe import tensor_hash
from .parity_inputs import image_input, manifests, q_source, text_tokens
from .parity_protocol import artifact, completed, hashes, require_all_trained


def folder(c, dataset, split, view):
    return ROOT / c['feature_root'] / dataset / split / view


def processor_for(base):
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained(ROOT/base['models']['vision'], local_files_only=True,use_fast=False)


def vision_for(base, device):
    from transformers import CLIPVisionModelWithProjection
    model, info = CLIPVisionModelWithProjection.from_pretrained(ROOT/base['models']['vision'],
        local_files_only=True, output_loading_info=True)
    if info['missing_keys'] or info.get('mismatched_keys'):
        raise ValueError(f'Incomplete vision model: {info}')
    return model.to(device).eval().requires_grad_(False)


def cache(c, base, dataset, split, view, device_name='cuda'):
    if view not in ('Q','T','C0','C1') or dataset not in c['datasets'] or split not in ('train','dev','test'):
        raise ValueError('Unknown cache scope')
    gate = require_all_trained(c) if split=='test' else {}
    audit = completed(ROOT/c['audit_root'], 'a0_audit', current_code=False)
    if audit['identity']['config'] != c:
        raise ValueError('A0 audit config differs')
    rows, ids, sources = manifests(base,dataset,split)
    sources.update(gate)
    sources.update(hashes([ROOT/c['audit_root']/'run.json']))
    identity = {'text':model_identity(base,'text')}
    if view in ('C0','C1'):
        identity['vision'] = model_identity(base,'vision')
    metadata = dict(kind='a1_cache', config=c, data_config=base, dataset=dataset, split=split,
        view=view, ids=ids, model_identity=identity, device=device_name if view!='Q' else 'copy',
        precision='float32', extraction_batch_size=c['extraction_batch_size'],
        content_layer='last_hidden_state; CLIP before post_layernorm/projection')
    if view=='Q':
        q, _, _, traces, _, qs = q_source(base,dataset,split)
        sources.update(qs)
    elif view in ('C0','C1'):
        root = ROOT/base['independent_feature_root']/dataset/'image'/split
        sources.update(hashes([root/'records.jsonl', root/'run.json']))
        for row in rows:
            sources[str((ROOT/row['image_path']).resolve())] = row['image_sha256']
    out = folder(c,dataset,split,view)
    with artifact(out,metadata,sources) as result:
        if result is None:
            return
        started = time.perf_counter()
        if view=='Q':
            np.save(out/'q0.npy',q,allow_pickle=False)
            write_jsonl(out/'records.jsonl', [dict(id=r['id'],group_id=r['group_id'],
                visible_input=visible(r,'target'), q0_sha256=tensor_hash(torch.from_numpy(q[i])),
                trace=traces[r['id']], status='ok') for i,r in enumerate(rows)])
            result.update(q0_exact_to_both_original_caches=True,n=len(ids))
        else:
            device = resolve_device(device_name)
            seed_everything(42)
            torch.set_num_threads(c['training']['cpu_threads'])
            if device.type=='cuda':
                torch.cuda.reset_peak_memory_stats(device)
            bs = c['extraction_batch_size']
            keys = [r['text'] if view=='T' else r['image_sha256'] for r in rows]
            unique = list(dict.fromkeys(keys)); lookup = {k:i for i,k in enumerate(unique)}
            row_index = np.array([lookup[k] for k in keys],dtype=np.int64)
            np.save(out/'row_index.npy',row_index,allow_pickle=False)
            traces, offsets = [], [0]
            if view=='T':
                tokenizer,model = load_text(base,device)
                model.requires_grad_(False)
                encoded = [text_tokens(tokenizer,t,base['max_text_length']) for t in unique]
                for _,t in encoded:
                    offsets.append(offsets[-1]+len(t['unit_token_indices']))
                raw = np.lib.format.open_memmap(out/'units.npy',mode='w+',dtype='float32',shape=(offsets[-1],768))
                for start in range(0,len(unique),bs):
                    batch = encoded[start:start+bs]
                    padded = tokenizer.pad([x[0] for x in batch],padding=True,return_tensors='pt').to(device)
                    with torch.inference_mode():
                        state = model(**padded).last_hidden_state.float().cpu().numpy()
                    for j,(_,t) in enumerate(batch,start):
                        part = state[j-start,t['unit_token_indices']]
                        if not np.isfinite(part).all():
                            raise FloatingPointError('Nonfinite text states')
                        raw[offsets[j]:offsets[j+1]] = part
                        traces.append(dict(unit_source_index=j,text_sha256=digest(unique[j]),**t))
                    print(f'CACHE {dataset}/{split}/T {min(start+bs,len(unique))}/{len(unique)}',flush=True)
                weights = np.ones(offsets[-1],dtype=np.float32)
            else:
                processor,model = processor_for(base),vision_for(base,device)
                source = {r['image_sha256']:r for r in rows}
                old = {r['visible_input']['image_sha256']:r['pixel_tensor_sha256'] for r in read_jsonl(root/'records.jsonl')}
                offsets = list(range(0,49*(len(unique)+1),49))
                raw = np.lib.format.open_memmap(out/'units.npy',mode='w+',dtype='float32',shape=(offsets[-1],768))
                cls = np.lib.format.open_memmap(out/'cls.npy',mode='w+',dtype='float32',shape=(len(unique),768))
                embeds = np.lib.format.open_memmap(out/'image_embeds.npy',mode='w+',dtype='float32',shape=(len(unique),512))
                weights = np.zeros(offsets[-1],dtype=np.float32)
                for start in range(0,len(unique),bs):
                    tensors,geometries = [],[]
                    for k in unique[start:start+bs]:
                        p = {n:source[k][n] for n in ('image_path','image_sha256')}
                        tensor,g = image_input(p,processor,view)
                        sha = tensor_hash(tensor)
                        if view=='C0' and old[k]!=sha:
                            raise ValueError('C0 pixels differ from original frozen cache trace')
                        tensors.append(tensor); geometries.append(dict(g,pixel_tensor_sha256=sha))
                    with torch.inference_mode():
                        value = model(pixel_values=torch.stack(tensors).to(device))
                        state = value.last_hidden_state.float().cpu().numpy()
                        projected = value.image_embeds.float().cpu().numpy()
                    if state.shape[1:]!=(50,768) or not np.isfinite(state).all() or not np.isfinite(projected).all():
                        raise ValueError('Invalid visual local states')
                    for j,g in enumerate(geometries,start):
                        raw[offsets[j]:offsets[j+1]] = state[j-start,1:]
                        cls[j] = state[j-start,0]; embeds[j] = projected[j-start]
                        weights[offsets[j]:offsets[j+1]] = [u['valid_fraction'] for u in g['units']]
                        traces.append(dict(unit_source_index=j,image_sha256=unique[j],**g))
                    print(f'CACHE {dataset}/{split}/{view} {min(start+bs,len(unique))}/{len(unique)}',flush=True)
                cls.flush(); embeds.flush(); del cls,embeds
            raw.flush(); del raw
            np.save(out/'offsets.npy',np.array(offsets,dtype=np.int64),allow_pickle=False)
            np.save(out/'weights.npy',weights,allow_pickle=False)
            write_jsonl(out/'units.jsonl',traces)
            write_jsonl(out/'records.jsonl',[dict(id=r['id'],group_id=r['group_id'],status='ok',
                unit_source_index=int(row_index[i]), visible_input=visible(r,'text' if view=='T' else 'image'),
                visible_input_hash=digest(visible(r,'text' if view=='T' else 'image'))) for i,r in enumerate(rows)])
            result.update(n=len(ids),unique_content=len(unique),units=offsets[-1],
                gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
        result['seconds'] = time.perf_counter()-started


class Bank:
    """Only one content modality plus q0 reaches a head. Labels loaded elsewhere."""
    def __init__(self,c,base,dataset,split,condition):
        self.condition = condition
        self.reading = condition.split('-')[-1]
        rows,self.ids,self.sources = manifests(base,dataset,split)
        self.groups = [r['group_id'] for r in rows]
        qfolder = folder(c,dataset,split,'Q')
        qm = completed(qfolder,'a1_cache')
        self.q0 = np.load(qfolder/'q0.npy',mmap_mode='r',allow_pickle=False)
        self.sources.update(hashes([qfolder/'run.json']))
        self.sources.update({str(qfolder/k):v for k,v in qm['files_sha256'].items()})
        if self.q0.shape!=(len(self.ids),768) or self.q0.dtype!=np.float32:
            raise ValueError('Invalid q0 bank')
        self.signatures = {'Q':qm['signature']}
        self.meta = {'Q':qm}
        self.raw = None
        self._scope(qm,c,base,dataset,split,'Q')
        if condition!='Q':
            view = 'T' if condition.startswith('T-') else condition.split('-')[1]
            content = folder(c,dataset,split,view)
            m = completed(content,'a1_cache')
            self._scope(m,c,base,dataset,split,view)
            self.signatures[view] = m['signature']; self.meta[view] = m
            self.sources.update(hashes([content/'run.json']))
            self.sources.update({str(content/k):v for k,v in m['files_sha256'].items()})
            self.raw = np.load(content/'units.npy',mmap_mode='r',allow_pickle=False)
            self.offsets = np.load(content/'offsets.npy',allow_pickle=False)
            self.index = np.load(content/'row_index.npy',allow_pickle=False)
            self.weights = np.load(content/'weights.npy',mmap_mode='r',allow_pickle=False)
            self.cls = np.load(content/'cls.npy',mmap_mode='r',allow_pickle=False) if view!='T' else None
            if (self.raw.dtype!=np.float32 or self.raw.shape[1:]!=(768,)
                    or self.offsets[0]!=0 or self.offsets[-1]!=len(self.raw)
                    or np.any(np.diff(self.offsets)<=0) or self.index.shape!=(len(self.ids),)
                    or self.index.min()<0 or self.index.max()>=len(self.offsets)-1
                    or self.weights.shape!=(len(self.raw),)):
                raise ValueError('Invalid local-state bank layout')

    def _scope(self,m,c,base,dataset,split,view):
        expected = dict(config=c,data_config=base,dataset=dataset,split=split,view=view,ids=self.ids)
        if any(m['identity'].get(k)!=v for k,v in expected.items()):
            raise ValueError('Cache scope/ID/config mismatch')

    def __len__(self):
        return len(self.ids)

    def batch(self,indices,device):
        indices = np.asarray(indices,dtype=np.int64)
        out = {'q0':torch.from_numpy(np.array(self.q0[indices])).to(device)}
        if self.raw is not None:
            ix = self.index[indices]
            if self.reading=='Rcls':
                out['cls'] = torch.from_numpy(np.array(self.cls[ix])).to(device)
            else:
                lengths = self.offsets[ix+1]-self.offsets[ix]
                u = np.zeros((len(ix),int(lengths.max()),768),dtype=np.float32)
                w = np.zeros(u.shape[:2],dtype=np.float32)
                for j,k in enumerate(ix):
                    a,b = self.offsets[k:k+2]
                    u[j,:b-a] = self.raw[a:b]; w[j,:b-a] = self.weights[a:b]
                out.update(units=torch.from_numpy(u).to(device),weights=torch.from_numpy(w).to(device))
        return out

    def constant(self):
        return self.q0.mean(axis=0,dtype=np.float64).astype(np.float32)
