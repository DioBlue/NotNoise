"""Read-only data checks and isolated synthetic resource/gradient checks. No research training."""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from .anchors import labels_for,pair
from .common import ROOT,config,file_hash,load_json,save_json,seed_everything
from .ft_protocol import budget,code_identity,protocol,receipt_identity,safe_output


def check_data(c,base):
    records=[]
    for ds in base['datasets']:
        groups={}
        for split in ('train','dev','test'):
            x,ids,rows,sig,sources=pair(base,ds,split)
            y,_=labels_for(base,ds,split,ids)
            groups[split]={r['group_id'] for r in rows}
            records.append(dict(dataset=ds,split=split,n=len(ids),classes=np.bincount(y,minlength=3).tolist(),
                                shape=list(x.shape),budget=budget(len(ids),c) if split=='train' else None))
        if any(groups[a]&groups[b] for a,b in [('train','dev'),('train','test'),('dev','test')]):
            raise ValueError('Source groups overlap across splits')
    return records


def encoding_check(c,base,device):
    """Two train inputs per dataset, eval only, including independently encoded q."""
    from transformers import AutoTokenizer
    from .finetune import make_model
    from .ft_data import Inputs
    from .ft_model import masked_mean
    model=make_model(base,c,'U','J',np.zeros(2048,np.float32),np.ones(2048,np.float32),42,device)
    model.eval(); result=[]
    tokenizer=AutoTokenizer.from_pretrained(ROOT/base['models']['text'],local_files_only=True,use_fast=True)
    for ds in base['datasets']:
        data=Inputs(base,c,ds,'train','U','J',42)
        n=min(2,len(data)); indices=list(range(n))
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            t,v=model.encode(data.batch(indices,device))
            encoded=tokenizer([data.rows[i]['target'] for i in indices],padding=True,
                              return_special_tokens_mask=True,return_tensors='pt')
            special=encoded.pop('special_tokens_mask').to(device)
            encoded={k:v.to(device) for k,v in encoded.items()}
            q=masked_mean(model.text(**encoded).last_hidden_state,encoded['attention_mask'],special)
        pairs={'text':(t.cpu().numpy(),data.x[:n,:768]),'image':(v.cpu().numpy(),data.x[:n,768:]),
               'q0':(q.cpu().numpy(),data.x[:n,768:1536])}
        errors={}
        for name,(a,b) in pairs.items():
            errors[name]=float(np.max(np.abs(a-b)))
            if not np.allclose(a,b,atol=5e-5,rtol=5e-5): raise ValueError(f'Initial encoding mismatch {ds}/{name}: {errors[name]}')
        result.append(dict(dataset=ds,ids=data.ids[:n],max_abs_error=errors,atol=5e-5,rtol=5e-5,q0_hash=data.q_hash))
    del model,data
    gc.collect(); torch.cuda.empty_cache()
    return result


def synthetic_batch(batch_size,device,length=128):
    ids=torch.randint(4,1000,(batch_size,length),device=device)
    ids[:,0]=0; ids[:,-1]=2
    special=torch.zeros_like(ids); special[:,0]=special[:,-1]=1
    return dict(features=torch.randn(batch_size,2048,device=device),input_ids=ids,
                attention_mask=torch.ones_like(ids),special_mask=special,
                pixel_values=torch.randn(batch_size,3,224,224,device=device))


def resource_check(c,base):
    from .finetune import make_model
    from .ft_model import gradient_audit,loss_for,optimizer_for
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required; no CPU fallback')
    device=torch.device('cuda'); torch.set_num_threads(c['training']['cpu_threads']);seed_everything(42)
    path=safe_output(ROOT/c['resource_receipt'])
    identity=receipt_identity(c,base)
    if path.exists():
        previous=load_json(path)
        if previous.get('status')=='passed':
            if previous.get('identity')!=identity:
                raise ValueError('Preserve passed receipt: choose a new receipt path for the changed protocol')
            print(f'Reusing verified passed engineering receipt: {path}; no repeated forward/backward')
            return
    report=dict(status='started',identity=identity,scope='engineering_only',
        research_training=False,optimization_inputs='synthetic tokens/pixels/labels only; discarded weights',
        real_input_use='two train records per dataset for initial eval encoding parity only',conditions=[])
    save_json(path,report)
    try:
        report['encoding']=encoding_check(c,base,device)
        for condition in ('J','C-A50','F-full'):
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            model=make_model(base,c,'U',condition,np.zeros(2048,np.float32),np.ones(2048,np.float32),42,device)
            optimizer=optimizer_for(model,c);model.train()
            batch=synthetic_batch(c['training']['batch_size'],device)
            q0=batch['features'][:,768:1536].clone()
            labels=torch.arange(c['training']['batch_size'],device=device)%3
            start=time.perf_counter()
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                with sdpa_kernel(SDPBackend.MATH):
                    out=model(batch);loss,parts=loss_for(condition,c,out,labels,step+1);loss.backward()
                grads=gradient_audit(model)
                if any(v<=0 for v in grads.values()): raise ValueError('No gradient in expected trainable group')
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            if not torch.equal(q0,batch['features'][:,768:1536]): raise ValueError('Synthetic q0 mutated')
            torch.cuda.synchronize()
            report['conditions'].append(dict(condition=condition,real_batch=c['training']['batch_size'],
                micro_batch=c['training']['batch_size'],optimizer_steps=2,length=128,resolution=[224,224],
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                seconds=time.perf_counter()-start,gradient_groups=grads,q0_unchanged=True))
            save_json(path,report)
            print(f'Engineering check passed: U/{condition}, real batch {c["training"]["batch_size"]}',flush=True)
            del model,optimizer,batch,out,loss,parts,labels,q0
        report['status']='passed'
        report['represented_conditions']='U-T/V,H-J/F fit within U-J/C/F scope; A10 shares A50 shapes; no accumulation'
        save_json(path,report)
    except BaseException as exc:
        report.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        save_json(path,report)
        raise
    finally:
        gc.collect();torch.cuda.empty_cache()
    print(f'Complete resource/encoding receipt: {path}; no research checkpoint saved')


def dispatch(args):
    c,base=protocol(args.config)
    if args.command=='check':
        records=check_data(c,base)
        for row in records: print(row)
        print('Read-only data/cache/label/split checks passed; no inference or optimization')
    elif args.command=='resource-check': resource_check(c,base)
    elif args.command=='config-batch':
        p=(ROOT/args.output).resolve()
        if p.exists() or not p.is_relative_to((ROOT/'configs').resolve()): raise ValueError('Choose a NEW file inside configs')
        raw=config(args.config);b=args.batch_size
        raw['training'].update(batch_size=b,micro_batch_size=b)
        raw.update(runs_root=f'runs/encoder_ft_v1/b{b}',feature_root=f'cache/features/encoder_ft_v1/b{b}',
                   resource_receipt=f'reports/encoder_ft_resource_b{b}.json')
        save_json(p,raw); print(f'Wrote {p}; choose this FT_CONFIG and repeat resource-check. Old results unchanged.')
