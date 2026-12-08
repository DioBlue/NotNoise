"""Bounded train-only engineering verification; never an A1 experiment run."""
from __future__ import annotations

import time

import numpy as np
import torch

from .common import ROOT, file_hash, load_json, model_identity, save_json, seed_everything, visible
from .features import load_text
from .observe import tensor_hash
from .parity_cache import processor_for, vision_for
from .parity_inputs import geometry, image_input, q_source, text_tokens
from .parity_model import Readout
from .parity_protocol import CONDITIONS, code_identity, completed, hashes, verify_sources


def architecture_checks(device):
    seed_everything(42)
    constant=torch.randn(768)
    q=torch.randn(64,768,device=device)
    entries=[]
    for condition in CONDITIONS:
        reading=condition.split('-')[-1]
        seed_everything(42)
        model=Readout(reading,constant).to(device)
        n=126 if condition.startswith('T-') else 49
        units=torch.randn(64,n,768,device=device)
        weights=torch.ones(64,n,device=device);weights[:,-2:]=0
        batch=dict(q0=q)
        if reading=='Rcls':batch['cls']=units[:,0]
        elif reading!='Q':batch.update(units=units,weights=weights)
        model.eval()
        with torch.no_grad():
            first=model(**batch);second=model(**batch)
            if not torch.equal(first['logits'],second['logits']):raise AssertionError('Determinism failed')
            order=torch.arange(63,-1,-1,device=device)
            permuted={k:v[order] for k,v in batch.items()}
            reordered=model(**permuted)['logits'][order]
            error=float((reordered-first['logits']).abs().max())
            if error>2e-6:raise AssertionError('Batch order dependence')
            if reading not in ('Q','Rcls'):
                altered={**batch,'units':units.clone()};altered['units'][:,-2:]=10000
                if not torch.equal(first['logits'],model(**altered)['logits']):raise AssertionError('Padding leaked into readout')
        model.train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        before={k:v.detach().clone() for k,v in model.named_parameters()}
        start=time.perf_counter()
        loss=torch.nn.functional.cross_entropy(model(**batch)['logits'],torch.arange(64,device=device)%3)
        loss.backward()
        gradients={k:float(v.grad.norm()) if v.grad is not None else None for k,v in model.named_parameters()}
        if any(v is None or not np.isfinite(v) or v<=0 for v in gradients.values()):raise AssertionError('Unused/nonfinite parameter path')
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True));optimizer.step()
        if any(torch.equal(before[k],v) for k,v in model.named_parameters()):raise AssertionError('Parameter did not update in synthetic check')
        if not torch.equal(model.constant_q.cpu(),constant) or 'constant_q' in dict(model.named_parameters()):raise AssertionError('Frozen query moved')
        entries.append(dict(condition=condition,actual_batch=64,units=n,parameters=sum(p.numel() for p in model.parameters()),
            synthetic_CE=float(loss.detach()),grad_norm=norm,gradient_norms=gradients,step_seconds=time.perf_counter()-start,
            same_input_exact=True,batch_order_max_error=error,padding_excluded=True))
    seed_everything(42);rq=Readout('Rq',constant).to(device)
    seed_everything(42);rc=Readout('Rconst',constant).to(device)
    if any(not torch.equal(rq.state_dict()[k],v) for k,v in rc.state_dict().items()):raise AssertionError('Rq/Rconst initialization differs')
    rq.eval();rc.eval()
    u=torch.randn(1,49,768,device=device).expand(2,-1,-1);w=torch.ones(2,49,device=device)
    with torch.no_grad():
        qq=constant.to(device).expand(2,-1)
        if not torch.equal(rq(qq,u,w)['logits'],rc(qq,u,w)['logits']):raise AssertionError('Query substitution semantics')
        varying=q[:2]
        a,b=rc(varying,u,w),rq(varying,u,w)
        if not torch.allclose(a['reading_weights'][0],a['reading_weights'][1],atol=2e-6,rtol=0):raise AssertionError('Rconst query depends on target')
        if torch.equal(a['logits'][0],a['logits'][1]):raise AssertionError('Rconst discarded final real q')
        if torch.equal(b['reading_weights'][0],b['reading_weights'][1]):raise AssertionError('Rq ignores target')
    return entries


def engineering(c,base,device_name='cuda'):
    device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    completed(ROOT/c['audit_root'],'a0_audit',current_code=False)
    receipt_path=ROOT/c['resource_receipt']
    if receipt_path.exists():
        old=load_json(receipt_path)
        if (old.get('status')!='passed' or old.get('config')!=c or old.get('code')!=code_identity()
                or old.get('device')!=device_name):
            raise ValueError('Engineering receipt differs; preserve it and use a new receipt/config path')
        verify_sources(old['sources_sha256'])
        print('Reusing verified engineering receipt; no new model computation',flush=True)
        return
    seed_everything(42);torch.set_num_threads(4)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    sources={};checks=[];start=time.perf_counter()
    processor=processor_for(base)
    model=vision_for(base,device)
    # Actual extraction batch size, synthetic pixels only; no scientific examples/labels.
    with torch.inference_mode():
        synthetic_pixels=torch.zeros(c['extraction_batch_size'],3,224,224,device=device)
        synthetic_visual=model(pixel_values=synthetic_pixels)
        if not torch.isfinite(synthetic_visual.last_hidden_state).all():raise AssertionError('Extraction batch32 failed')
        checks.append(dict(view='synthetic_visual_extraction_resource',actual_batch=c['extraction_batch_size'],
            shape=list(synthetic_visual.last_hidden_state.shape)))
    del synthetic_pixels,synthetic_visual
    for ds in c['datasets']:
        q,rows,ids,qt,it,qs=q_source(base,ds,'train');sources.update(qs)
        selected=rows[:2]
        for coverage in ('C0','C1'):
            pixels=[]
            for r in selected:
                p={k:r[k] for k in ('image_path','image_sha256')}
                tensor,g=image_input(p,processor,coverage);pixels.append(tensor)
                sources[str((ROOT/r['image_path']).resolve())]=r['image_sha256']
                if coverage=='C0' and tensor_hash(tensor)!=it[r['id']]['pixel_tensor_sha256']:raise AssertionError('C0 pixels mismatch')
                mat=np.array(g['original_to_canvas'])@np.array(g['canvas_to_original'])
                if not np.allclose(mat,np.eye(3),atol=1e-10):raise AssertionError('Geometry inverse')
                if abs(sum(x['valid_fraction'] for x in g['units'])*1024-g['valid_canvas_area_fraction']*224**2)>1e-7:raise AssertionError('Patch area mismatch')
            batch=torch.stack(pixels).to(device)
            with torch.inference_mode():
                value=model(pixel_values=batch);repeat=model(pixel_values=batch)
            error=float((value.last_hidden_state-repeat.last_hidden_state).abs().max())
            if error!=0:raise AssertionError('Vision repeat differs')
            entry=dict(dataset=ds,coverage=coverage,ids=[r['id'] for r in selected],shape=list(value.last_hidden_state.shape),repeat_error=error)
            if coverage=='C0':
                from .joint_features import verified
                x,xids,_,_=verified(base,ROOT/base['independent_feature_root']/ds/'image/train',ds,'image','train')
                lookup={k:i for i,k in enumerate(xids)}
                old=np.stack([x[lookup[r['id']],768:] for r in selected])
                delta=float(np.max(np.abs(value.image_embeds.cpu().numpy()-old)))
                if delta>5e-5:raise AssertionError(f'Original image embedding mismatch {delta}')
                entry['old_image_embeds_max_error']=delta
            checks.append(entry)
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    tokenizer,model=load_text(base,device);model.requires_grad_(False)
    with torch.inference_mode():
        synthetic_ids=torch.full((c['extraction_batch_size'],128),tokenizer.unk_token_id,dtype=torch.long,device=device)
        synthetic_text=model(input_ids=synthetic_ids,attention_mask=torch.ones_like(synthetic_ids)).last_hidden_state
        if not torch.isfinite(synthetic_text).all():raise AssertionError('Text extraction batch32 failed')
        checks.append(dict(view='synthetic_text_extraction_resource',actual_batch=c['extraction_batch_size'],
            shape=list(synthetic_text.shape)))
    del synthetic_ids,synthetic_text
    for ds in c['datasets']:
        q,rows,ids,qt,it,qs=q_source(base,ds,'train')
        texts=[r['text'] for r in rows[:2]]
        entries=[text_tokens(tokenizer,t) for t in texts]
        batch=tokenizer.pad([e[0] for e in entries],return_tensors='pt').to(device)
        with torch.inference_mode():
            a=model(**batch).last_hidden_state;b=model(**batch).last_hidden_state
        if not torch.equal(a,b):raise AssertionError('Text repeat differs')
        checks.append(dict(dataset=ds,view='late_text',ids=ids[:2],shape=list(a.shape),repeat_error=0,
            token_lengths=[len(e[0]['input_ids']) for e in entries],target_prepended=False))
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    architecture=architecture_checks(device)
    verify_sources(sources)
    receipt=dict(status='passed',config=c,code=code_identity(),device=device_name,
        gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        model_identity={k:model_identity(base,k) for k in ('text','vision')},
        real_checks=checks,synthetic_head_checks=architecture,real_backbone_optimizer_steps=0,
        synthetic_optimizer_steps=len(architecture),actual_head_batch=64,precision='float32',
        peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
        seconds=time.perf_counter()-start,sources_sha256=sources,
        no_formal_cache_or_training=True)
    path=ROOT/c['resource_receipt']
    if path.exists():
        raise FileExistsError('Preserve previous engineering receipt; use a new receipt path in a new config')
    save_json(path,receipt)
    print(f'Engineering checks passed; receipt={path}; no A1 experiment started',flush=True)
