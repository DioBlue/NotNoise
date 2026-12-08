"""Manual staged FT-v1 training, selected-checkpoint inference and adapted feature export."""
from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn.attention import SDPBackend, sdpa_kernel

from .anchors import (SELECTION, check_hashes, file_manifest, finite_output, labels_for,
                      normalizer, prediction_rows, save_outputs)
from .common import (ROOT, append_jsonl, digest, file_hash, finish_run, load_json, save_json,
                     seed_everything, resolve_device, write_jsonl)
from .evaluate import metrics
from .ft_data import Inputs
from .ft_model import (EncoderExperiment, gradient_audit, load_encoders, loss_for,
                       optimizer_for, weighted_parts)
from .ft_protocol import (CONDITIONS, budget, canonical, completed, folder, methods,
                          protocol, require_receipt, run_context)
from .run_logging import TrainingLog


def make_model(base,c,block,condition,mean,std,seed,device):
    seed_everything(seed)
    text,vision=load_encoders(base,block,condition,c['gradient_checkpointing'])
    # Independent head initialization: loading a backbone must not consume its RNG.
    seed_everything(seed)
    return EncoderExperiment(block,condition,c,mean,std,text,vision).to(device)


def cpu_state(model):
    return {k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()}


def evaluate(model,data,c,device,epoch,labels=None):
    model.eval()
    collected,blocks={},[]
    bs=c['training']['batch_size']
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        for start in range(0,len(data),bs):
            stop=min(start+bs,len(data))
            out=model(data.batch(range(start,stop),device))
            finite_output(out)
            for k,v in out.items(): collected.setdefault(k,[]).append(v.cpu().numpy())
            if labels is not None:
                y=torch.as_tensor(labels[start:stop],device=device)
                loss,parts=loss_for(model.condition,c,out,y,epoch)
                values={k:float(v) for k,v in parts.items()}
                values.update(total=float(loss),predictive_nll=float(torch.nn.functional.nll_loss(out['log_probabilities'],y)))
                if not all(math.isfinite(v) for v in values.values()): raise FloatingPointError('Nonfinite eval objective')
                blocks.append(dict(start=start,stop=stop,n=stop-start,components=values))
    arrays={k:np.concatenate(v) for k,v in collected.items()}
    report=None
    if labels is not None:
        report=dict(components={k:sum(b['n']*b['components'][k] for b in blocks)/len(data) for k in blocks[0]['components']},
                    blocks=blocks,metrics=metrics(labels,arrays['probabilities'].argmax(-1)))
    return arrays,report


def fit(model,train,y,dev,dy,c,seed,device,out,logger):
    """Only train and dev. One actual statistical batch per optimizer update."""
    t=c['training']; planned=budget(len(train),c)
    optimizer=optimizer_for(model,c)
    names={id(p):name for name,p in model.named_parameters()}
    save_json(out/'parameters.json',dict(q_policy='immutable_cached_q0_not_an_nn_parameter',
        trainable=[dict(name=n,shape=list(p.shape),numel=p.numel()) for n,p in model.named_parameters() if p.requires_grad],
        optimizer_groups=[dict(name=g['name'],lr=g['lr'],weight_decay=g['weight_decay'],parameters=[names[id(p)] for p in g['params']]) for g in optimizer.param_groups],
        shared_latent_encoder=model.condition=='F-full',text_trainable=model.text is not None,
        vision_trainable=model.vision is not None,normalization='fixed_train_only_affine'))
    save_file(cpu_state(model.backend),out/'initial_backend.safetensors')
    np.savez(out/'normalizer.npz',mean=model.mean.cpu().numpy(),std=model.std.cpu().numpy())
    generator=torch.Generator().manual_seed(seed)
    loader=torch.utils.data.DataLoader(torch.arange(len(train)),batch_size=t['batch_size'],
                shuffle=True,generator=generator,num_workers=0,drop_last=False)
    best_key=None; best_epoch=0; step_total=seen=stale=0
    started=time.perf_counter()
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    logger.message(f'START {model.block}/{model.condition} seed={seed} train={len(train)} dev={len(dev)} '
                   f'real=micro=update_batch={t["batch_size"]} accumulation=1 epochs={t["epochs"]} q0=FROZEN')
    with (out/'loss_components.jsonl').open('x',encoding='utf-8') as loss_log, (out/'loss_components.csv').open('x',encoding='utf-8',newline='') as loss_csv, (out/'batch_audit.jsonl').open('x',encoding='utf-8') as audit:
        writer=None
        try:
            for epoch in range(1,t['epochs']+1):
                epoch_start=time.perf_counter(); model.train()
                total=hits=count=window_loss=window_hits=window_n=0
                sums={}; visited=[]
                for step,indices in enumerate(loader,1):
                    start=time.perf_counter(); index=indices.tolist(); visited.extend(index)
                    batch=train.batch(index,device)
                    by=torch.as_tensor(y[index],device=device)
                    optimizer.zero_grad(set_to_none=True)
                    with sdpa_kernel(SDPBackend.MATH):
                        result=model(batch); finite_output(result)
                        loss,parts=loss_for(model.condition,c,result,by,epoch)
                        weighted=weighted_parts(model.condition,c,parts)
                        values={k:float(v.detach()) for k,v in parts.items()}
                        value=float(loss.detach())
                        if not all(math.isfinite(v) for v in [value,*values.values()]): raise FloatingPointError('Nonfinite train objective')
                        loss.backward()
                    group_norms=gradient_audit(model)
                    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),t['gradient_clip_norm'],error_if_nonfinite=True))
                    optimizer.step()
                    n=len(index); correct=int((result['probabilities'].detach().argmax(-1)==by).sum())
                    step_total+=1; seen+=n; count+=n; hits+=correct
                    total+=n*value; window_loss+=n*value; window_hits+=correct; window_n+=n
                    for k,v in values.items(): sums[k]=sums.get(k,0.)+n*v
                    duration=time.perf_counter()-start
                    display=step_total%t['log_every_steps']==0 or step==len(loader)
                    rates={g['name']:g['lr'] for g in optimizer.param_groups}
                    logger.step(dict(global_step=step_total,epoch=epoch,step_in_epoch=step,steps_in_epoch=len(loader),
                        batch_size=n,samples_seen=seen,loss=value,batch_accuracy=correct/n,window_loss=window_loss/window_n,
                        window_accuracy=window_hits/window_n,window_samples=window_n,epoch_loss_so_far=total/count,
                        learning_rate=t['head_lr'],grad_norm_before_clip=norm,gradient_clipped=norm>t['gradient_clip_norm'],
                        step_seconds=duration,elapsed_seconds=time.perf_counter()-started,samples_per_second=n/max(duration,1e-12),
                        batch_indices=index),display)
                    component=dict(global_step=step_total,epoch=epoch,batch_size=n,total=value,**values,
                        **{'weighted_'+k:float(v.detach()) for k,v in weighted.items()})
                    append_jsonl(loss_log,component)
                    if writer is None: writer=csv.DictWriter(loss_csv,fieldnames=list(component)); writer.writeheader()
                    writer.writerow(component); loss_csv.flush()
                    append_jsonl(audit,dict(global_step=step_total,epoch=epoch,ids=[train.ids[i] for i in index],
                        group_ids=[train.rows[i]['group_id'] for i in index],real_batch=n,micro_batch=n,update_batch=n,
                        accumulation=1,optimizer_lrs=rates,grad_norms_before_clip=group_norms,
                        q0_hash=train.q_hash,peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None))
                    if display:
                        logger.message('LR '+str(rates)+' COMPONENTS '+' '.join(f'{k}={v:.6f}' for k,v in values.items()))
                        window_loss=window_hits=window_n=0
                if sorted(visited)!=list(range(len(train))) or count!=len(train): raise RuntimeError('Epoch coverage differs')
                ta,tr=evaluate(model,train,c,device,epoch,y)
                da,dr=evaluate(model,dev,c,device,epoch,dy)
                for split,data,arrays,report in [('train',train,ta,tr),('dev',dev,da,dr)]:
                    write_jsonl(out/f'{split}_by_epoch/epoch_{epoch:02d}.jsonl',prediction_rows(data.ids,arrays,model.condition,epoch))
                    save_json(out/f'{split}_by_epoch/epoch_{epoch:02d}.loss.json',report)
                # Save small diagnostic states, not fifteen copies of large backbones.
                np.savez_compressed(out/f'dev_by_epoch/epoch_{epoch:02d}.states.npz',ids=np.array(dev.ids),**da)
                dn=dr['components']['predictive_nll']; tn=tr['components']['predictive_nll']
                key=(dr['metrics']['macro_f1'],-dn)
                improved=best_key is None or key>best_key
                if improved:
                    best_key,best_epoch,stale=key,epoch,0
                    save_file(cpu_state(model),out/'model.safetensors')
                    save_outputs(out/'selected_train',train.ids,ta,model.condition,epoch)
                    save_outputs(out/'selected_dev',dev.ids,da,model.condition,epoch)
                else: stale+=1
                logger.epoch(dict(epoch=epoch,global_step=step_total,train_loss=total/count,train_accuracy=hits/count,
                    train_eval_loss=tn,train_eval_accuracy=tr['metrics']['accuracy'],dev_loss=dn,dev=dr['metrics'],
                    dev_minus_train_eval_loss=dn-tn,learning_rate=t['head_lr'],is_best=improved,best_epoch=best_epoch,
                    stale_epochs=stale,epoch_seconds=time.perf_counter()-epoch_start,elapsed_seconds=time.perf_counter()-started,
                    train_online_components={k:v/count for k,v in sums.items()},train_eval_components=tr['components'],dev_components=dr['components']))
                # Recovery material is complete. CLI reruns restart; no undocumented automatic resume.
                state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,steps=step_total,
                    samples_seen=seen,loader_rng=generator.get_state(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    numpy_rng=np.random.get_state(),python_rng=random.getstate(),best_key=best_key,best_epoch=best_epoch)
                torch.save(state,out/'last.pt.tmp'); (out/'last.pt.tmp').replace(out/'last.pt')
                del ta,da,state
        except BaseException as exc:
            save_json(out/'failure_context.json',dict(epoch=locals().get('epoch'),last_completed_step=step_total,
                current_ids=[train.ids[i] for i in locals().get('index',[])],error_type=type(exc).__name__,error=str(exc)))
            raise
    if step_total!=planned['planned_steps'] or seen!=planned['planned_samples_seen']: raise RuntimeError('Budget mismatch')
    return dict(best_epoch=best_epoch,completed_epochs=t['epochs'],completed_steps=step_total,samples_seen=seen,
        parameters=sum(p.numel() for p in model.parameters()),budget=planned,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)


def validate_args(c,base,args):
    if args.dataset not in base['datasets'] or args.seed not in c['seeds']: raise ValueError('Dataset/seed not registered')
    if args.condition not in methods(args.block): raise ValueError('Condition not in block')


def production_device(value):
    device=resolve_device(value)
    if device.type!='cuda': raise ValueError('Production FT stages use the verified CUDA protocol; no silent CPU fallback')
    return device


def train(args):
    c,base=protocol(args.config); validate_args(c,base,args)
    block,condition=canonical(args.block,args.condition)
    if (block,condition)!=(args.block,args.condition) or (block=='F0' and c['training']['batch_size']==64):
        from .ft_summary import read_run
        read_run(c,base,args.dataset,block,condition,args.seed,'dev')
        print(f'Verified alias/preserved F0: {folder(c,args.dataset,block,condition,args.seed)}; no repeated training')
        return
    device=production_device(args.device)
    sources=require_receipt(c,base)
    torch.set_num_threads(c['training']['cpu_threads'])
    data=Inputs(base,c,args.dataset,'train',block,condition,args.seed)
    dev=Inputs(base,c,args.dataset,'dev',block,condition,args.seed)
    y,ls=labels_for(base,args.dataset,'train',data.ids); dy,dls=labels_for(base,args.dataset,'dev',dev.ids)
    if set(y)!={0,1,2}: raise ValueError('Full training split must contain all three classes')
    if data.signatures!=dev.signatures or data.upstream!=dev.upstream: raise ValueError('Train/dev frontend differs')
    if set(r['group_id'] for r in data.rows)&set(r['group_id'] for r in dev.rows): raise ValueError('Train/dev groups overlap')
    sources.update({**data.sources,**dev.sources,**ls,**dls})
    for p in [args.config,c['baseline_config'],c['anchor_config']]: sources[str((ROOT/p).resolve())]=file_hash(ROOT/p)
    metadata=dict(kind='ft_training',config=c,data_config=base,block=block,condition=condition,dataset=args.dataset,
        seed=args.seed,device=str(device),train_ids=data.ids,dev_ids=dev.ids,sources_sha256=sources,
        encoder_signatures=data.signatures,selection=SELECTION,upstream=data.upstream,
        planned_budget=budget(len(data),c),q_hashes=dict(train=data.q_hash,dev=dev.q_hash),
        gpu_name=torch.cuda.get_device_name(device),deterministic=True,tf32=False,sdpa_backend='math')
    mean,std=normalizer(data.x)
    out=folder(c,args.dataset,block,condition,args.seed)/'train'
    with run_context(out,metadata) as (out,run):
        model=make_model(base,c,block,condition,mean,std,args.seed,device)
        # Best weights plus last optimizer/model and atomic temporary replacement.
        reserve=6*sum(p.numel()*p.element_size() for p in model.parameters())+1024**3
        if shutil.disk_usage(out).free<reserve:
            raise OSError(f'Insufficient free disk for best/last/atomic checkpoints; need {reserve/1024**3:.1f} GiB free')
        for phase,pack in [('train',data),('dev',dev)]: write_jsonl(out/f'{phase}_inputs.jsonl',pack.records())
        with TrainingLog(out) as logger: result=fit(model,data,y,dev,dy,c,args.seed,device,out,logger)
        save_json(out/'budget.json',dict(**result['budget'],completed_steps=result['completed_steps'],samples_seen=result['samples_seen'],
             upstream=data.upstream,additional_frontend_selections=2 if block=='S' else 0))
        check_hashes(sources)
        finish_run(out,run,**result,files_sha256=file_manifest(out))


def load_selected(path,device):
    run=completed(path)
    if run['kind']!='ft_training': raise ValueError('Expected FT training checkpoint')
    with np.load(Path(path)/'normalizer.npz',allow_pickle=False) as n:
        model=make_model(run['data_config'],run['config'],run['block'],run['condition'],n['mean'],n['std'],run['seed'],device)
    model.load_state_dict(load_file(Path(path)/'model.safetensors'),strict=True)
    return model,run


def predict(args):
    c,base=protocol(args.config); validate_args(c,base,args)
    block,condition=canonical(args.block,args.condition)
    if block=='F0' and c['training']['batch_size']==64:
        from .ft_summary import read_run
        read_run(c,base,args.dataset,block,condition,args.seed,'test')
        print('Verified existing frozen test; no repeated inference'); return
    path=folder(c,args.dataset,block,condition,args.seed)/'train'
    device=production_device(args.device); torch.set_num_threads(c['training']['cpu_threads'])
    run=completed(path)
    if run['config']!=c or run['data_config']!=base: raise ValueError('Checkpoint protocol differs')
    data=Inputs(base,c,args.dataset,'test',block,condition,args.seed)
    if data.signatures!=run['encoder_signatures'] or data.upstream!=run['upstream']: raise ValueError('Test frontend differs')
    sources={**data.sources,str(path/'run.json'):file_hash(path/'run.json'),str(path/'model.safetensors'):file_hash(path/'model.safetensors')}
    meta=dict(kind='ft_prediction',config=c,data_config=base,dataset=args.dataset,block=block,condition=condition,seed=args.seed,
        split='test',planned_ids=data.ids,checkpoint=str(path),best_epoch=run['best_epoch'],sources_sha256=sources,
        device=str(device),precision='float32',sdpa_backend='math')
    out=path.parent/'test'
    if out.exists() and load_json(out/'run.json').get('status')=='complete':
        old=completed(out)
        if any(old.get(k)!=v for k,v in meta.items()): raise ValueError('Existing test belongs to another checkpoint')
        print('Reusing verified complete FT test; no inference'); return
    with run_context(out,meta) as (out,new):
        model,_=load_selected(path,device)
        arrays,_=evaluate(model,data,c,device,run['best_epoch'])  # No test labels read.
        save_outputs(out,data.ids,arrays,condition,run['best_epoch'])
        write_jsonl(out/'inputs.jsonl',data.records())
        check_hashes(sources); finish_run(out,new,files_sha256=file_manifest(out))


def bank(args):
    c,base=protocol(args.config)
    if args.dataset not in base['datasets'] or args.seed not in c['seeds']: raise ValueError('Dataset/seed not registered')
    device=production_device(args.device); torch.set_num_threads(c['training']['cpu_threads'])
    upstream={}; sources={}
    for condition in ('T','V'):
        path=folder(c,args.dataset,'U',condition,args.seed)/'train'
        r=completed(path)
        if r['config']!=c or r['data_config']!=base or r['condition']!=condition: raise ValueError('Upstream protocol differs')
        upstream[condition]=dict(path=str(path),run_sha256=file_hash(path/'run.json'),model_sha256=file_hash(path/'model.safetensors'),
                best_epoch=r['best_epoch'],budget=r['budget'],completed_steps=r['completed_steps'],samples_seen=r['samples_seen'])
        sources.update({str(path/'run.json'):file_hash(path/'run.json'),str(path/'model.safetensors'):file_hash(path/'model.safetensors')})
    # Input sources are bound before deciding whether a cache can be reused.
    packs={k:Inputs(base,c,args.dataset,args.split,'U',k,args.seed) for k in ('T','V')}
    if packs['T'].ids!=packs['V'].ids: raise ValueError('Bank branch ID mismatch')
    for p in packs.values(): sources.update(p.sources)
    meta=dict(kind='ft_feature_bank',config=c,data_config=base,dataset=args.dataset,split=args.split,seed=args.seed,
              planned_ids=packs['T'].ids,upstream=upstream,sources_sha256=sources,
              device=str(device),precision='float32',sdpa_backend='math')
    out=ROOT/c['feature_root']/args.dataset/f's{args.seed}'/args.split
    if out.exists() and load_json(out/'run.json').get('status')=='complete':
        r=completed(out)
        if any(r.get(k)!=v for k,v in meta.items()): raise ValueError('Feature bank differs from selected upstream')
        print('Reusing verified adapted feature bank; no inference'); return
    with run_context(out,meta) as (out,new):
        arrays={}
        for condition,data in packs.items():
            model,_=load_selected(upstream[condition]['path'],device); model.eval()
            values=[]
            with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
                for start in range(0,len(data),c['training']['batch_size']):
                    pair=model.encode(data.batch(range(start,min(start+c['training']['batch_size'],len(data))),device))
                    values.append(pair[0 if condition=='T' else 1].cpu().numpy())
            arrays[condition]=np.concatenate(values)
            del model
            if device.type=='cuda': torch.cuda.empty_cache()
        x=np.concatenate((arrays['T'],arrays['V']),axis=1)
        if not np.isfinite(x).all() or not np.array_equal(x[:,768:1536],packs['V'].x[:,768:1536]):
            raise ValueError('Invalid features or changed q0')
        np.savez_compressed(out/'features.npz',ids=np.array(packs['T'].ids),features=x)
        check_hashes(sources); finish_run(out,new,files_sha256=file_manifest(out))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('train','predict','bank','check','resource-check','config-batch','summary'):
        s=sub.add_parser(name); s.add_argument('--config',default='configs/encoder_ft.json')
        if name in ('train','predict','bank'):
            s.add_argument('--dataset',required=True); s.add_argument('--seed',type=int,required=True)
            s.add_argument('--device',default='cuda',choices=['cuda','cpu'])
        if name in ('train','predict'):
            s.add_argument('--block',required=True,choices=['F0','S','H','U'])
            s.add_argument('--condition',required=True,choices=CONDITIONS)
        if name=='bank': s.add_argument('--split',required=True,choices=['train','dev','test'])
        if name=='config-batch':
            s.add_argument('--batch-size',required=True,type=int,choices=[64,32,16]); s.add_argument('--output',required=True)
        if name=='summary':
            s.add_argument('--blocks',nargs='+',default=['F0','S','H','U']); s.add_argument('--split',required=True,choices=['dev','test'])
            s.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command in ('train','predict','bank'): globals()[a.command](a)
    elif a.command=='summary':
        from .ft_summary import main as summarize
        summarize(a)
    else:
        from .ft_checks import dispatch
        dispatch(a)


if __name__=='__main__': main()
