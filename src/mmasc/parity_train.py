"""Manual 15-epoch frozen-state head fitting and separately gated test inference."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .anchors import labels_for, prediction_rows
from .common import (ROOT, LABELS, digest, load_json, resolve_device, save_json,
                     seed_everything, write_jsonl)
from .evaluate import metrics
from .parity_cache import Bank
from .parity_model import Readout
from .parity_protocol import (CONDITIONS, SELECTION, artifact, code_identity, completed,
                              hashes, require_all_trained, run_path, validate_training)
from .run_logging import TrainingLog


def state_dict(model):
    return {k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()}


def evaluate(model,bank,device,batch_size,labels=None,state_folder=None):
    model.eval()
    parts, index = {}, []
    if state_folder:
        state_folder.mkdir(parents=True,exist_ok=False)
    with torch.inference_mode():
        for start in range(0,len(bank),batch_size):
            indices = np.arange(start,min(start+batch_size,len(bank)))
            batch = bank.batch(indices,device)
            out = model(**batch)
            if any(not torch.isfinite(v).all() for v in out.values()):
                raise FloatingPointError('Nonfinite evaluation output')
            for k in ('logits','probabilities','log_probabilities'):
                parts.setdefault(k,[]).append(out[k].cpu().numpy())
            if state_folder:
                arrays = {k:v.cpu().numpy() for k,v in out.items()}
                if 'weights' in batch:
                    arrays['valid_weights'] = batch['weights'].cpu().numpy()
                name = f'batch_{start:06d}.npz'
                np.savez_compressed(state_folder/name,ids=np.array(bank.ids[start:start+len(indices)]),**arrays)
                index.append(dict(file=name,start=start,stop=start+len(indices),
                    note='Raw units/q0 and source coordinates are referenced by cache signatures; padding is masked'))
    arrays = {k:np.concatenate(v) for k,v in parts.items()}
    if state_folder:
        save_json(state_folder/'index.json',dict(batches=index,cache_signatures=bank.signatures,
            semantics='reading weights, not causal evidence',class_order=list(LABELS)))
    report = None
    if labels is not None:
        report = dict(metrics=metrics(labels,arrays['probabilities'].argmax(-1)),
            nll=float(-arrays['log_probabilities'][np.arange(len(labels)),labels].mean(dtype=np.float64)))
    return arrays,report


def fit(train,dev,y,dy,c,seed,device,out,logger):
    """No test data/config lookup. Also used by small synthetic engineering checks."""
    s = c['training']
    seed_everything(seed)
    torch.set_num_threads(s['cpu_threads'])
    constant = train.constant()
    model = Readout(train.reading,constant,hidden=s['hidden_size'],dropout=s['dropout']).to(device)
    save_file(state_dict(model),out/'initial.safetensors')
    np.save(out/'constant_query.npy',constant,allow_pickle=False)
    optimizer = torch.optim.AdamW(model.parameters(),lr=s['learning_rate'],weight_decay=s['weight_decay'])
    loader = torch.utils.data.DataLoader(torch.arange(len(train)),batch_size=s['batch_size'],shuffle=True,
        generator=torch.Generator().manual_seed(seed),num_workers=0,drop_last=False)
    best_key,best_epoch,best_state = None,0,None
    global_step,samples_seen,stale = 0,0,0
    started = time.perf_counter()
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    logger.message(f'START {train.condition} seed={seed} FP32 actual_batch={s["batch_size"]} epochs={s["epochs"]} train={len(train)} dev={len(dev)}')
    try:
        for epoch in range(1,s['epochs']+1):
            epoch_start = time.perf_counter()
            model.train()
            total=count=hits=window_total=window_n=window_hits=0
            for step,indices in enumerate(loader,1):
                step_start = time.perf_counter()
                ix = indices.numpy()
                batch = train.batch(ix,device)
                by = torch.as_tensor(y[ix],device=device)
                optimizer.zero_grad(set_to_none=True)
                result = model(**batch)
                loss = torch.nn.functional.cross_entropy(result['logits'],by)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite CE')
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),s['gradient_clip_norm'],error_if_nonfinite=True))
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError('Nonfinite parameter')
                value,n = float(loss.detach()),len(ix)
                correct = int((result['logits'].detach().argmax(-1)==by).sum())
                global_step+=1; samples_seen+=n; count+=n; hits+=correct; total+=value*n
                window_n+=n; window_hits+=correct; window_total+=value*n
                duration = time.perf_counter()-step_start
                display = global_step%s['log_every_steps']==0 or step==len(loader)
                logger.step(dict(global_step=global_step,epoch=epoch,step_in_epoch=step,steps_in_epoch=len(loader),
                    batch_size=n,samples_seen=samples_seen,loss=value,batch_accuracy=correct/n,
                    window_loss=window_total/window_n,window_accuracy=window_hits/window_n,window_samples=window_n,
                    epoch_loss_so_far=total/count,learning_rate=optimizer.param_groups[0]['lr'],
                    grad_norm_before_clip=norm,gradient_clipped=norm>s['gradient_clip_norm'],step_seconds=duration,
                    elapsed_seconds=time.perf_counter()-started,samples_per_second=n/max(duration,1e-12),
                    batch_indices=ix.tolist()),display)
                if display:
                    window_n=window_hits=window_total=0
            ta,tr = evaluate(model,train,device,s['batch_size'],y)
            da,dr = evaluate(model,dev,device,s['batch_size'],dy)
            for split,b,arr,report in (('train',train,ta,tr),('dev',dev,da,dr)):
                write_jsonl(out/f'{split}_by_epoch/epoch_{epoch:02d}.jsonl',prediction_rows(b.ids,arr,b.condition,epoch))
                save_json(out/f'{split}_by_epoch/epoch_{epoch:02d}.metrics.json',report)
            key = (dr['metrics']['macro_f1'],-dr['nll'])
            improved = best_key is None or key>best_key
            if improved:
                best_key,best_epoch,best_state,stale = key,epoch,state_dict(model),0
            else:
                stale+=1
            logger.epoch(dict(epoch=epoch,global_step=global_step,train_loss=total/count,train_accuracy=hits/count,
                train_eval_loss=tr['nll'],train_eval_accuracy=tr['metrics']['accuracy'],dev_loss=dr['nll'],
                dev=dr['metrics'],dev_minus_train_eval_loss=dr['nll']-tr['nll'],
                learning_rate=optimizer.param_groups[0]['lr'],is_best=improved,best_epoch=best_epoch,stale_epochs=stale,
                epoch_seconds=time.perf_counter()-epoch_start,elapsed_seconds=time.perf_counter()-started))
        save_file(state_dict(model),out/'last.safetensors')
        model.load_state_dict(best_state,strict=True)
        if not np.array_equal(model.constant_q.cpu().numpy(),constant):
            raise ValueError('Frozen constant query changed')
        save_file(best_state,out/'model.safetensors')
        for split,b,labels in (('train',train,y),('dev',dev,dy)):
            arr,report = evaluate(model,b,device,s['batch_size'],labels,out/f'selected_{split}/states')
            write_jsonl(out/f'selected_{split}/predictions.jsonl',prediction_rows(b.ids,arr,b.condition,best_epoch))
            save_json(out/f'selected_{split}/metrics.json',report)
        logger.message(f'FINISHED steps={global_step} best_epoch={best_epoch}; all {s["epochs"]} epochs retained')
        return dict(best_epoch=best_epoch,completed_epochs=s['epochs'],completed_steps=global_step,
            expected_steps=s['epochs']*math.ceil(len(train)/s['batch_size']),
            parameters=sum(p.numel() for p in model.parameters()),constant_q_sha256=digest(constant.tolist()),
            peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
            seconds=time.perf_counter()-started)
    except BaseException as exc:
        save_json(out/'failure_context.json',dict(epoch=locals().get('epoch'),last_completed_step=global_step,
            current_indices=indices.tolist() if 'indices' in locals() else [],error=str(exc)))
        raise


def train(c,base,dataset,condition,seed,device_name='cuda'):
    if condition not in CONDITIONS or seed not in c['seeds'] or dataset not in c['datasets']:
        raise ValueError('Unregistered train condition')
    receipt = load_json(ROOT/c['resource_receipt'])
    if receipt.get('status')!='passed' or receipt.get('config')!=c or receipt.get('code')!=code_identity():
        raise ValueError('Run engineering check for this exact config/code before training')
    device = resolve_device(device_name)
    if device_name!=receipt['device']:
        raise ValueError('Engineering receipt device differs')
    tb,db = Bank(c,base,dataset,'train',condition),Bank(c,base,dataset,'dev',condition)
    if set(tb.ids)&set(db.ids) or set(tb.groups)&set(db.groups):
        raise ValueError('Train/dev overlap')
    y,ys = labels_for(base,dataset,'train',tb.ids)
    dy,dys = labels_for(base,dataset,'dev',db.ids)
    if set(y)!={0,1,2}:
        raise ValueError('Training labels must contain all three classes')
    sources = {**tb.sources,**db.sources,**ys,**dys,**hashes([ROOT/c['resource_receipt']])}
    metadata = dict(kind='a1_training',config=c,data_config=base,dataset=dataset,condition=condition,seed=seed,
        train_ids=tb.ids,dev_ids=db.ids,train_cache=tb.signatures,dev_cache=db.signatures,
        device=device_name,gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        precision='float32',selection=SELECTION,class_order=list(LABELS),
        backbone_updates=0,trainable='content/query/q projections, LayerNorm, classification head; CE only')
    out = run_path(c,dataset,condition,seed)
    with artifact(out,metadata,sources) as result:
        if result is None:
            return
        with TrainingLog(out) as logger:
            result.update(fit(tb,db,y,dy,c,seed,device,out,logger))


def predict(c,base,dataset,condition,seed,device_name='cuda'):
    gate = require_all_trained(c)
    ckpt = run_path(c,dataset,condition,seed)
    m = completed(ckpt,'a1_training')
    validate_training(m,ckpt)
    if m['identity']['config']!=c or m['identity']['device']!=device_name:
        raise ValueError('Prediction config/device differs from training')
    bank = Bank(c,base,dataset,'test',condition)
    device = resolve_device(device_name)
    seed_everything(seed)
    torch.set_num_threads(c['training']['cpu_threads'])
    sources = {**gate,**bank.sources,**hashes([ckpt/'model.safetensors',ckpt/'constant_query.npy'])}
    out = run_path(c,dataset,condition,seed,'test')
    metadata = dict(kind='a1_prediction',config=c,data_config=base,dataset=dataset,condition=condition,seed=seed,
        split='test',ids=bank.ids,cache=bank.signatures,device=device_name,checkpoint=str(ckpt),
        selected_epoch=m['best_epoch'],all_72_training_runs_complete=True,labels_read=False)
    with artifact(out,metadata,sources) as result:
        if result is None:
            return
        model = Readout(bank.reading,np.load(ckpt/'constant_query.npy',allow_pickle=False),
                        hidden=c['training']['hidden_size'],dropout=c['training']['dropout']).to(device)
        model.load_state_dict(load_file(ckpt/'model.safetensors'),strict=True)
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        arr,_ = evaluate(model,bank,device,c['training']['batch_size'],state_folder=out/'states')
        write_jsonl(out/'predictions.jsonl',prediction_rows(bank.ids,arr,condition,m['best_epoch']))
        result.update(n=len(bank.ids),seconds=time.perf_counter()-started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
