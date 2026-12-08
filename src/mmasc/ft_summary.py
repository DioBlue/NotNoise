"""Offline FT comparisons with historical and matched T/V coordinates; no new metrics."""
from __future__ import annotations

import csv
from collections import Counter,defaultdict
from pathlib import Path

from .anchors import check_hashes
from .common import ROOT,digest,file_hash,indexed,load_json,prepared,read_jsonl,save_json,write_jsonl
from .evaluate import score
from .ft_protocol import OLD,budget,canonical,completed,folder,methods,protocol,safe_output
from .joint_effects import change,decision,disagreement,probability_mean,validated_probabilities
from .summarize import METRICS,mean_std


def read_run(c,base,ds,block,condition,seed,split):
    block,condition=canonical(block,condition)
    root=folder(c,ds,block,condition,seed); path=root/'train'
    sources={}
    legacy=block=='F0' and c['training']['batch_size']==64
    if legacy:
        r=load_json(path/'run.json')
        expected=dict(status='complete',dataset=ds,condition=OLD.get(condition,condition),seed=seed)
        if any(r.get(k)!=v for k,v in expected.items()): raise ValueError(f'Legacy metadata mismatch: {path}')
        if condition in OLD:
            if r['kind']!='probe_training' or r['config']!=base: raise ValueError('Legacy T/V/J protocol changed')
            for name in ('train','dev'):
                label=prepared(base,ds,name,'labels')
                if r[name+'_labels_sha256']!=file_hash(label): raise ValueError('Legacy supervision differs')
                sources[str(label)]=file_hash(label)
        else:
            from .anchors import checkpoint
            r=checkpoint(path)
            if r['data_config']!=base: raise ValueError('Legacy anchor data differs')
            sources.update(r['sources_sha256'])
        artifacts={str(path/k):v for k,v in r['files_sha256'].items()}
        check_hashes(artifacts);sources.update(artifacts)
        saved={str(path/'source'/k):v for k,v in r['source_hashes'].items()}
        check_hashes(saved);sources.update(saved)
        pred=path/('dev_predictions.jsonl' if condition in OLD else 'selected_dev/predictions.jsonl')
        if split=='test':
            test=load_json(root/'test/run.json')
            if test.get('status')!='complete' or test.get('condition')!=OLD.get(condition,condition) or test.get('split')!='test':
                raise ValueError('Incomplete/wrong legacy test')
            if condition in OLD:
                if test['checkpoint_sha256']!=r['files_sha256']: raise ValueError('Legacy test checkpoint replaced')
                pred=root/'test/predictions.jsonl'
                if file_hash(pred)!=test['predictions_sha256']: raise ValueError('Legacy test predictions changed')
            else:
                expected={k:r['files_sha256'][k] for k in ('model.safetensors','normalizer.npz','model_config.json')}
                if test['checkpoint_artifacts']!=expected: raise ValueError('Legacy anchor test checkpoint replaced')
                check_hashes({str(root/'test'/k):v for k,v in test['files_sha256'].items()})
                pred=root/'test/predictions.jsonl'
            sources[str(root/'test/run.json')]=file_hash(root/'test/run.json')
    else:
        r=completed(path)
        if any(r.get(k)!=v for k,v in dict(kind='ft_training',dataset=ds,block=block,condition=condition,seed=seed,config=c,data_config=base).items()):
            raise ValueError('FT training scope differs')
        n=len(r['train_ids']); planned=budget(n,c)
        if r['budget']!=planned or r['completed_steps']!=planned['planned_steps'] or r['samples_seen']!=planned['planned_samples_seen']:
            raise ValueError('FT completed budget differs')
        sources.update(r['sources_sha256'])
        sources.update({str(path/k):v for k,v in r['files_sha256'].items()})
        pred=path/'selected_dev/predictions.jsonl'
        if split=='test':
            test=completed(root/'test')
            if any(test.get(k)!=v for k,v in dict(kind='ft_prediction',dataset=ds,block=block,condition=condition,seed=seed,
                         config=c,data_config=base,checkpoint=str(path),best_epoch=r['best_epoch']).items()):
                raise ValueError('FT test scope/checkpoint differs')
            if test['sources_sha256'].get(str(path/'run.json'))!=file_hash(path/'run.json'):
                raise ValueError('Test refers to replaced training')
            sources.update(test['sources_sha256'])
            sources.update({str(root/'test'/k):v for k,v in test['files_sha256'].items()})
            sources[str(root/'test/run.json')]=file_hash(root/'test/run.json')
            pred=root/'test/predictions.jsonl'
    inputs=indexed(read_jsonl(prepared(base,ds,split)))
    rows=indexed(read_jsonl(pred))
    if list(rows)!=list(inputs): raise ValueError('Prediction IDs missing/extra/reordered')
    for row in rows.values(): validated_probabilities(row)
    sources[str(path/'run.json')]=file_hash(path/'run.json');sources[str(pred)]=file_hash(pred)
    return dict(rows=rows,run=r,path=str(path),predictions=str(pred),sources=sources,legacy=legacy)


def collect(c,base,blocks,split):
    blocks=list(dict.fromkeys(['F0',*blocks]))
    for b in blocks: methods(b)
    cache={}; runs={}; errors=[];sources={}
    for ds in base['datasets']:
        for seed in c['seeds']:
            for b in blocks:
                for m in methods(b):
                    key=(ds,*canonical(b,m),seed)
                    try:
                        if key not in cache: cache[key]=read_run(c,base,ds,b,m,seed,split)
                        runs[(ds,b,m,seed)]=cache[key]
                        for p,sha in cache[key]['sources'].items():
                            if p in sources and sources[p]!=sha: raise ValueError(f'Source versions differ: {p}')
                            sources[p]=sha
                    except (OSError,ValueError,KeyError) as exc: errors.append(f'{ds}/{b}/{m}/s{seed}: {exc}')
    if errors: raise ValueError('Summary incomplete; no output written.\n- '+'\n- '.join(errors))
    per_run=[]; paired=[];counters=defaultdict(Counter);stability=defaultdict(dict); ensemble=[]
    for ds in base['datasets']:
        ip=prepared(base,ds,split);gp=prepared(base,ds,split,'labels')
        inputs=indexed(read_jsonl(ip));gold=indexed(read_jsonl(gp));ids=list(inputs)
        if set(gold)!=set(ids): raise ValueError('Gold ID coverage differs')
        sources.update({str(ip):file_hash(ip),str(gp):file_hash(gp)})
        for b in blocks:
            method_names=methods(b)
            for seed in c['seeds']:
                outputs={m:runs[(ds,b,m,seed)]['rows'] for m in method_names}
                historical={m:runs[(ds,'F0',m,seed)]['rows'] for m in method_names}
                for m in method_names:
                    r=runs[(ds,b,m,seed)]
                    report,_=score(list(inputs.values()),list(gold.values()),list(outputs[m].values()))
                    per_run.append(dict(dataset=ds,block=b,condition=m,seed=seed,metrics=report,
                        predictions=r['predictions'],training=r['path'],best_epoch=r['run']['best_epoch'],
                        reused_from=canonical(b,m),legacy=r['legacy'],budget=r['run'].get('budget'),upstream=r['run'].get('upstream',{})))
                for i in ids:
                    truth=gold[i]['label']
                    coords={name:dict(disagreement=disagreement(o['T'][i],o['V'][i]),
                        correctness=f'T{int(decision(o["T"][i])==truth)}V{int(decision(o["V"][i])==truth)}')
                        for name,o in [('historical',historical),('matched',outputs)]}
                    changes={}
                    for m in method_names:
                        refs={}
                        if m not in ('T','V'): refs.update({f'{b}:{a}':outputs[a][i] for a in ('T','V','J') if a!=m})
                        if b!='F0': refs[f'F0:{m}']=historical[m][i]
                        for label,reference in refs.items():
                            effect=change(reference,outputs[m][i],truth);key=f'{b}:{m}_vs_{label}';changes[key]=effect
                            for coordinate,g in coords.items():
                                for group in ('all','correctness:'+g['correctness'],'disagreement:'+g['disagreement'],'gold:'+str(truth)):
                                    counter=counters[(ds,seed,key,coordinate,group)]
                                    counter['n']+=1;counter[effect['outcome']]+=1;counter['changed']+=effect['changed']
                            stability[(ds,i,key)][seed]=effect['outcome']
                    internal={m:outputs[m][i].get('internal') for m in method_names if m.startswith('C-')}
                    paired.append(dict(dataset=ds,block=b,seed=seed,id=i,group_id=inputs[i]['group_id'],task_gold=truth,
                        coordinates=coords,group_changed=coords['historical']!=coords['matched'],
                        outputs={m:outputs[m][i] for m in method_names},historical_outputs={m:historical[m][i] for m in method_names},
                        internal_ecml=internal,changes=changes))
            for m in method_names:
                mean_rows=[]
                for i in ids:
                    records=[runs[(ds,b,m,s)]['rows'][i] for s in c['seeds']]
                    import numpy as np
                    p=np.mean([validated_probabilities(r) for r in records],axis=0)
                    mean_rows.append(dict(id=i,condition=m,status='ok',prediction=int(p.argmax()),probabilities=p.tolist(),
                                         class_order=records[0]['class_order']))
                report,_=score(list(inputs.values()),list(gold.values()),mean_rows)
                ensemble.append(dict(dataset=ds,block=b,condition=m,rule='three_seed_probability_mean_not_mean_of_run_metrics',metrics=report))
    table=[]
    for ds in base['datasets']:
        for b in blocks:
            for m in methods(b):
                rows=[r for r in per_run if (r['dataset'],r['block'],r['condition'])==(ds,b,m)]
                agg=mean_std([r['metrics'] for r in rows])
                table.append(dict(dataset=ds,block=b,condition=m,n=rows[0]['metrics']['n'],runs=3,
                    **{f'{k}_{s}':agg[k][s] for k in METRICS for s in ('mean','std')}))
    counts=[dict(dataset=ds,seed=seed,comparison=k,coordinate=coord,stratum=group,
        **{name:v[name] for name in ('n','gain','harm','both_correct','both_wrong','changed')},net=v['gain']-v['harm'])
        for (ds,seed,k,coord,group),v in counters.items()]
    stable=[dict(dataset=ds,id=i,comparison=k,outcomes=v,all_gain=all(a=='gain' for a in v.values()),
                  all_harm=all(a=='harm' for a in v.values()),mixed_gain_harm='gain' in v.values() and 'harm' in v.values())
            for (ds,i,k),v in stability.items()]
    check_hashes(sources)
    return dict(config=c,split=split,blocks=blocks,seeds=c['seeds'],std_ddof=1,inference_performed=False,
        optional_metrics_computed=False,sources_sha256=sources,per_run=per_run,table=table,ensembles=ensemble),paired,counts,stable


def main(args):
    c,base=protocol(args.config);out=safe_output(args.output)
    if out.exists(): raise ValueError('Use a new report directory; existing reports are preserved')
    summary,paired,counts,stable=collect(c,base,args.blocks,args.split)
    out.mkdir(parents=True)
    save_json(out/'summary.json',summary);write_jsonl(out/'paired_records.jsonl',paired);write_jsonl(out/'seed_stability.jsonl',stable)
    for name,rows in [('summary.csv',summary['table']),('local_effects.csv',counts)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# Encoder frozen / fine-tuning comparison','',f'Split: {args.split}; three seeds, mean ± sample SD.',
           'Probability ensembles are separate in summary.json. Historical and matched T/V strata are both retained.',
           'S includes additional frontend adaptation and selection; compare methods within each block first.','',
           '| Dataset | Block | Method | Accuracy | Macro-F1 |','|---|---|---|---:|---:|']
    for r in summary['table']:
        lines.append(f'| {r["dataset"]} | {r["block"]} | {r["condition"]} | {r["accuracy_mean"]*100:.2f} ± {r["accuracy_std"]*100:.2f} | {r["macro_f1_mean"]*100:.2f} ± {r["macro_f1_std"]*100:.2f} |')
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Saved {out}; no inference, interventions or new metrics')
