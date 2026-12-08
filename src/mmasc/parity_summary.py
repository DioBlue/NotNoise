"""Read-only old anchors, full-denominator scoring, and paired gain/harm exports."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .anchors import labels_for
from .common import (ROOT, append_jsonl, file_hash, indexed, load_json, prepared, read_jsonl,
                     save_json, write_jsonl)
from .evaluate import score
from .parity_protocol import CONDITIONS, artifact, completed, hashes, run_path


def verified_prediction(path):
    path = Path(path)
    run_dir = path.parent
    if run_dir.name in ('selected_train','selected_dev'):
        run_dir = run_dir.parent
    m = load_json(run_dir/'run.json')
    if m.get('status')!='complete':
        raise ValueError(f'Incomplete historical run: {run_dir}')
    key = path.relative_to(run_dir).as_posix()
    expected = m.get('files_sha256',{}).get(key)
    if expected is None and key=='predictions.jsonl':
        expected = m.get('predictions_sha256')
    if expected!=file_hash(path):
        raise ValueError(f'Historical predictions changed: {path}')
    return indexed(read_jsonl(path)), hashes([path,run_dir/'run.json']),m


def historical(dataset,split,include_mechanisms=False):
    """Absent outputs are explicit; never generate or retrofit historical predictions."""
    found,sources,registry = {},{},[]
    for block in ('F0','S','U'):
        for mod in ('T','V','J'):
            for seed in (42,13,87):
                name = f'{block}-{mod}-s{seed}'
                if block=='F0':
                    p = ROOT/'runs/joint_baseline_v1/probe'/dataset/{'T':'text','V':'image','J':'joint'}[mod]/f's{seed}'
                    p = p/'test/predictions.jsonl' if split=='test' else p/'train/dev_predictions.jsonl' if split=='dev' else None
                else:
                    p = ROOT/'runs/encoder_ft_v1/b64'/block/dataset/mod/f's{seed}'
                    p = p/'test/predictions.jsonl' if split=='test' else p/f'train/selected_{split}/predictions.jsonl'
                if p is None:
                    registry.append(dict(name=name,status='not_saved_for_split',split=split)); continue
                values,src,meta = verified_prediction(p)
                found[name] = values; sources.update(src)
                registry.append(dict(name=name,status='available',path=str(p.relative_to(ROOT)),
                                     sha256=file_hash(p),best_epoch=meta.get('best_epoch'),split=split))
    if include_mechanisms:
        for method in ('C-A50','C-A10','F-full'):
            for seed in (42,13,87):
                p = ROOT/'runs/mechanism_anchors_v1'/dataset/method/f's{seed}'
                p = p/'test/predictions.jsonl' if split=='test' else p/f'train/selected_{split}/predictions.jsonl'
                values,src,meta = verified_prediction(p)
                name = f'Anchor-{method}-s{seed}'
                found[name]=values; sources.update(src)
                registry.append(dict(name=name,status='available',path=str(p.relative_to(ROOT)),sha256=file_hash(p),split=split))
    for mod,view in (('T','text'),('V','image'),('J','joint')):
        name = f'Qwen-MASC3-{mod}'
        p = ROOT/'runs/joint_baseline_v1/qwen'/dataset/view/'test/predictions.jsonl'
        if split=='test':
            values,src,_ = verified_prediction(p)
            found[name]=values; sources.update(src)
            registry.append(dict(name=name,status='available',path=str(p.relative_to(ROOT)),sha256=file_hash(p),split=split))
        else:
            registry.append(dict(name=name,status='not_run_on_this_split',split=split))
    # Legacy pilot evidence remains distinctly named, not a MASC3 dev result.
    if include_mechanisms and split=='dev':
        for mod,view in (('T','text'),('V','image')):
            p = ROOT/'runs/round1/qwen'/dataset/view/'pilot/predictions.jsonl'
            values,src,_ = verified_prediction(p)
            name = f'Qwen-legacy-pilot-{mod}'
            found[name]=values; sources.update(src)
            registry.append(dict(name=name,status='pilot_subset_only',path=str(p.relative_to(ROOT)),sha256=file_hash(p),split=split))
    return found,sources,registry


def guess(row):
    p = row.get('prediction')
    return p if row.get('status')=='ok' and type(p) is int and p in (0,1,2) else -1


def paired(ids,gold,reference,candidate):
    """Every ID has an outcome; failures remain incorrect and are never dropped."""
    if set(reference)!=set(ids) or set(candidate)!=set(ids):
        raise ValueError('Paired prediction IDs do not cover full denominator')
    for i,y in zip(ids,gold):
        a,b = guess(reference[i]),guess(candidate[i])
        event = ('both_correct' if a==y and b==y else 'gain' if a!=y and b==y else
                 'harm' if a==y and b!=y else 'both_wrong_same' if a==b else 'both_wrong_change')
        pa,pb = reference[i].get('probabilities'),candidate[i].get('probabilities')
        yield dict(id=i,gold=int(y),reference_prediction=a,candidate_prediction=b,event=event,
            reference_status=reference[i].get('status'),candidate_status=candidate[i].get('status'),
            probability_delta=None if pa is None or pb is None else (np.array(pb)-np.array(pa)).tolist())


def comparisons():
    result = [(f'V-C0-{r}',f'V-C1-{r}','coverage') for r in ('Rcls','Rmean','Rconst','Rq')]
    result += [(f'V-{c}-Rcls',f'V-{c}-Rmean','出口与汇聚') for c in ('C0','C1')]
    result += [(f'{p}-Rconst',f'{p}-Rq','target_query') for p in ('T','V-C0','V-C1')]
    result += [(f'T-{r}',f'V-{c}-{r}','matched_modality') for c in ('C0','C1') for r in ('Rmean','Rconst','Rq')]
    return result


def summary(c,base,split,output):
    if split not in ('dev','test'):
        raise ValueError('Summary uses complete dev/test only')
    all_data,sources,metrics_rows,registry = {},{},[],[]
    audit_path=ROOT/c['audit_root']/'pipeline_audit.jsonl'
    audited=indexed(read_jsonl(audit_path));sources.update(hashes([audit_path]))
    for ds in c['datasets']:
        inputs = read_jsonl(prepared(base,ds,split)); ids = list(indexed(inputs))
        gold,ls = labels_for(base,ds,split,ids); sources.update(ls)
        sources.update(hashes([prepared(base,ds,split)]))
        old,hs,hr = historical(ds,split); sources.update(hs)
        registry.extend(dict(dataset=ds,**r) for r in hr)
        current = {}
        for condition in CONDITIONS:
            for seed in c['seeds']:
                p = run_path(c,ds,condition,seed,'train' if split=='dev' else 'test')
                m = completed(p,'a1_training' if split=='dev' else 'a1_prediction')
                if m['identity']['config']!=c:
                    raise ValueError('Summary configuration mismatch')
                pred = p/'selected_dev/predictions.jsonl' if split=='dev' else p/'predictions.jsonl'
                current[f'{condition}-s{seed}'] = indexed(read_jsonl(pred))
                sources.update(hashes([p/'run.json',pred]))
        for name,values in {**old,**current}.items():
            if set(values)!=set(ids):
                raise ValueError(f'Incomplete IDs in summary: {name}')
            report,_ = score(inputs,[{'id':i,'label':int(y)} for i,y in zip(ids,gold)],list(values.values()))
            metrics_rows.append(dict(dataset=ds,split=split,name=name,family='historical' if name in old else 'A1',**report))
        all_data[ds] = (inputs,ids,gold,old,current)
    with artifact(Path(output),dict(kind='a1_summary',config=c,split=split),sources) as result:
        if result is None:
            return
        output = Path(output)
        write_jsonl(output/'metrics.jsonl',metrics_rows)
        save_json(output/'historical_anchors.json',registry)
        counters, pair_totals = defaultdict(Counter),[]
        with (output/'paired_rows.jsonl').open('x',encoding='utf8') as f:
            for ds,(inputs,ids,gold,old,current) in all_data.items():
                byid = indexed(inputs)
                groups = Counter(r['image_sha256'] for r in inputs)
                for seed in c['seeds']:
                    specs = [(a+f'-s{seed}',b+f'-s{seed}',kind) for a,b,kind in comparisons()]
                    for condition in CONDITIONS:
                        if condition=='Q':
                            continue
                        for block in ('F0','S','U'):
                            specs.append((f'{block}-T-s{seed}',f'{condition}-s{seed}','strong_text_anchor'))
                        if split=='test':
                            specs.append(('Qwen-MASC3-T',f'{condition}-s{seed}','historical_qwen_text'))
                    values = {**old,**current}
                    fixed_t,fixed_v = old[f'F0-T-s{seed}'],old[f'F0-V-s{seed}']
                    for a,b,kind in specs:
                        total = Counter()
                        condition = b.rsplit('-s',1)[0]
                        if condition.startswith('V-'):
                            reading = condition.split('-')[-1]
                            matched_t = f'T-{reading if reading!="Rcls" else "Rmean"}-s{seed}'
                            matched_v = b
                        elif condition.startswith('T-'):
                            matched_t = b; matched_v = f'V-C0-{condition.split("-")[-1]}-s{seed}'
                        else:
                            raise ValueError('Unexpected paired interface')
                        for row in paired(ids,gold,values[a],values[b]):
                            i,y = row['id'],row['gold']
                            r = byid[i]
                            fixed = f'T{int(guess(fixed_t[i])==y)}V{int(guess(fixed_v[i])==y)}'
                            local = f'T{int(guess(values[matched_t][i])==y)}V{int(guess(values[matched_v][i])==y)}'
                            area=audited[i]['C0_retained_area']
                            area_bin='0-.25' if area<=.25 else '.25-.5' if area<=.5 else '.5-.75' if area<=.75 else '.75-1'
                            record = dict(dataset=ds,split=split,seed=seed,reference=a,candidate=b,comparison=kind,
                                group_id=r['group_id'],same_image_target_count=groups[r['image_sha256']],
                                C0_retained_area=area,C0_area_bin=area_bin,
                                fixed_F0_coordinate=fixed,interface_coordinate=local,
                                interface_T=matched_t,interface_V=matched_v,**row)
                            append_jsonl(f,record); total[row['event']]+=1
                            for grouping,value in [('all','all'),('gold',str(y)),('fixed',fixed),('interface',local),
                                ('same_image_multi_target',str(groups[r['image_sha256']]>1)),('C0_area_bin',area_bin),
                                ('prediction_transition',f'{row["reference_prediction"]}->{row["candidate_prediction"]}')]:
                                counters[(ds,seed,a,b,grouping,value)][row['event']]+=1
                        pair_totals.append(dict(dataset=ds,seed=seed,reference=a,candidate=b,comparison=kind,n=len(ids),
                            gain=total['gain'],harm=total['harm'],net_correct=total['gain']-total['harm'],events=dict(total)))
        write_jsonl(output/'pair_totals.jsonl',pair_totals)
        write_jsonl(output/'local_counts.jsonl',[dict(dataset=k[0],seed=k[1],reference=k[2],candidate=k[3],
            grouping=k[4],value=k[5],n=sum(v.values()),events=dict(v)) for k,v in counters.items()])
        averages=[]
        for ds in c['datasets']:
            names = list(CONDITIONS)+[f'{b}-{m}' for b in ('F0','S','U') for m in ('T','V','J')]
            for name in names:
                entries=[next(r for r in metrics_rows if r['dataset']==ds and r['name']==f'{name}-s{s}') for s in c['seeds']]
                f1=[r['macro_f1'] for r in entries]
                averages.append(dict(dataset=ds,name=name,seed_order=c['seeds'],macro_f1=f1,
                    mean_macro_f1=float(np.mean(f1)),sample_std_macro_f1=float(np.std(f1,ddof=1))))
        save_json(output/'three_seed_summary.json',averages)
        result.update(scored_runs=len(metrics_rows),paired_comparisons=len(pair_totals),all_denominators_preserved=True)
