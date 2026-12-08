"""A0: original files to visible tensors and existing decisions; no model forward."""
from __future__ import annotations

import html
import json
import re
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image, ImageOps

from .common import (ROOT, append_jsonl, digest, file_hash, indexed, load_json, prepared,
                     read_jsonl, save_json, write_jsonl)
from .joint_features import verified
from .observe import tensor_hash
from .parity_cache import processor_for
from .parity_inputs import image_input, q_source, text_tokens
from .parity_protocol import artifact, hashes
from .parity_summary import guess, historical
from .prepare import assign_groups, check_txt, clean_rows, parse_tsv


def raw_audit(c,base):
    all_rows, sources, report = {},{},{}
    media = {}
    original_audit = ROOT/base['prepared_root']/'audit.json'
    sources.update(hashes([original_audit]))
    frozen = load_json(original_audit)
    for ds in c['datasets']:
        raw=[]; counts={}
        for split in ('train','dev','test'):
            tsv,txt = [ROOT/base['data_root']/ds/f'{split}.{ext}' for ext in ('tsv','txt')]
            rr = parse_tsv(tsv,ds,split)
            differences = check_txt(txt,rr)
            for path in (tsv,txt):
                sha = file_hash(path)
                if sha!=frozen['source_hashes'][str(path.relative_to(ROOT))]:
                    raise ValueError('Original TSV/TXT changed since preparation')
                sources[str(path.resolve())]=sha
            official_path = ROOT/base['prepared_root']/'official'/ds/f'{split}.inputs.jsonl'
            official = indexed(read_jsonl(official_path)); sources.update(hashes([official_path]))
            if set(official)!={r['id'] for r in rr}:
                raise ValueError('Official manifest IDs differ from raw data')
            for r in rr:
                o = official[r['id']]
                for k in ('target','text','target_span','masked_text','image_id','source_line'):
                    if r[k]!=o[k]:
                        raise ValueError(f'Raw/prepared {k} mismatch')
                path = ROOT/o['image_path']
                if str(path) not in media:
                    media[str(path)] = file_hash(path)
                if media[str(path)]!=o['image_sha256'] or o['image_status']!='ok':
                    raise ValueError('Original media changed/corrupt')
                sources[str(path.resolve())]=media[str(path)]
                r.update({k:o[k] for k in ('image_path','image_sha256','image_status')})
            raw.extend(rr)
            counts[split]=dict(raw_rows=len(rr),txt_tsv_edge_whitespace_differences=differences)
        groups = assign_groups(raw)
        kept,removed = clean_rows(groups)
        expected = indexed(kept)
        manifest_rows=[]
        for split in ('train','dev','test'):
            p = prepared(base,ds,split); lp = prepared(base,ds,split,'labels')
            rows=read_jsonl(p); labels=indexed(read_jsonl(lp)); sources.update(hashes([p,lp]))
            if {r['id'] for r in rows}!={r['id'] for r in kept if r['split']==split} or set(labels)!={r['id'] for r in rows}:
                raise ValueError('group_clean selection/labels differ from reconstructed sources')
            for r in rows:
                er=expected[r['id']]
                if any(r[k]!=er[k] for k in ('target','text','target_span','image_sha256','group_id')) or labels[r['id']]['label']!=er['label']:
                    raise ValueError('Prepared row/raw source mismatch')
                if 'label' in r:
                    raise ValueError('Gold in input manifest')
            counts[split]['kept_rows']=len(rows)
            manifest_rows.extend(rows)
        bysplit={s:{r['group_id'] for r in manifest_rows if r['split']==s} for s in ('train','dev','test')}
        if any(bysplit[a]&bysplit[b] for a,b in (('train','dev'),('train','test'),('dev','test'))):
            raise ValueError('Source group overlap')
        all_rows[ds]=manifest_rows
        report[ds]=dict(splits=counts,removed_rows=removed,official_test_preserved=True,group_leakage=0)
    return all_rows,sources,report


def audit(c,base):
    from transformers import AutoTokenizer
    rows_by_ds,sources,raw_report = raw_audit(c,base)
    tokenizer = AutoTokenizer.from_pretrained(ROOT/base['models']['text'],local_files_only=True,use_fast=True)
    processor = processor_for(base)
    sources.update(hashes([ROOT/base['models']['vision']/'preprocessor_config.json',ROOT/base['models']['text']/'tokenizer.json']))
    old_by_scope,q_by_scope,text_by_scope,image_traces,registry,labels_by_scope = {},{},{},{},[],{}
    image_targets=defaultdict(list)
    for ds,rows in rows_by_ds.items():
        for r in rows:
            image_targets[r['image_sha256']].append(r['id'])
        for split in ('train','dev','test'):
            q,qr,ids,qt,it,qs = q_source(base,ds,split); sources.update(qs)
            q_by_scope[(ds,split)]={i:dict(hash=tensor_hash(torch.from_numpy(q[j])),trace=qt[i]) for j,i in enumerate(ids)}
            _,_,_,tt = verified(base,ROOT/base['independent_feature_root']/ds/'text'/split,ds,'text',split)
            text_by_scope[(ds,split)]=tt; image_traces[(ds,split)]=it
            sources.update(hashes(ROOT/base['independent_feature_root']/ds/'text'/split/n for n in ('run.json','records.jsonl','features.npz')))
            old,hs,hr=historical(ds,split,include_mechanisms=True);sources.update(hs)
            old_by_scope[(ds,split)]=old
            labels_by_scope[(ds,split)]=indexed(read_jsonl(prepared(base,ds,split,'labels')))
            registry.extend(dict(dataset=ds,**r) for r in hr)
    # Select review cases solely by train/dev group hashes before examining predictions.
    selected=set()
    for ds,rows in rows_by_ds.items():
        for split in ('train','dev'):
            groups={r['group_id'] for r in rows if r['split']==split}
            selected.update((ds,split,g) for g in sorted(groups,key=lambda g:digest(['A0-v1',42,g]))[:4])
    trajectories=[]
    seen_trajectories=set()
    for entry in registry:
        if entry['status']!='available' or entry['name'].startswith('Qwen'):
            continue
        p=ROOT/entry['path']
        train=p.parent.parent/'train' if p.parent.name=='test' else p.parent.parent if p.parent.name.startswith('selected_') else p.parent
        if str(train) in seen_trajectories:
            continue
        seen_trajectories.add(str(train))
        meta=load_json(train/'run.json')
        trajectory_files=[]
        for name,sha in meta.get('files_sha256',{}).items():
            if (name=='history.jsonl' or name.startswith(('train_by_epoch/','dev_by_epoch/','dev_epochs/'))) and name.endswith('.jsonl'):
                path=train/name
                if file_hash(path)!=sha:raise ValueError('Historical trajectory changed')
                sources[str(path.resolve())]=sha
                trajectory_files.append(dict(path=str(path.relative_to(ROOT)),sha256=sha))
        if trajectory_files:
            trajectories.append(dict(dataset=entry['dataset'],name=entry['name'],join_key='id and epoch; original IDs',files=trajectory_files))
    out=ROOT/c['audit_root']
    with artifact(out,dict(kind='a0_audit',config=c,data_config=base,scope='all group_clean target rows; original TSV/TXT and media',
        model_forward=False,training=False,selection='four groups per dataset/train-dev sorted SHA256(A0-v1,42,group)'),sources) as result:
        if result is None:
            return
        save_json(out/'original_data_audit.json',raw_report)
        save_json(out/'historical_sources.json',registry)
        save_json(out/'trajectory_sources.json',trajectories)
        geom_cache={}; stats=defaultdict(Counter); fractions=defaultdict(list)
        review_cards=[]; review_ids=[]; all_n=0
        (out/'review_media').mkdir()
        with (out/'pipeline_audit.jsonl').open('x',encoding='utf8') as af,(out/'image_geometry.jsonl').open('x',encoding='utf8') as gf:
            for ds,rows in rows_by_ds.items():
                for r in rows:
                    split=r['split']; scope=(ds,split); sid=r['id']; key=r['image_sha256']
                    if key not in geom_cache:
                        p={k:r[k] for k in ('image_path','image_sha256')}
                        c0,g0=image_input(p,processor,'C0');c1,g1=image_input(p,processor,'C1')
                        g0['pixel_tensor_sha256']=tensor_hash(c0);g1['pixel_tensor_sha256']=tensor_hash(c1)
                        geom_cache[key]=dict(image_sha256=key,image_path=r['image_path'],C0=g0,C1=g1,measurement='measured')
                        append_jsonl(gf,geom_cache[key])
                    g=geom_cache[key]
                    if g['C0']['pixel_tensor_sha256']!=image_traces[scope][sid]['pixel_tensor_sha256']:
                        raise ValueError(f'C0 tensor mismatch: {sid}')
                    # Reconstruct original q,T token path exactly, without a model forward.
                    old_t=text_by_scope[scope][sid]
                    pair=tokenizer(r['target'],text_pair=r['text'],max_length=base['max_text_length'],
                        truncation='only_second',return_offsets_mapping=True)
                    if pair['input_ids']!=old_t['input_token_ids']:
                        raise ValueError(f'Original q,T token trace mismatch: {sid}')
                    _,late=text_tokens(tokenizer,r['text'],base['max_text_length'])
                    positions=[[m.start(),m.end()] for m in re.finditer(re.escape(r['target']),r['text'])]
                    qspan=r['target_span']
                    retained_target=any(a<qspan[1] and b>qspan[0] for a,b in late['unit_offsets'])
                    history={}
                    for name,values in old_by_scope[scope].items():
                        if sid in values:
                            v=values[sid]
                            history[name]={k:v.get(k) for k in ('status','prediction','probabilities','epoch') if k in v}
                            if v.get('parsed') is not None:
                                history[name].update(parsed=v['parsed'],assessment_kind='model_assessed',
                                    raw_output_reference='historical_sources.json + row ID; original raw_text retained')
                    local=[]
                    # Labels are used only by the audit/score side; never put these rows into a model bank.
                    label=labels_by_scope[scope][sid]['label']
                    for seed in c['seeds']:
                        t,v,j=[history.get(f'F0-{m}-s{seed}') for m in ('T','V','J')]
                        if t is not None and v is not None and j is not None:
                            ta,va,ja=guess(t),guess(v),guess(j)
                            local.append(dict(seed=seed,fixed_coordinate=f'T{int(ta==label)}V{int(va==label)}',
                                J_vs_T='gain' if ja==label and ta!=label else 'harm' if ta==label and ja!=label else 'unchanged_correctness',
                                T_V_agree=ta==va))
                    item=dict(id=sid,dataset=ds,split=split,group_id=r['group_id'],target=r['target'],
                        original_source=dict(tsv=f'{base["data_root"]}/{ds}/{split}.tsv',line=r['source_line'],target_span=qspan),
                        image_path=r['image_path'],image_sha256=key,same_image_target_ids=image_targets[key],
                        geometry_reference=dict(file='image_geometry.jsonl',key=key),
                        C0_retained_area=g['C0']['retained_area_fraction'],C1_retained_area=g['C1']['retained_area_fraction'],
                        C1_valid_canvas_area=g['C1']['valid_canvas_area_fraction'],
                        C1_zero_valid_patches=sum(u['valid_fraction']==0 for u in g['C1']['units']),
                        q0_sha256=q_by_scope[scope][sid]['hash'],q0_exact_match=True,C0_pixel_exact_match=True,
                        original_q_tokens=q_by_scope[scope][sid]['trace']['input_token_ids'],
                        original_text_tokens=old_t['input_token_ids'],original_text_truncated=old_t['truncated'],
                        original_query_token_positions=[i for i,s in enumerate(pair.sequence_ids()) if s==0],
                        q_occurrences_in_tweet=positions,late_text=late,target_span_retained_in_late_text=retained_target,
                        evidence_fields=dict(target_localization='unannotated',sentiment_evidence_completeness='unknown',
                            relation_to_q='not_assessed',holder_and_scope='not_assessed',
                            image_derivation='pixels only; no OCR/caption/detector added',measurement_kind='measured_except_explicit_model_assessed'),
                        historical_predictions=history,historical_local_effects=local,
                        trajectory_reference='trajectory_sources.json: join by dataset/name/id/epoch; original probability files SHA-verified',
                        label_audit_only=label,model_input_prohibited=True)
                    append_jsonl(af,item);all_n+=1
                    s=stats[f'{ds}/{split}'];s['rows']+=1;s['original_text_truncated']+=int(old_t['truncated'])
                    s['late_text_truncated']+=int(late['truncated']);s['late_target_not_retained']+=int(not retained_target)
                    s['non_square_rows']+=int(g['C0']['oriented_size'][0]!=g['C0']['oriented_size'][1])
                    s['multi_target_image_rows']+=int(len(image_targets[key])>1)
                    s['rows_with_C1_zero_patch']+=int(item['C1_zero_valid_patches']>0)
                    fractions[f'{ds}/{split}'].append(item['C0_retained_area'])
                    if (ds,split,r['group_id']) in selected:
                        review_ids.append(sid)
                        review_cards.append(review_card(out,r,g,processor,item))
                    if all_n%500==0:
                        print(f'A0 audited {all_n} target rows / {len(geom_cache)} unique images',flush=True)
        summary={k:dict(v,C0_retained_area_quantiles=np.quantile(fractions[k],[0,.25,.5,.75,1]).tolist()) for k,v in stats.items()}
        save_json(out/'summary.json',dict(scopes=summary,rows=all_n,unique_images=len(geom_cache),
            q0_exact_match_all=True,C0_pixel_hash_exact_all=True,raw_prepared_alignment=True,
            review_ids=review_ids,review_selection_uses_labels=False,model_forward_calls=0,
            completeness_truth='unavailable; no invented sentiment-evidence coverage labels'))
        write_jsonl(out/'review_selection.jsonl',[dict(id=i,selection='fixed group hash, train/dev only') for i in review_ids])
        page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>MASC A0 审计</title>
<style>body{font:16px system-ui;margin:32px;max-width:1450px;background:#f5f5f2;color:#202b36}article{background:white;padding:24px;margin:24px 0;border:1px solid #ccd3d8;border-radius:10px}.images{display:flex;gap:20px;align-items:flex-start}.images figure{flex:1;margin:0}img{max-width:100%;max-height:330px;object-fit:contain}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px monospace}small{color:#526271}summary{cursor:pointer}</style>
<h1>Stage 2 · A0 处理链审计</h1><p>按 train/dev 来源组固定 hash 选择；原图、C0 中心裁剪、C1 全图补边。坐标和像素是实测；旧 Qwen evidence 是模型判断，目标对应与情感证据完整性没有新增 gold。此页仅用于复核，不进入 A1 输入。</p>'''+''.join(review_cards)+'</html>'
        (out/'review.html').write_text(page,encoding='utf8')
        result.update(rows=all_n,unique_images=len(geom_cache),q0_exact_match_all=True,C0_pixel_hash_exact_all=True,
                      no_model_forward=True,review_cases=len(review_ids))


def review_card(out,r,g,processor,item):
    key=r['image_sha256'];media=out/'review_media'
    for name in ('original','C0','C1'):
        p=media/f'{key}_{name}.png'
        if p.exists():
            continue
        if name=='original':
            with Image.open(ROOT/r['image_path']) as im:
                image=ImageOps.exif_transpose(im).convert('RGB');image.thumbnail((550,450));image.save(p)
        else:
            tensor,_=image_input({k:r[k] for k in ('image_path','image_sha256')},processor,name)
            a=tensor.numpy().transpose(1,2,0)*np.array(processor.image_std)+np.array(processor.image_mean)
            Image.fromarray(np.clip(np.rint(a*255),0,255).astype('uint8')).save(p)
    esc=html.escape
    predictions={k:v for k,v in item['historical_predictions'].items() if k.endswith('s42') or k.startswith('Qwen')}
    images=''.join(f'<figure><img src="review_media/{key}_{name}.png"><figcaption>{name}</figcaption></figure>' for name in ('original','C0','C1'))
    return f'<article id="{esc(r["id"])}"><h2>{esc(r["id"])} · {esc(r["target"])}</h2><p>{esc(r["text"])}</p><div class="images">{images}</div><p>C0 保留面积 {item["C0_retained_area"]:.3f}；C1 有效画布 {item["C1_valid_canvas_area"]:.3f}；同图目标 {len(item["same_image_target_ids"])}；任务 gold（仅审计）{item["label_audit_only"]}</p><details><summary>既有预测／模型 evidence（seed42；完整来源在台账）</summary><pre>{esc(json.dumps(predictions,ensure_ascii=False,indent=2))}</pre></details><details><summary>坐标、局部单位与 token trace</summary><pre>{esc(json.dumps(dict(C0=g["C0"],C1=g["C1"],late_text=item["late_text"]),ensure_ascii=False,indent=2))}</pre></details></article>'
