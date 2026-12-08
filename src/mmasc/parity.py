"""Manual Stage 2 A0/A1 entry point. No automatic transition to another stage."""
from __future__ import annotations

import argparse
import json

from .common import ROOT, load_json
from .parity_protocol import CONDITIONS, completed, protocol, require_all_trained, run_path


def status(c,require_trained=False):
    result={'planned_training_runs':72,'complete_training':0,'complete_test':0,'missing_training':[],
            'incomplete_or_changed':[],'cache':{}}
    for ds in c['datasets']:
        for split in ('train','dev','test'):
            for view in ('Q','T','C0','C1'):
                path=ROOT/c['feature_root']/ds/split/view/'run.json'
                result['cache'][f'{ds}/{split}/{view}']=load_json(path).get('status') if path.exists() else 'missing'
        for condition in CONDITIONS:
            for seed in c['seeds']:
                p=run_path(c,ds,condition,seed)
                if not (p/'run.json').exists():
                    result['missing_training'].append(f'{ds}/{condition}/s{seed}')
                    continue
                try:
                    m=completed(p,'a1_training',deep=False)
                    if m['identity']['config']!=c or m['completed_epochs']!=15:
                        raise ValueError('different config or epoch budget')
                    result['complete_training']+=1
                    t=run_path(c,ds,condition,seed,'test')
                    if (t/'run.json').exists():
                        completed(t,'a1_prediction',deep=False);result['complete_test']+=1
                except (ValueError,FileNotFoundError,KeyError) as exc:
                    result['incomplete_or_changed'].append(dict(path=str(p),reason=str(exc)))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if require_trained:
        require_all_trained(c)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('audit','check','engineering','status','cache','train','predict','summary'):
        s=sub.add_parser(name);s.add_argument('--config',default='configs/masc_a1.json')
        if name in ('cache','train','predict'):
            s.add_argument('--dataset',choices=('twitter2015','twitter2017'),required=True)
        if name in ('engineering','cache','train','predict'):
            s.add_argument('--device',choices=('cuda','cpu'),default='cuda')
        if name=='cache':
            s.add_argument('--split',choices=('train','dev','test'),required=True)
            s.add_argument('--view',choices=('Q','T','C0','C1'),required=True)
        if name in ('train','predict'):
            s.add_argument('--condition',choices=CONDITIONS,required=True)
            s.add_argument('--seed',type=int,choices=(42,13,87),required=True)
        if name=='summary':
            s.add_argument('--split',choices=('dev','test'),required=True);s.add_argument('--output',required=True)
        if name=='status':s.add_argument('--require-trained',action='store_true')
    a=p.parse_args()
    try:
        c,base=protocol(a.config)
        if a.command=='status':status(c,a.require_trained)
        elif a.command=='audit':
            if (ROOT/c['audit_root']).exists():
                m=completed(ROOT/c['audit_root'],'a0_audit',current_code=False,sources=True)
                if m['identity']['config']!=c or m['identity']['data_config']!=base:
                    raise ValueError('Existing audit belongs to a different protocol')
                print('Reusing verified immutable A0 snapshot and its saved code; no new audit performed.')
            else:
                from .parity_audit import audit
                audit(c,base)
        elif a.command=='check':
            m=completed(ROOT/c['audit_root'],'a0_audit',current_code=False,sources=True)
            if m['identity']['config']!=c:raise ValueError('Audit config differs')
            print('A0 bytes/sources verified; no encoder inference or training.')
        elif a.command=='engineering':
            from .parity_checks import engineering
            engineering(c,base,a.device)
        elif a.command=='cache':
            from .parity_cache import cache
            cache(c,base,a.dataset,a.split,a.view,a.device)
        elif a.command=='train':
            from .parity_train import train
            train(c,base,a.dataset,a.condition,a.seed,a.device)
        elif a.command=='predict':
            from .parity_train import predict
            predict(c,base,a.dataset,a.condition,a.seed,a.device)
        elif a.command=='summary':
            from .parity_summary import summary
            summary(c,base,a.split,ROOT/a.output)
    except (ValueError,FileNotFoundError,FileExistsError) as exc:
        p.exit(2,f'{exc}\n')


if __name__=='__main__':
    main()
