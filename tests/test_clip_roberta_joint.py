"""J contract tests use only tiny random models and synthetic media/labels."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import CLIPConfig, CLIPModel

from test_clip_roberta_matrix import tiny as single, batch as single_batch, TRAIN, Tok
from mmasc.clip_roberta_joint_model import JointModel, BLOCKS, optimizer_for, scope_modules, build_model
from mmasc.clip_roberta_joint_data import JointCollator
from mmasc.clip_roberta_joint import protocol, cells, state_hashes, assert_scopes
from mmasc.clip_roberta_matrix_fit import fit
from mmasc.clip_roberta import evaluate
from mmasc.common import file_hash, load_json


def tiny(block="FF", dim=4):
    t, v = single(block, "T", dim), single(block, "V", dim)
    return JointModel(t, t.clip, v.clip, block)


def batch():
    # q=1/2, K=2 -> total length 11/12.
    return dict(input_ids=torch.tensor([[0,5,2,2,3,3,2,2,3,3,2,1],
                                        [0,6,7,2,2,3,3,2,2,3,3,2]]),
                attention_mask=torch.tensor([[1]*11+[0],[1]*12]),
                clip_inputs={co:single_batch(co)["clip_inputs"] for co in ("T", "V")})


@pytest.mark.parametrize("block", list(BLOCKS))
def test_four_scopes_both_branches_checkpoint(block, tmp_path):
    torch.set_num_threads(1)
    m=tiny(block).train(); b=batch(); before=state_hashes(m)
    assert m.roberta.training==BLOCKS[block][1]
    assert all(x.training==BLOCKS[block][0] for x in m.clip.values())
    assert before["projector.T"]==before["projector.V"]
    assert not ({id(p) for p in m.projector.T.parameters()} & {id(p) for p in m.projector.V.parameters()})
    opt=optimizer_for(m,TRAIN)
    ps=[p for g in opt.param_groups for p in g["params"]]
    assert len(ps)==len({id(p) for p in ps})
    assert {id(p) for p in ps}=={id(p) for p in m.parameters() if p.requires_grad}
    torch.nn.functional.cross_entropy(m(**b),torch.tensor([0,2])).backward()
    for name,module in scope_modules(m).items():
        updating=next(module.parameters()).requires_grad
        grads=[p.grad for p in module.parameters()]
        if updating:
            assert all(g is not None and torch.isfinite(g).all() for g in grads),name
            assert any(g.abs().sum()>0 for g in grads),name
        else:
            assert all(g is None for g in grads),name
    opt.step(); after=state_hashes(m); assert_scopes(m,before,after)
    for name,module in scope_modules(m).items():
        assert (before[name]!=after[name])==next(module.parameters()).requires_grad,name
    path=tmp_path/'joint.safetensors'; save_file(m.trainable_state(),path)
    state=load_file(path)
    for tower in ('text','vision'):
        assert any(k.startswith('clip.'+tower+'.') for k in state)==BLOCKS[block][0]
    restored=tiny(block).eval(); restored.load_trainable(state); m.eval()
    with torch.no_grad(): torch.testing.assert_close(m(**b),restored(**b),atol=0,rtol=0)
    with pytest.raises(ValueError,match='scope'): restored.load_trainable({})


def test_global_to_soft_interface_and_positions():
    m=tiny().eval(); b=batch(); captured={}
    def capture(module,args,kwargs): captured.update(kwargs)
    handle=m.roberta.register_forward_pre_hook(capture,with_kwargs=True)
    with torch.no_grad():
        m(**b)
        original=m.roberta.get_input_embeddings()(b['input_ids'])
        for co,tower,field,starts in [('T','text','text_embeds',[4,5]),('V','vision','image_embeds',[8,9])]:
            f=getattr(m.clip[tower](**b['clip_inputs'][co]),field)
            expected=m.projector[co](torch.nn.functional.normalize(f,dim=-1)).reshape(2,2,16)
            for i,start in enumerate(starts):
                torch.testing.assert_close(captured['inputs_embeds'][i,start:start+2],expected[i],atol=0,rtol=0)
        # Query, boundaries and masked pad still use native embeddings.
        for i,ix in [(0,[0,1,2,3,6,7,10,11]),(1,[0,1,2,3,4,7,8,11])]:
            torch.testing.assert_close(captured['inputs_embeds'][i,ix],original[i,ix],atol=0,rtol=0)
        assert captured['position_ids'][0].tolist()==list(range(2,13))+[1]
    handle.remove()


def test_padding_order_evidence_effect_and_input_rejection():
    m=tiny('UU').eval(); b=batch()
    with torch.no_grad():
        y=m(**b)
        rev=deepcopy(b)
        for k in ('input_ids','attention_mask'): rev[k]=rev[k].flip(0)
        for co in ('T','V'): rev['clip_inputs'][co]={k:v.flip(0) for k,v in rev['clip_inputs'][co].items()}
        torch.testing.assert_close(y,m(**rev).flip(0),rtol=1e-5,atol=1e-7)
        changed=deepcopy(b); changed['input_ids'][0,-1]=31
        torch.testing.assert_close(y,m(**changed),rtol=0,atol=0)
        for co in ('T','V'):
            changed=deepcopy(b)
            changed['clip_inputs'][co]={k:v.flip(0) for k,v in changed['clip_inputs'][co].items()}
            assert (y-m(**changed)).abs().max()>1e-7,co
    for co in ('T','V'):
        changed=deepcopy(b); changed['clip_inputs'][co]['labels']=torch.tensor([0,2])
        with pytest.raises(ValueError,match='fields'):m(**changed)
    changed=deepcopy(b); changed['attention_mask'][0,2]=0
    with pytest.raises(ValueError,match='right-padded'):m(**changed)


def test_joint_factory_initialization_matches_v2_and_loads_both_towers(tmp_path):
    from mmasc.clip_roberta_matrix_model import build_model as build_single
    t,v=single('FF','T',512),single('FF','V',512)
    conf=CLIPConfig(text_config=t.clip.config.to_dict(),vision_config=v.clip.config.to_dict(),projection_dim=512)
    full=CLIPModel(conf).eval(); full.save_pretrained(tmp_path/'clip'); t.roberta.save_pretrained(tmp_path/'roberta')
    c=dict(prefix_tokens=2,projector_hidden=8,dropout=0)
    base=dict(models=dict(vision=str(tmp_path/'clip'),text=str(tmp_path/'roberta')))
    states=[]
    for block in BLOCKS:
        torch.manual_seed(42); rng=torch.get_rng_state().clone()
        m=build_model(c,base,'J',block)
        assert torch.equal(rng,torch.get_rng_state())
        states.append(state_hashes(m))
        old=build_single(c,base,'T',block)
        for n,p in old.projector.state_dict().items():
            for co in ('T','V'):torch.testing.assert_close(p,m.projector[co].state_dict()[n],rtol=0,atol=0)
        for n,p in old.classifier.state_dict().items():torch.testing.assert_close(p,m.classifier.state_dict()[n],rtol=0,atol=0)
        for tower in m.clip.values():
            for n,p in tower.state_dict().items():torch.testing.assert_close(p,full.state_dict()[n],rtol=0,atol=0)
    assert all(s==states[0] for s in states)


def test_collator_id_pairing_label_isolation_and_media_hash(tmp_path):
    from PIL import Image
    paths=[]
    for i,color in enumerate(('red','blue')):
        p=tmp_path/f'{i}.png';Image.new('RGB',(8,8),color).save(p);paths.append(p)
    rows=[dict(id=str(i),target='a'*(i+1),text='word'+str(i),label=i,
               image_path=str(p),image_sha256=file_hash(p)) for i,p in enumerate(paths)]
    bank=SimpleNamespace(condition='J',rows=rows,features=np.zeros((2,1),np.float32))
    proc=lambda images,return_tensors:dict(pixel_values=torch.stack([torch.tensor(np.array(im)).permute(2,0,1).float() for im in images]))
    co=JointCollator(dict(prefix_tokens=2,aspect_length=32,clip_length=8),Tok(),Tok(),proc)
    b,tr=co.batch(bank,[1,0],'cpu',trace=True)
    assert [x['id'] for x in tr]==['1','0']
    assert b['attention_mask'].sum(1).tolist()==[12,11]
    assert tr[0]['soft_positions']==dict(T=[5,6],V=[9,10])
    assert tr[1]['soft_positions']==dict(T=[4,5],V=[8,9])
    assert b['clip_inputs']['V']['pixel_values'][0,2,0,0]==255
    before=deepcopy(tr)
    for row in rows:row['label']='SECRET_CHANGED'
    assert co.batch(bank,[1,0],'cpu',trace=True)[1]==before
    assert 'SECRET_CHANGED' not in str(before)
    rows[0]['image_sha256']='bad'
    with pytest.raises(ValueError,match='hash'):co(bank,[0],'cpu')


def test_24_gate_before_test_data_or_model_and_resource_receipt(monkeypatch,tmp_path):
    import mmasc.clip_roberta_joint as mod
    c,base=protocol('configs/clip_roberta_joint_v3.json'); calls=[]
    assert len(cells(c))==24
    monkeypatch.setattr(mod,'verified_training',lambda c,base,*a:calls.append(a[:4]))
    mod.require_all_trained(c,base,torch.device('cpu'),{})
    assert len(calls)==len(set(calls))==24
    def blocked(*a,**kw):raise ValueError('not ready')
    monkeypatch.setattr(mod,'require_all_trained',blocked)
    monkeypatch.setattr(mod,'OnlineBank',lambda *a:pytest.fail('Data accessed before gate'))
    with pytest.raises(ValueError,match='not ready'):mod.predict(c,base,'UU','twitter2015','J',42,torch.device('cpu'),{})
    c['check_root']=str(tmp_path)
    with pytest.raises(FileNotFoundError):mod.train(c,base,'UU','twitter2015','J',42,torch.device('cpu'),{})


@pytest.mark.parametrize('change',[{'runs_root':'runs/clip_roberta_matrix_v2/clip_roberta_joint_bad'},
    {'conditions':['T','V','J']},{'input_order':['aspect','V','T']},{'prefix_tokens':4}])
def test_protocol_rejects_old_root_or_unregistered_design(change,tmp_path):
    import json
    c,_=protocol('configs/clip_roberta_joint_v3.json');c.update(change)
    p=tmp_path/'config.json';p.write_text(json.dumps(c))
    with pytest.raises(ValueError):protocol(str(p))


def test_joint_synthetic_fit_uneven_accumulation_and_selection(tmp_path):
    class Bank:
        condition='J'; ids=['a','b','c','d','e']
        def __len__(self):return len(self.ids)
    def collate(bank,ix,device):
        b=batch(); ix=torch.tensor(np.asarray(ix)%2)
        return dict(input_ids=b['input_ids'][ix],attention_mask=b['attention_mask'][ix],
                    clip_inputs={co:{k:v[ix] for k,v in vals.items()} for co,vals in b['clip_inputs'].items()})
    m=tiny('UU');bank=Bank();y=np.array([0,2,0,2,1]);c=dict(training=TRAIN)
    result=fit(m,bank,bank,y,y,collate,c,42,torch.device('cpu'),tmp_path)
    assert result['completed_steps']==4 and result['completed_epochs']==2
    fresh=tiny('UU');fresh.load_trainable(load_file(tmp_path/'model.safetensors'))
    np.testing.assert_array_equal(evaluate(m,bank,collate,'cpu',2)['logits'],evaluate(fresh,bank,collate,'cpu',2)['logits'])
    history=[load_json(tmp_path/f'epochs/{e:02d}.json') for e in (1,2)]
    expected=max(history,key=lambda r:(r['dev']['metrics']['macro_f1'],-r['dev']['nll'],-r['epoch']))
    assert result['best_epoch']==expected['epoch']


@pytest.mark.parametrize('block',list(BLOCKS))
def test_resource_stage_with_tiny_random_models_only(block,monkeypatch,tmp_path):
    import mmasc.clip_roberta_joint as mod
    c,_=protocol('configs/clip_roberta_joint_v3.json')
    c.update(prefix_tokens=2,aspect_length=2,check_root=str(tmp_path))
    c['training']=dict(TRAIN,cpu_threads=1)
    monkeypatch.setattr(mod,'identity',lambda *a:dict(synthetic=True,block=block))
    monkeypatch.setattr(mod,'OnlineBank',lambda *a:range(2))
    monkeypatch.setattr(mod,'collator',lambda *a:lambda *a:batch())
    monkeypatch.setattr(mod,'build_model',lambda c,base,condition,block:tiny(block))
    mod.resource_check(c,{},block,'J',torch.device('cpu'),{})
    receipt=load_json(mod.receipt_path(c,{},block,'J',{},torch.device('cpu')))
    assert receipt['status']=='passed'
    assert receipt['gradients']=={'clip.text':BLOCKS[block][0],'clip.vision':BLOCKS[block][0],
        'roberta':BLOCKS[block][1],'projector.T':True,'projector.V':True,'classifier':True}
