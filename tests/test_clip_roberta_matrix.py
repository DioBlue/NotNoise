"""Synthetic contracts only: no pretrained weights or research dataset access."""
from types import SimpleNamespace
from copy import deepcopy

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (RobertaConfig, RobertaModel, CLIPTextConfig, CLIPVisionConfig,
                          CLIPTextModelWithProjection, CLIPVisionModelWithProjection)

from mmasc.clip_roberta_model import ClipRoberta, tensor_state_hash
from mmasc.clip_roberta_matrix_model import MatrixModel, BLOCKS, optimizer_for, parameter_counts
from mmasc.clip_roberta_matrix_data import OnlineCollator
from mmasc.clip_roberta_matrix import (cells, require_all_trained, protocol, state_hashes,
                                      assert_scopes, predict, train, require_receipt)
from mmasc.clip_roberta_matrix_fit import fit
from mmasc.clip_roberta import evaluate
from mmasc.common import file_hash, load_json


def tiny(block="FF", condition="T", dim=4):
    torch.manual_seed(42)
    rc = RobertaConfig(vocab_size=40, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=24, max_position_embeddings=80,
        hidden_dropout_prob=0, attention_probs_dropout_prob=0)
    reader = ClipRoberta(RobertaModel(rc,add_pooling_layer=False), prefix_tokens=2,
        projector_hidden=8,clip_dim=dim,mode="finetune" if BLOCKS[block][1] else "frozen",dropout=0)
    kw = dict(hidden_size=16,intermediate_size=24,num_hidden_layers=1,num_attention_heads=2,
              projection_dim=dim,attention_dropout=0)
    if condition == "T":
        clip = CLIPTextModelWithProjection(CLIPTextConfig(**kw,vocab_size=40,max_position_embeddings=8,
                                                          bos_token_id=0,eos_token_id=2,pad_token_id=1))
    else:
        clip = CLIPVisionModelWithProjection(CLIPVisionConfig(**kw,image_size=8,patch_size=4))
    return MatrixModel(reader,clip,condition,block)


def batch(condition="T"):
    if condition == "T":
        ci = dict(input_ids=torch.tensor([[0,8,9,2,1,1,1,1],[0,7,8,9,10,2,1,1]]),
                  attention_mask=torch.tensor([[1,1,1,1,0,0,0,0],[1,1,1,1,1,1,0,0]]))
    else:
        ci = dict(pixel_values=torch.linspace(-1,1,384).reshape(2,3,8,8))
    return dict(input_ids=torch.tensor([[0,5,2,2,3,3,2,1],[0,6,7,2,2,3,3,2]]),
                attention_mask=torch.tensor([[1,1,1,1,1,1,1,0],[1]*8]),clip_inputs=ci)


TRAIN = dict(clip_lr=1e-3,roberta_lr=2e-3,projector_lr=1e-2,weight_decay=.01,
             epochs=2,batch_size=3,micro_batch_size=2,warmup_ratio=.1,gradient_clip_norm=1.)


@pytest.mark.parametrize("block",list(BLOCKS))
@pytest.mark.parametrize("condition",["T","V"])
def test_eight_scopes_gradients_updates_and_checkpoint(block,condition,tmp_path):
    m=tiny(block,condition).train(); b=batch(condition); before=state_hashes(m)
    assert m.clip.training == BLOCKS[block][0] and m.roberta.training == BLOCKS[block][1]
    opt=optimizer_for(m,TRAIN)
    params=[p for g in opt.param_groups for p in g["params"]]
    assert len(params)==len({id(p) for p in params})
    assert {id(p) for p in params}=={id(p) for p in m.parameters() if p.requires_grad}
    expectedlr={"clip":TRAIN["clip_lr"],"roberta":TRAIN["roberta_lr"],"head":TRAIN["projector_lr"]}
    assert all(g["lr"]==expectedlr[g["scope"]] for g in opt.param_groups)
    torch.nn.functional.cross_entropy(m(**b),torch.tensor([0,2])).backward()
    for scope,ct in parameter_counts(m).items():
        ps=list(getattr(m,scope).parameters())
        if ct["trainable"]:
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in ps), scope
        else:
            assert all(p.grad is None for p in ps),scope
    opt.step(); after=state_hashes(m); assert_scopes(m,before,after)
    for scope,ct in parameter_counts(m).items():
        assert (before[scope]!=after[scope]) == bool(ct["trainable"])
    p=tmp_path/"model.safetensors"; save_file(m.trainable_state(),p)
    restored=tiny(block,condition); restored.load_trainable(load_file(p)); m.eval(); restored.eval()
    with torch.no_grad(): torch.testing.assert_close(m(**b),restored(**b),rtol=0,atol=0)
    assert any(k.startswith("clip.") for k in load_file(p)) == BLOCKS[block][0]
    with pytest.raises(ValueError,match="scope"): restored.load_trainable({})


@pytest.mark.parametrize("block",["FF","FU"])
@pytest.mark.parametrize("condition",["T","V"])
def test_frozen_online_matches_v1_features(block,condition):
    m=tiny(block,condition).eval(); b=batch(condition)
    with torch.no_grad():
        o=m.clip(**b["clip_inputs"])
        f=o.text_embeds if condition=="T" else o.image_embeds
        f=torch.nn.functional.normalize(f.float(),dim=-1)
        expected=ClipRoberta.forward(m,b["input_ids"],b["attention_mask"],f)
        torch.testing.assert_close(m(**b),expected,rtol=0,atol=0)


def test_downstream_initializations_equal_across_all_eight():
    values=[{k:v for k,v in state_hashes(tiny(b,c)).items() if k!="clip"} for b in BLOCKS for c in ("T","V")]
    assert all(v==values[0] for v in values)


def test_full_checkpoint_loading_and_factory_rng(tmp_path):
    from transformers import CLIPModel, CLIPConfig
    from mmasc.clip_roberta_matrix_model import build_model
    # Synthetic full CLIP checkpoint, same container layout as local CLIP-B/32.
    t=tiny("FF","T",dim=512); v=tiny("FF","V",dim=512)
    conf=CLIPConfig(text_config=t.clip.config.to_dict(),vision_config=v.clip.config.to_dict(),projection_dim=512)
    full=CLIPModel(conf).eval(); full.save_pretrained(tmp_path/"clip")
    t.roberta.save_pretrained(tmp_path/"roberta")
    c=dict(prefix_tokens=2,projector_hidden=8,dropout=0)
    base=dict(models=dict(vision=str(tmp_path/"clip"),text=str(tmp_path/"roberta")))
    downstream=[]
    for block in BLOCKS:
        for condition in ("T","V"):
            torch.manual_seed(100); rng=torch.get_rng_state().clone()
            m=build_model(c,base,condition,block).eval()
            assert torch.equal(rng,torch.get_rng_state())
            downstream.append({k:v for k,v in state_hashes(m).items() if k!="clip"})
            for n,p in m.clip.state_dict().items(): torch.testing.assert_close(p,full.state_dict()[n],rtol=0,atol=0)
            ci=batch(condition)["clip_inputs"]
            with torch.no_grad():
                actual=m.clip(**ci)
                expected=full.get_text_features(**ci) if condition=="T" else full.get_image_features(**ci)
                torch.testing.assert_close(actual.text_embeds if condition=="T" else actual.image_embeds,expected)
    assert all(x==downstream[0] for x in downstream)


@pytest.mark.parametrize("condition",["T","V"])
def test_input_order_padding_and_evidence_are_effective(condition):
    m=tiny("UU",condition).eval(); b=batch(condition)
    with torch.no_grad():
        original=m(**b)
        rev={k:v.flip(0) for k,v in b.items() if k!="clip_inputs"}
        rev["clip_inputs"]={k:v.flip(0) for k,v in b["clip_inputs"].items()}
        torch.testing.assert_close(original,m(**rev).flip(0),rtol=1e-5,atol=1e-7)
        changed=deepcopy(b); changed["input_ids"][0,-1]=30
        torch.testing.assert_close(original,m(**changed),rtol=0,atol=0)
        changed=deepcopy(b); changed["clip_inputs"]={k:v.flip(0) for k,v in b["clip_inputs"].items()}
        assert (original-m(**changed)).abs().max()>1e-7
    with pytest.raises(ValueError,match="fields"):
        m(**dict(b,clip_inputs=dict(b["clip_inputs"],label=torch.tensor([0,2]))))


class Tok:
    bos_token_id=0; eos_token_id=2; unk_token_id=3; pad_token_id=1
    def __call__(self,texts,**kw):
        values=[[0]+[4+ord(c)%30 for c in x][:3]+[2] for x in texts]
        if not kw.get("add_special_tokens",True): values=[v[1:-1] for v in values]
        if kw.get("return_tensors"):
            width=kw["max_length"]
            return dict(input_ids=torch.tensor([v+[1]*(width-len(v)) for v in values]),
                        attention_mask=torch.tensor([[1]*len(v)+[0]*(width-len(v)) for v in values]))
        return dict(input_ids=values)


def test_collator_modality_allowlist(tmp_path):
    from PIL import Image
    p=tmp_path/"image.png"; Image.new("RGB",(8,8),"red").save(p)
    row=dict(id="x",target="cat",text="good",label=2,image_path=str(p),image_sha256=file_hash(p))
    co=OnlineCollator(dict(prefix_tokens=2,aspect_length=32,clip_length=8),Tok(),Tok(),
        lambda images,return_tensors: {"pixel_values":torch.tensor(np.asarray(images[0]).copy()).permute(2,0,1)[None].float()})
    bank=SimpleNamespace(rows=[row],features=np.zeros((1,1),np.float32),condition="T")
    t=co(bank,[0],"cpu"); row["image_path"]="DOES_NOT_EXIST"; row["label"]=0
    assert torch.equal(t["clip_inputs"]["input_ids"],co(bank,[0],"cpu")["clip_inputs"]["input_ids"])
    row["image_path"]=str(p); bank.condition="V"; v=co(bank,[0],"cpu")
    row["text"]=object()  # must not tokenize/read hidden tweet
    assert torch.equal(v["clip_inputs"]["pixel_values"],co(bank,[0],"cpu")["clip_inputs"]["pixel_values"])
    row["image_sha256"]="bad"
    with pytest.raises(ValueError,match="hash"): co(bank,[0],"cpu")


def test_all_48_gate_and_no_early_data_access(monkeypatch):
    import mmasc.clip_roberta_matrix as mod
    c,_=protocol("configs/clip_roberta_matrix_v2.json"); calls=[]
    monkeypatch.setattr(mod,"verified_training",lambda c,base,*args:calls.append(args[:4]))
    require_all_trained(c,{},torch.device("cpu"),{})
    assert len(calls)==48 and len(set(calls))==48
    def blocked(*a,**k): raise ValueError("not ready")
    monkeypatch.setattr(mod,"require_all_trained",blocked)
    monkeypatch.setattr(mod,"require_receipt",blocked)
    monkeypatch.setattr(mod,"OnlineBank",lambda *a:pytest.fail("Data opened before gate"))
    with pytest.raises(ValueError,match="not ready"): predict(c,{},"UU","twitter2015","V",42,torch.device("cpu"),{})
    with pytest.raises(ValueError,match="not ready"): train(c,{},"UU","twitter2015","V",42,torch.device("cpu"),{})


def test_missing_v2_resource_receipt_blocks(tmp_path):
    c,base=protocol("configs/clip_roberta_matrix_v2.json"); c["check_root"]=str(tmp_path)
    with pytest.raises(FileNotFoundError): require_receipt(c,base,"UU","V",{},torch.device("cpu"))


def test_synthetic_fit_and_selected_checkpoint(tmp_path):
    class Bank:
        condition="T"; ids=["a","b","c","d","e"]
        def __len__(self): return len(self.ids)
    def collate(bank,ix,device):
        b=batch(); ix=torch.tensor(np.asarray(ix)%2)
        return {"input_ids":b["input_ids"][ix],"attention_mask":b["attention_mask"][ix],
                "clip_inputs":{k:v[ix] for k,v in b["clip_inputs"].items()}}
    m=tiny("UU"); bank=Bank(); y=np.array([0,2,0,2,1]); c=dict(training=TRAIN)
    result=fit(m,bank,bank,y,y,collate,c,42,torch.device("cpu"),tmp_path)
    assert result["completed_steps"]==4 and result["completed_epochs"]==2
    fresh=tiny("UU"); fresh.load_trainable(load_file(tmp_path/"model.safetensors"))
    a=evaluate(m,bank,collate,torch.device("cpu"),2)
    b=evaluate(fresh,bank,collate,torch.device("cpu"),2)
    np.testing.assert_array_equal(a["logits"],b["logits"])
    history=[load_json(tmp_path/f"epochs/{e:02d}.json") for e in (1,2)]
    expected=max(history,key=lambda r:(r["dev"]["metrics"]["macro_f1"],-r["dev"]["nll"],-r["epoch"]))
    assert result["best_epoch"]==expected["epoch"]
