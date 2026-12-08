"""Contract tests with tiny random backbones, no downloads or test-set access."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import RobertaConfig, RobertaModel
from safetensors.torch import load_file

from mmasc.clip_roberta_model import ClipRoberta, tensor_state_hash
from mmasc.clip_roberta_data import Collator, check_disjoint, payload, labels_for, verify_files
from mmasc.clip_roberta import evaluate, fit, scored


def model(mode="frozen"):
    torch.manual_seed(42)
    r = RobertaModel(RobertaConfig(vocab_size=40, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=24, max_position_embeddings=80,
        hidden_dropout_prob=0, attention_probs_dropout_prob=0), add_pooling_layer=False)
    return ClipRoberta(r, prefix_tokens=2, projector_hidden=8, clip_dim=4, mode=mode, dropout=0)


def batch():
    return dict(input_ids=torch.tensor([[0, 5, 2, 2, 3, 3, 2, 1], [0, 6, 7, 2, 2, 3, 3, 2]]),
        attention_mask=torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0], [1]*8]),
        features=torch.tensor([[1., 0, 0, 0], [0, 1., 0, 0]]))


def test_frozen_gradient_and_optimizer_scope():
    m = model().train(); before = tensor_state_hash(m.roberta.state_dict())
    assert not m.roberta.training
    loss = torch.nn.functional.cross_entropy(m(**batch()), torch.tensor([0, 2])); loss.backward()
    assert any(p.grad.abs().sum() > 0 for p in m.projector.parameters())
    assert all(p.grad is None for p in m.roberta.parameters())
    torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=0.01).step()
    assert before == tensor_state_hash(m.roberta.state_dict())


def test_finetune_backbone_gradient():
    m = model("finetune").train()
    m(**batch()).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.roberta.parameters())


def test_padding_and_batch_order_invariance():
    m = model().eval(); b = batch()
    with torch.no_grad():
        both = m(**b)
        one = m(**{k: v[:1, :7] if k != "features" else v[:1] for k, v in b.items()})
        reverse = m(**{k: v.flip(0) for k, v in b.items()}).flip(0)
        b["input_ids"][0, -1] = 17
        padded = m(**b)
    torch.testing.assert_close(both[:1], one, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(both, reverse, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(both, padded, atol=1e-6, rtol=1e-6)


def test_evidence_and_query_reach_logits():
    m = model().eval(); b = batch()
    with torch.no_grad():
        x = m(**b)
        changed = dict(b, features=b["features"].flip(0))
        assert (x - m(**changed)).abs().max() > 1e-7
        changed = dict(b, input_ids=b["input_ids"].clone())
        changed["input_ids"][:, 1] = 19
        assert (x - m(**changed)).abs().max() > 1e-7


def test_paired_initialization_and_strict_checkpoint():
    a, b = model(), model()
    assert tensor_state_hash(a.trainable_state()) == tensor_state_hash(b.trainable_state())
    with pytest.raises(ValueError, match="scope"):
        b.load_trainable({})
    state = a.trainable_state(); state["classifier.1.weight"] = torch.zeros(4, 16)
    with pytest.raises(ValueError, match="shape"):
        b.load_trainable(state)


def test_visible_field_isolation():
    r = dict(text="a", target="q", label=2, image_path="x", image_sha256="h")
    assert payload(r, "T") == {"text": "a"}
    assert payload(r, "V") == {"image_path": "x", "image_sha256": "h"}
    changed = dict(r, text="different", label=0, target="different")
    assert payload(r, "V") == payload(changed, "V")
    assert payload(r, "T") == payload(dict(r, image_path="other", label=0), "T")


def test_split_overlap_guard():
    a = dict(id="a", group_id="a", text="hello", image_sha256="a")
    b = dict(id="b", group_id="b", text="other", image_sha256="b")
    check_disjoint(dict(train=[a], dev=[b]))
    for field in ("id", "group_id", "text", "image_sha256"):
        with pytest.raises(ValueError, match="overlap"):
            check_disjoint(dict(train=[a], dev=[dict(b, **{field: a[field]})]))


class TinyBank:
    def __init__(self, n):
        self.ids = [str(i) for i in range(n)]; self.condition = "T"
    def __len__(self): return len(self.ids)


def tiny_collate(bank, ix, device):
    b = batch()
    return {k: v[torch.as_tensor(ix) % 2].to(device) for k, v in b.items()}


def test_fit_uneven_batches_selection_and_disk_reload(tmp_path):
    torch.set_num_threads(1)
    m = model(); before = tensor_state_hash(m.roberta.state_dict())
    c = dict(training=dict(batch_size=3, micro_batch_size=2, epochs=2, projector_lr=.01,
                           roberta_lr=.001, weight_decay=.01, warmup_ratio=.1, gradient_clip_norm=1))
    bank = TinyBank(5); y = np.array([0, 2, 0, 2, 0])
    result = fit(m, bank, bank, y, y, tiny_collate, c, 42, torch.device("cpu"), tmp_path)
    assert result["completed_steps"] == 4
    assert before == tensor_state_hash(m.roberta.state_dict())
    rebuilt = model(); rebuilt.load_trainable(load_file(tmp_path / "model.safetensors"))
    a = evaluate(m, bank, tiny_collate, "cpu", 2)
    b = evaluate(rebuilt, bank, tiny_collate, "cpu", 2)
    np.testing.assert_array_equal(a["logits"], b["logits"])
    assert len((tmp_path / "selected_dev/predictions.jsonl").read_text().splitlines()) == 5


def test_label_alignment_rejects_missing_duplicate_or_invalid(tmp_path):
    import mmasc.clip_roberta_data as d
    from unittest.mock import patch
    from mmasc.common import write_jsonl
    p = tmp_path / "labels.jsonl"
    write_jsonl(p, [dict(id="b", label=2), dict(id="a", label=0)])
    with patch.object(d, "prepared", return_value=p):
        y, _ = labels_for({}, "x", "train", ["a", "b"])
        assert y.tolist() == [0, 2]
        for rows in ([dict(id="a", label=0)], [dict(id="a", label=0)]*2,
                     [dict(id="a", label=9), dict(id="b", label=0)]):
            write_jsonl(p, rows)
            with pytest.raises(ValueError): labels_for({}, "x", "train", ["a", "b"])


def test_cache_tamper_rejected(tmp_path):
    from mmasc.common import file_hash
    f = tmp_path / "feature"; f.write_text("original")
    meta = dict(status="complete", files={"feature": file_hash(f)})
    verify_files(tmp_path, meta)
    f.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"): verify_files(tmp_path, meta)


def test_collator_places_prefix_and_does_not_truncate_aspect():
    class Tokenizer:
        bos_token_id=0; eos_token_id=2; pad_token_id=1; unk_token_id=3
        def __call__(self, texts, **kwargs): return {"input_ids": [[5]*len(t) for t in texts]}
    b = SimpleNamespace(rows=[dict(target="q", text="SECRET"), dict(target="qq")],
                        condition="V", features=np.ones((2, 4), dtype=np.float32))
    collate = Collator(dict(aspect_length=2, prefix_tokens=2), Tokenizer())
    out = collate(b, [0, 1], "cpu")
    assert out["input_ids"].tolist() == [[0,5,2,2,3,3,2,1],[0,5,5,2,2,3,3,2]]
    b.rows[0]["target"] = "qqq"
    with pytest.raises(ValueError, match="over budget"): collate(b, [0], "cpu")


def test_accumulation_matches_full_batch_with_uneven_tail(tmp_path):
    a, b = model(), model(); bank = TinyBank(5); y = np.array([0,2,0,2,0])
    base = dict(batch_size=3, epochs=1, projector_lr=.01, roberta_lr=.001,
                weight_decay=.01, warmup_ratio=0., gradient_clip_norm=1)
    for m, micro, name in ((a, 2, "micro"), (b, 3, "full")):
        out = tmp_path / name; out.mkdir()
        fit(m, bank, bank, y, y, tiny_collate, dict(training=dict(base,micro_batch_size=micro)),
            42, torch.device("cpu"), out)
    for n, p in a.trainable_state().items():
        torch.testing.assert_close(p, b.trainable_state()[n], atol=1e-7, rtol=1e-5)


def test_three_class_scorer_known_answer():
    logits = np.array([[3.,0.,0.]] * 3)
    lp = torch.from_numpy(logits).log_softmax(-1).numpy()
    r = scored(dict(logits=logits, log_probabilities=lp), np.array([0,1,2]))
    assert r["metrics"]["accuracy"] == pytest.approx(1/3)
    assert r["metrics"]["macro_f1"] == pytest.approx(1/6)
    assert r["confusion_matrix"] == [[1,0,0],[1,0,0],[1,0,0]]


def test_real_cache_writer_loader_reuse_and_wrong_condition(tmp_path, monkeypatch):
    import mmasc.clip_roberta_data as d
    from mmasc.common import write_jsonl
    rows = [dict(id="one", dataset="ds", split="train", target="q", text="t", group_id="g")]
    manifest = tmp_path / "train.inputs.jsonl"; write_jsonl(manifest, rows)
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "prepared", lambda *a: manifest)
    calls = []
    def fake_extract(*args):
        calls.append(1)
        x = np.zeros((1, 512), dtype=np.float32); x[:, 0] = 1
        return x, [dict(id="one", condition="T")], dict(unique_inputs=1)
    monkeypatch.setattr(d, "extract", fake_extract)
    monkeypatch.setattr(d, "code_identity", lambda: {"test": "frozen-code"})
    c = dict(cache_root="cache", feature_batch_size=2, clip_length=77)
    for _ in range(2): d.ensure_cache(c, {}, "ds", "train", "T", "cpu", {})
    assert len(calls) == 1
    bank = d.Bank(c, {}, "ds", "train", "T", "cpu", {})
    assert bank.ids == ["one"] and bank.features.shape == (1,512)
    from mmasc.common import load_json, save_json
    record = tmp_path / "cache/ds/T/train/run.json"
    meta = load_json(record); meta["identity"]["condition"] = "V"; save_json(record, meta)
    with pytest.raises(ValueError, match="identity"):
        d.Bank(c, {}, "ds", "train", "T", "cpu", {})


def test_real_cache_writer_loader_reuse_and_wrong_condition(tmp_path, monkeypatch):
    import mmasc.clip_roberta_data as d
    from mmasc.common import write_jsonl
    rows = [dict(id="one", dataset="ds", split="train", target="q", text="t", group_id="g")]
    manifest = tmp_path / "train.inputs.jsonl"; write_jsonl(manifest, rows)
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "prepared", lambda *a: manifest)
    calls = []
    def fake_extract(*args):
        calls.append(1)
        x = np.zeros((1, 512), dtype=np.float32); x[:, 0] = 1
        return x, [dict(id="one", condition="T")], dict(unique_inputs=1)
    monkeypatch.setattr(d, "extract", fake_extract)
    monkeypatch.setattr(d, "code_identity", lambda: {"test": "frozen-code"})
    c = dict(cache_root="cache", feature_batch_size=2, clip_length=77)
    for _ in range(2): d.ensure_cache(c, {}, "ds", "train", "T", "cpu", {})
    assert len(calls) == 1
    bank = d.Bank(c, {}, "ds", "train", "T", "cpu", {})
    assert bank.ids == ["one"] and bank.features.shape == (1,512)
    from mmasc.common import load_json, save_json
    record = tmp_path / "cache/ds/T/train/run.json"
    meta = load_json(record); meta["identity"]["condition"] = "V"; save_json(record, meta)
    with pytest.raises(ValueError, match="identity"):
        d.Bank(c, {}, "ds", "train", "T", "cpu", {})
