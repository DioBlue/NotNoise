"""Known-answer and audited upstream parity tests; synthetic tensors only."""
import importlib.util
import os
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mmasc.anchor_models import (ECML, build_model, cmd, difference, dirichlet_kl,
                                ecml_objective, misa_objective, opinion)
from mmasc.common import ROOT, config, seed_everything


def reference(relative):
    path = Path(os.environ.get("MASC_REFERENCE_CODE", ROOT / "references")) / relative
    if not path.is_file():
        pytest.skip("Install the optional upstream parity fixtures described in the README")
    spec = importlib.util.spec_from_file_location("audited_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cfg():
    c = deepcopy(config("configs/mechanism_anchors.json"))
    c["training"].update(hidden_size=8, epochs=3, batch_size=5, cpu_threads=1)
    c["misa"]["feedforward_dim"] = 32
    c["input_dims"] = [5, 7]
    return c


@pytest.mark.parametrize("epoch,annealing", [(1, 50), (10, 10), (15, 50)])
def test_ecml_forward_loss_and_gradient_match_audited_upstream(epoch, annealing):
    torch.manual_seed(4)
    original = reference("jiajunsi__RCML/model.py").RCML(2, [[5, 8], [7, 8]], 3)
    local = ECML([5, 7], 8, .1)
    for ref_head, new_head in zip(original.EvidenceCollectors, local.collectors):
        for index in (0, 3):
            new_head[index].load_state_dict(ref_head.net[index].state_dict())
    original.eval(); local.eval()
    x = [torch.randn(4, 5), torch.randn(4, 7)]
    e, joint = original(x)
    out = local(*x)
    torch.testing.assert_close(out["e_joint"], joint)
    torch.testing.assert_close(out["e_text"], e[0])
    torch.testing.assert_close(out["e_image"], e[1])
    labels = torch.tensor([0, 1, 2, 1])
    expected = reference("jiajunsi__RCML/loss_function.py").get_loss(e, joint, labels, epoch, 3, annealing, 1., "cpu")
    actual, parts = ecml_objective(out, labels, epoch, annealing)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    expected.backward(); actual.backward()
    for a, b in zip(original.parameters(), local.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)
    assert float(parts["annealing_lambda"]) == pytest.approx(min(1, epoch / annealing))


def test_dirichlet_closed_form_and_conflict_ordered_pair_factor():
    alpha = torch.tensor([[1., 1., 1.], [2., 4., 8.]], dtype=torch.float64)
    reference_kl = torch.distributions.kl_divergence(torch.distributions.Dirichlet(alpha),
                                                   torch.distributions.Dirichlet(torch.ones_like(alpha)))
    torch.testing.assert_close(dirichlet_kl(alpha), reference_kl)
    zero = opinion(torch.zeros(1, 3))
    torch.testing.assert_close(zero[1], torch.full((1, 3), 1/3))
    assert zero[2].item() == 1
    a, b = torch.tensor([[9., 0., 0.]]), torch.tensor([[0., 9., 0.]])
    _, pa, ua, _ = opinion(a); _, pb, ub, _ = opinion(b)
    conflict = 2 * (.5*(pa-pb).abs().sum(-1)*(1-ua[:,0])*(1-ub[:,0])).mean()
    assert conflict.item() == pytest.approx(2 * .75 * .75 * .75)
    expected = reference("jiajunsi__RCML/loss_function.py").get_dc_loss({0:a,1:b}, "cpu")
    torch.testing.assert_close(conflict, expected)


def test_misa_losses_and_gradients_match_reference_away_from_zero():
    ref = reference("declare-lab__MISA/src/utils/functions.py")
    torch.manual_seed(9)
    for local_fn, ref_fn in ((lambda a,b:cmd(a,b,5), lambda a,b:ref.CMD()(a,b,5)),
                             (difference, ref.DiffLoss())):
        a = torch.randn(7, 8, dtype=torch.float64, requires_grad=True)
        b = torch.randn(7, 8, dtype=torch.float64, requires_grad=True)
        actual, expected = local_fn(a,b), ref_fn(a,b)
        torch.testing.assert_close(actual, expected)
        for g, h in zip(torch.autograd.grad(actual,(a,b),retain_graph=True), torch.autograd.grad(expected,(a,b))):
            torch.testing.assert_close(g,h, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize("n", [1, 5])
def test_zero_moments_and_constant_states_have_finite_zero_gradients(n):
    a = torch.ones(n, 8, requires_grad=True)
    b = torch.ones(n, 8, requires_grad=True)
    loss = cmd(a,b) + difference(a,b)
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
    assert torch.count_nonzero(a.grad) == 0


def test_misa_eval_batch_isolation_and_token_order(cfg):
    seed_everything(42)
    model = build_model("F-full", cfg, [5,7]).eval()
    t, v = torch.randn(4,5), torch.randn(4,7)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        full = model(t,v)
        solo = model(t[:1],v[:1])
        perm = torch.tensor([2,0,3,1]); shuffled = model(t[perm],v[perm])
        tokens = torch.stack([full[k] for k in ("private_text","private_image","s_text","s_image")])
        expected = model.transformer(tokens).transpose(0,1)
    torch.testing.assert_close(full["H"], expected)
    torch.testing.assert_close(full["logits"][:1], solo["logits"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(full["logits"][perm], shuffled["logits"], atol=1e-6, rtol=1e-5)
    assert model.private[0][0].weight.data_ptr() != model.private[1][0].weight.data_ptr()
    assert len([k for k in model.state_dict() if k.startswith("shared.")]) == 2


def test_reconstruction_target_is_not_detached_and_all_modules_train(cfg):
    model = build_model("F-full", cfg, [5,7])
    out = model(torch.randn(6,5), torch.randn(6,7))
    loss, parts = misa_objective(out, torch.tensor([0,1,2,0,1,2]), cfg["misa"])
    expected = parts["ce"] + parts["cmd"] + .3*parts["diff"] + parts["recon"]
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    out = model(torch.randn(6,5), torch.randn(6,7))
    out["reconstructed_text"] = out["reconstructed_text"].detach()
    _, parts = misa_objective(out, torch.tensor([0,1,2,0,1,2]), cfg["misa"])
    grad = torch.autograd.grad(parts["recon_text"], out["r_text"])[0]
    torch.testing.assert_close(grad, 2*(out["r_text"]-out["reconstructed_text"])/out["r_text"].numel())


def test_extreme_finite_ecml_evidence_and_shared_argmax():
    for e in (torch.zeros(4,3), torch.full((4,3), 1e4)):
        e.requires_grad_()
        alpha, p, u, _ = opinion(e)
        out = {f"alpha_{c}":alpha for c in ("text","image","joint")}
        out.update(pd=(p-p).abs().sum(-1), cc=(1-u[:,0]).square())
        loss,_ = ecml_objective(out, torch.tensor([0,1,2,0]), 15, 50)
        loss.backward(); assert torch.isfinite(e.grad).all()
    a,b = torch.tensor([[1.,8.,2.]]),torch.tensor([[2.,9.,3.]])
    assert opinion((a+b)/2)[1].argmax().item() == 1
