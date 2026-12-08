"""Full two-view ECML/MISA mechanisms; no interventions or optional metrics.

ECML: Xu et al., AAAI 2024; RCML c9c5ab41e6fe62a85e5f6441a4dc7b568e1fa421.
Independent formula implementation, reduction checked against official code.
MISA: Hazarika et al., ACM MM 2020; ec42faddde0d210cf7368aebf2118fe9570e7102.
Two-view adaptation; see MISA_LICENSE.txt for the upstream notice.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

CONDITIONS = ("C-A50", "C-A10", "F-full")


def opinion(evidence):
    alpha = evidence + 1
    strength = alpha.sum(-1, keepdim=True)
    return alpha, alpha / strength, 3 / strength, evidence / strength


def dirichlet_kl(alpha):
    """KL(Dir(alpha)||Dir(ones)), one scalar per sample."""
    strength = alpha.sum(-1)
    return (torch.lgamma(strength) - torch.lgamma(alpha).sum(-1)
            - torch.lgamma(alpha.new_tensor(float(alpha.shape[-1])))
            + ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(strength)[:, None])).sum(-1))


class ECML(nn.Module):
    def __init__(self, dims, hidden, dropout):
        super().__init__()
        self.collectors = nn.ModuleList([
            nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(hidden, 3), nn.Softplus()) for d in dims])

    def forward(self, text, image):
        evidence = [m(x) for m, x in zip(self.collectors, (text, image))]
        evidence.append((evidence[0] + evidence[1]) / 2)
        out = {}
        for name, e in zip(("text", "image", "joint"), evidence):
            a, p, u, b = opinion(e)
            out.update({f"e_{name}": e, f"alpha_{name}": a, f"p_{name}": p,
                        f"u_{name}": u, f"b_{name}": b})
        out["pd"] = .5 * (out["p_text"] - out["p_image"]).abs().sum(-1)
        out["cc"] = ((1 - out["u_text"]) * (1 - out["u_image"])).squeeze(-1)
        a = out["alpha_joint"]
        out["log_probabilities"] = a.log() - a.sum(-1, keepdim=True).log()
        out["probabilities"] = out["p_joint"]
        return out


def ecml_objective(out, labels, epoch, annealing, conflict_weight=1.):
    lam = min(1., epoch / annealing)
    one_hot = F.one_hot(labels, 3)
    parts = {}
    edl = []
    for name in ("text", "image", "joint"):
        alpha = out[f"alpha_{name}"]
        data = (torch.digamma(alpha.sum(-1)) - torch.digamma(alpha).gather(1, labels[:, None]).squeeze(1)).mean()
        kl = dirichlet_kl((alpha - 1) * (1 - one_hot) + 1).mean()
        parts.update({f"edl_data_{name}": data, f"kl_{name}": kl, f"edl_{name}": data + lam * kl})
        edl.append(parts[f"edl_{name}"])
    parts["edl_mean"] = torch.stack(edl).mean()
    parts["conflict"] = 2 * (out["pd"] * out["cc"]).mean()
    parts["annealing_lambda"] = out["pd"].new_tensor(lam)
    loss = parts["edl_mean"] + conflict_weight * parts["conflict"]
    return loss, parts


def cmd(a, b, moments=5):
    ma, mb = a.mean(0), b.mean(0)
    ca, cb = a - ma, b - mb
    # vector_norm supplies the finite zero subgradient at identical moments.
    return torch.linalg.vector_norm(ma - mb) + sum(
        torch.linalg.vector_norm(ca.pow(k).mean(0) - cb.pow(k).mean(0))
        for k in range(2, moments + 1))


def difference(a, b):
    a, b = a - a.mean(0, keepdim=True), b - b.mean(0, keepdim=True)
    a = a / (a.norm(p=2, dim=1, keepdim=True).detach() + 1e-6)
    b = b / (b.norm(p=2, dim=1, keepdim=True).detach() + 1e-6)
    return (a.T @ b).square().mean()


class MISA(nn.Module):
    def __init__(self, dims, hidden, settings):
        super().__init__()
        self.project = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                                   nn.LayerNorm(hidden)) for d in dims])
        self.private = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden), nn.Sigmoid()) for _ in dims])
        self.shared = nn.Sequential(nn.Linear(hidden, hidden), nn.Sigmoid())
        self.reconstruct = nn.ModuleList([nn.Linear(hidden, hidden) for _ in dims])
        layer = nn.TransformerEncoderLayer(hidden, settings["attention_heads"],
            dim_feedforward=settings["feedforward_dim"], dropout=settings["attention_dropout"],
            activation="relu", layer_norm_eps=1e-5, batch_first=False, norm_first=False)
        self.transformer = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.classifier = nn.Sequential(nn.Linear(hidden * 4, hidden * 2),
            nn.Dropout(settings["head_dropout"]), nn.ReLU(), nn.Linear(hidden * 2, 3))

    def forward(self, text, image):
        out = {}
        for i, (name, x) in enumerate(zip(("text", "image"), (text, image))):
            r = self.project[i](x)
            s, p = self.shared(r), self.private[i](r)
            out.update({f"r_{name}": r, f"s_{name}": s, f"private_{name}": p,
                        f"reconstructed_{name}": self.reconstruct[i](s + p)})
        tokens = torch.stack([out[k] for k in ("private_text", "private_image", "s_text", "s_image")])
        out["H"] = self.transformer(tokens).transpose(0, 1).contiguous()
        out["logits"] = self.classifier(out["H"].flatten(1))
        out["log_probabilities"] = out["logits"].log_softmax(-1)
        out["probabilities"] = out["log_probabilities"].exp()
        return out


def misa_objective(out, labels, settings):
    parts = {"ce": F.nll_loss(out["log_probabilities"], labels),
        "cmd": cmd(out["s_text"], out["s_image"], settings["cmd_moments"]),
        "diff_text": difference(out["s_text"], out["private_text"]),
        "diff_image": difference(out["s_image"], out["private_image"]),
        "diff_private": difference(out["private_text"], out["private_image"]),
        "recon_text": F.mse_loss(out["reconstructed_text"], out["r_text"]),
        "recon_image": F.mse_loss(out["reconstructed_image"], out["r_image"])}
    parts["diff"] = parts["diff_text"] + parts["diff_image"] + parts["diff_private"]
    parts["recon"] = (parts["recon_text"] + parts["recon_image"]) / 2
    total = parts["ce"] + sum(settings[f"{key}_weight"] * parts[key] for key in ("cmd", "diff", "recon"))
    return total, parts


def build_model(condition, cfg, dims=(768, 1280)):
    if condition not in CONDITIONS:
        raise ValueError("Only the three full-anchor conditions are implemented")
    hidden = cfg["training"]["hidden_size"]
    return MISA(dims, hidden, cfg["misa"]) if condition == "F-full" else ECML(dims, hidden, cfg["ecml"]["dropout"])


def objective(condition, cfg, out, labels, epoch):
    if condition == "F-full":
        return misa_objective(out, labels, cfg["misa"])
    return ecml_objective(out, labels, epoch, cfg["ecml"]["annealing"][condition], cfg["ecml"]["conflict_weight"])
