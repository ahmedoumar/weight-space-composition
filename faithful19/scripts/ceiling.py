#!/usr/bin/env python3
"""Step 1 (diagnostic, not an edit): how far could each faithful edit family go on one-token counts (t = 1-9)?

Uses the main study's teacher-forced TRAIN captures (2,160 images; 966 with t <= 9) at step 0, the only decision
that matters for t <= 9 besides <end> at step 1. Ceilings use unlimited calibration, so they are upper bounds for
what a budget-limited edit could reach, not results.

  baseline        unedited model, exact (full-vocabulary argmax at steps 0 and 1)
  lens@l          the model's own readout applied to the residual after layer l (no edit)
  respacing       lm_head re-spacing (faithful/ remap) with anchors from ALL clean train images, exact
  reader          one weight-derived scalar (a neuron's gate or up pre-activation, or its activation) at its
                  layer's MLP input; decoded by nearest class mean, centroids from one half, scored on the other.
                  This is the ceiling of a programmed threshold circuit that reads that scalar.
  ridge (fitted)  reference only, outside the rules: 1024-d ridge count reader at the layer-27 MLP input, split-half
Outputs tables/ceiling.csv, tables/ceiling_readers.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parents[1]
MAIN = HERE.parent
sys.path.insert(0, str(MAIN / "faithful" / "scripts"))
from remap import new_rows, p_of, peak_position  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
f = safe_open(str(MAIN / "model" / "model.safetensors"), "pt")
P = "language_model.model."
L = 28
ANSWER = [151645] + list(range(15, 25))
W = f.get_tensor("language_model.lm_head.weight").to(dev).float()
g_fin = f.get_tensor(P + "norm.weight").float()
Wo = torch.stack([f.get_tensor(P + f"layers.{l}.self_attn.o_proj.weight").float() for l in range(L)])
rng = np.random.default_rng(0)

# ---- data: train, t <= 9, Clean + Load
Z = [np.load(MAIN / "cache" / f"tf_{d}_train.npz") for d in ("clean", "load")]
dom = np.concatenate([[d] * len(z["t"]) for d, z in zip(("clean", "load"), Z)])
keep = np.concatenate([z["t"] for z in Z]) <= 9
cat = lambda k: np.concatenate([z[k] for z in Z])[keep]  # noqa: E731
t, dom = cat("t"), dom[keep]
final, target, valid = cat("final"), cat("target"), cat("valid")
comp = torch.tensor(cat("comp")[:, 0]).float()                           # step 0 only: [n, 1+L, w]
heads = torch.tensor(cat("heads")[:, 0]).float()                          # [n, L, 2048]
mlpin27 = torch.tensor(cat("mlpin")[:, 0]).float()
n = len(t)
half = rng.permutation(n) < n // 2                                        # split for centroid / scoring
print(f"{n} train images with t <= 9 ({(dom == 'clean').sum()} clean)")


def exact(final_states, answer_rows=None):
    """Greedy-correct iff full-vocab argmax equals the target at every valid step."""
    x = torch.tensor(final_states).to(dev).to(torch.bfloat16).float()
    logit = x @ W.T
    if answer_rows is not None:
        logit[..., ANSWER] = x @ answer_rows.to(dev).to(torch.bfloat16).float().T
    tok = torch.tensor(ANSWER, device=dev)[torch.tensor(np.maximum(target, 0), device=dev)]
    ok = (logit.argmax(-1) == tok) | ~torch.tensor(valid, device=dev)
    return ok.all(1).cpu().numpy()


rows = []
ok = exact(final)
rows.append(dict(family="baseline (unedited)", acc=ok.mean(), acc_clean=ok[dom == "clean"].mean(),
                 acc_load=ok[dom == "load"].mean(), note="exact, steps 0+1"))

# ---- re-spacing with unlimited calibration
z_like = dict(t=t, domain=dom, logits=cat("logits"))
for src in ("clean", "pooled"):
    obs = {}
    for i in range(n):
        if 2 <= t[i] <= 9 and (src == "pooled" or dom[i] == "clean"):
            obs.setdefault(int(t[i]), []).append(peak_position(z_like["logits"][i, 0]))
    anc, run = [], -1.0
    for k in sorted(obs):
        run = max(run + 0.3 if anc else -1.0, float(np.mean(obs[k])))
        anc.append((k, run, len(obs[k])))
    ok = exact(final, new_rows(p_of(anc)))
    rows.append(dict(family=f"re-spacing, anchors from all {src} train", acc=ok.mean(),
                     acc_clean=ok[dom == "clean"].mean(), acc_load=ok[dom == "load"].mean(),
                     note="anchors " + " ".join(f"{a}:{b:.2f}" for a, b, _ in anc)))

# ---- residual and MLP inputs at every layer (step 0)
attn = torch.einsum("lwd,nld->nlw", Wo, heads)                            # [n, L, w]
mlp = comp[:, 1:]
before = comp[:, :1] + torch.cat([torch.zeros_like(attn[:, :1]), (attn + mlp).cumsum(1)[:, :-1]], 1)  # resid in, [n,L,w]
mid = before + attn                                                       # input to each layer's MLP norm


def rmsnorm(r, g):
    return g * r / r.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


g27 = f.get_tensor(P + "layers.27.post_attention_layernorm.weight").float()
rec = rmsnorm(mid[:, 27], g27)
print(f"MLP-27 input reconstruction rel. error {float((rec - mlpin27).norm() / mlpin27.norm()):.4f}")


def nearest_mean_acc(s):
    """Ceiling of a threshold circuit on scalar s: centroids per t on one half, nearest centroid on the other."""
    s = np.asarray(s, float)
    accs = []
    for a, b in ((half, ~half), (~half, half)):
        mu = np.array([s[a & (t == k)].mean() for k in range(1, 10)])
        pred = np.abs(s[b][:, None] - mu[None]).argmin(1) + 1
        accs.append((pred == t[b]).mean())
    return float(np.mean(accs))


# lens per layer
E = W[ANSWER].cpu() * g_fin
for l in (18, 20, 22, 24, 26, 27):
    r = before[:, l + 1] if l < 27 else torch.tensor(cat("resid")[:, 0])
    lg = rmsnorm(r, torch.ones(1024)) @ E.T
    acc = float((lg[:, 1:].argmax(-1).numpy() == t).mean())
    rows.append(dict(family=f"model's own readout after layer {l} (logit lens, step-0 digit only)", acc=acc,
                     acc_clean=float((lg[dom == 'clean', 1:].argmax(-1).numpy() == t[dom == 'clean']).mean()),
                     acc_load=float((lg[dom == 'load', 1:].argmax(-1).numpy() == t[dom == 'load']).mean()),
                     note="no edit"))

# weight-identified digit neurons as readers
top = [(int(r["layer"]), int(r["neuron"]), float(r["ordinal_corr"]), float(r["selectivity"]))
       for r in csv.DictReader(open(MAIN / "tables" / "weights_top_neurons.csv"))]
rd = []
for l, j, oc, sel in top:
    gl = f.get_tensor(P + f"layers.{l}.post_attention_layernorm.weight").float()
    x = rmsnorm(mid[:, l], gl)
    gv = f.get_tensor(P + f"layers.{l}.mlp.gate_proj.weight")[j].float()
    uv = f.get_tensor(P + f"layers.{l}.mlp.up_proj.weight")[j].float()
    a, b = (x @ gv).numpy(), (x @ uv).numpy()
    h = a / (1 + np.exp(-a)) * b
    for name, s in (("gate pre-act", a), ("up pre-act", b), ("activation", h)):
        means = np.array([s[t == k].mean() for k in range(1, 10)])
        eta2 = float(((means[t - 1] - s.mean()) ** 2).sum() / ((s - s.mean()) ** 2).sum())
        rd.append(dict(layer=l, neuron=j, weight_ordinal_corr=round(oc, 3), signal=name, eta2=round(eta2, 3),
                       ceiling_acc=round(nearest_mean_acc(s), 3), linear_ok=name != "activation"))
rd.sort(key=lambda r: -r["ceiling_acc"])
with open(HERE / "tables" / "ceiling_readers.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rd[0])); w.writeheader(); w.writerows(rd)
best_lin = next(r for r in rd if r["linear_ok"])
best_any = rd[0]
rows.append(dict(family=f"best single linear reader: neuron {best_lin['layer']}.{best_lin['neuron']} {best_lin['signal']}",
                 acc=best_lin["ceiling_acc"], acc_clean=np.nan, acc_load=np.nan,
                 note=f"eta2 {best_lin['eta2']}; ceiling of a threshold circuit, step-0 decision only"))
rows.append(dict(family=f"best single reader incl. nonlinear: {best_any['layer']}.{best_any['neuron']} {best_any['signal']}",
                 acc=best_any["ceiling_acc"], acc_clean=np.nan, acc_load=np.nan, note=f"eta2 {best_any['eta2']}"))

# fitted reference: ridge on the layer-27 MLP input (outside the rules)
X = mlpin27.numpy()
accs = []
for a, b in ((half, ~half), (~half, half)):
    A = X[a]; w_ = np.linalg.solve(A.T @ A + 10 * np.eye(1024), A.T @ t[a])
    accs.append((np.clip(np.rint(X[b] @ w_), 1, 9) == t[b]).mean())
rows.append(dict(family="ridge reader at MLP-27 input (FITTED, outside the rules)", acc=float(np.mean(accs)),
                 acc_clean=np.nan, acc_load=np.nan, note="reference ceiling, split-half"))

with open(HERE / "tables" / "ceiling.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['acc']:.3f}  (clean {r['acc_clean']:.3f} / load {r['acc_load']:.3f})  {r['family']}   [{r['note']}]")
print("\ntop readers:")
for r in rd[:12]:
    print(r)
