#!/usr/bin/env python3
"""Step 1b (diagnostic): where is the information the fitted reader uses? t = 1-9, step-0 digit decision, train.

  gains-k     re-weight the step-0 digit-logit contributions of k late components (direct-effect approximation:
              changing a component's output is assumed not to change later layers). Gains are OPTIMISED on one half
              and scored on the other, so this is a ceiling for 'amplify / attenuate components' edits.
  neurons-80  ridge over the 80 weight-derived scalars (gate and up pre-activations of the 40 weight-identified
              digit neurons): is the information in the subspace the weights point to, if combining is allowed?
Outputs tables/ceiling2.csv
"""
import csv
from pathlib import Path

import numpy as np
import torch

import ceiling as C  # reuses the loaded data and helpers (runs step 1 first)

HERE = Path(__file__).resolve().parents[1]
t, dom, half, n = C.t, C.dom, C.half, C.n
rms_fin = torch.tensor(C.cat("resid")[:, 0]).pow(2).mean(-1).sqrt()          # final pre-norm rms, step 0
E = C.E[1:]                                                                     # digit readout rows [10, w]

# per-component digit-logit contributions at step 0 (direct effect through the final norm)
parts = {"rest (input + layers 0-17)": C.before[:, 18]}
for l in range(18, 28):
    parts[f"attn{l}"] = C.attn[:, l]
    parts[f"mlp{l}"] = C.mlp[:, l]
names = list(parts)
contrib = torch.stack([(parts[k] @ E.T) / rms_fin[:, None] for k in names], 1)  # [n, K, 10]
full = contrib.sum(1)
print("direct-effect sum reproduces step-0 digit argmax:", float((full.argmax(-1) == torch.tensor(C.cat("logits")[:, 0, 1:]).argmax(-1)).float().mean()))
y = torch.tensor(t)                                                             # digit t is index t of rows 0..9


def fit_gains(idx, which):
    """Multinomial likelihood over gains (convex in the gains), optimised with LBFGS."""
    g = torch.ones(len(which), requires_grad=True)
    fixed = contrib[:, [i for i in range(len(names)) if i not in which]].sum(1)
    opt = torch.optim.LBFGS([g], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lg = fixed[idx] + (contrib[idx][:, which] * g[None, :, None]).sum(1)
        loss = torch.nn.functional.cross_entropy(lg, y[idx])
        loss.backward()
        return loss
    opt.step(closure)
    return g.detach(), fixed


def score(which):
    accs, gains = [], []
    for a, b in ((half, ~half), (~half, half)):
        ia, ib = torch.tensor(np.where(a)[0]), torch.tensor(np.where(b)[0])
        g, fixed = fit_gains(ia, which)
        lg = fixed[ib] + (contrib[ib][:, which] * g[None, :, None]).sum(1)
        accs.append(float((lg.argmax(-1) == y[ib]).float().mean())); gains.append(g.numpy())
    return float(np.mean(accs)), np.mean(gains, 0)


rows = [dict(family="baseline step-0 digit (direct-effect sum, no edit)", acc=float((full.argmax(-1) == y).float().mean()),
             n_free=0, note="")]
for label, which in [("gains on MLP 22-27 (6)", [names.index(f"mlp{l}") for l in range(22, 28)]),
                     ("gains on attn + MLP 18-27 (20)", list(range(1, len(names)))),
                     ("gains on all 21 parts", list(range(len(names))))]:
    acc, g = score(which)
    rows.append(dict(family=label, acc=acc, n_free=len(which),
                     note=" ".join(f"{names[i]}:{v:.2f}" for i, v in zip(which, g))))

# 80 weight-derived scalars combined by ridge (fitted combination)
feats = []
for l, j, _, _ in C.top:
    gl = C.f.get_tensor(C.P + f"layers.{l}.post_attention_layernorm.weight").float()
    x = C.rmsnorm(C.mid[:, l], gl)
    for proj in ("gate_proj", "up_proj"):
        feats.append((x @ C.f.get_tensor(C.P + f"layers.{l}.mlp.{proj}.weight")[j].float()).numpy())
F = np.stack(feats, 1); F = (F - F.mean(0)) / F.std(0)
accs = []
for a, b in ((half, ~half), (~half, half)):
    A = np.c_[F[a], np.ones(a.sum())]
    w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ t[a])
    accs.append((np.clip(np.rint(np.c_[F[b], np.ones(b.sum())] @ w), 1, 9) == t[b]).mean())
rows.append(dict(family="ridge over 80 weight-identified neuron pre-activations (FITTED combination)",
                 acc=float(np.mean(accs)), n_free=81, note="split-half"))
with open(HERE / "tables" / "ceiling2.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['acc']:.3f}  free={r['n_free']:3d}  {r['family']}   {r['note'][:160]}")
