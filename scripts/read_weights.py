#!/usr/bin/env python3
"""Stage 1 - read the weights, no forward passes.

(a) Geometry of the answer readout: the lm_head rows of <|im_end|> and the digits 0-9, folded with the final RMSNorm
    gain (e_v = w_v * gamma, the row that actually multiplies the normalised residual).
(b) Who can write into that readout: for every attention head (its 128 columns of o_proj) and every MLP (down_proj),
    the share of its output energy that lands in the answer subspace, relative to subspaces spanned by random sets of
    11 ordinary tokens (controls for the anisotropy of the unembedding).
(c) Individual MLP neurons: the direct digit-logit profile e_d . down[:, n] of every neuron in every layer; neurons
    whose profile is peaked on one digit, or ordered along the digit line, are candidate "number neurons".

Outputs: tables/weights_*.csv, cache/weights_read.npz (used by later figures).
"""
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent))
import wsp  # noqa: E402

rng = np.random.default_rng(0)
f = safe_open(str(wsp.MODEL_DIR / "model.safetensors"), "pt")
T = lambda k: f.get_tensor(k).float()  # noqa: E731
P = "language_model.model."
L, H, HD = 28, 16, 128
W_U = T("language_model.lm_head.weight")                          # [V, 1024]
gamma = T(P + "norm.weight")
E = W_U * gamma                                                    # effective readout rows
ans = E[wsp.ANSWER_TOKENS]                                         # [11, 1024]

# ---------- (a) readout geometry
digits = ans[1:]
cos = torch.nn.functional.cosine_similarity(ans[:, None], ans[None], dim=-1).numpy()
centered = digits - digits.mean(0)
U, S, Vt = torch.linalg.svd(centered, full_matrices=False)
pcs = (centered @ Vt[:3].T).numpy()                                # digit coordinates on top-3 PCs
ordinal = np.corrcoef(pcs[:, 0], np.arange(10))[0, 1]
# the number-line axis: least-squares direction along which logit grows linearly with digit value
dv = torch.arange(10.0) - 4.5
u_line = (centered.T @ dv) / (dv @ dv)                             # e_d ~ mean + d*u_line + residual
line_r2 = 1 - ((centered - dv[:, None] * u_line) ** 2).sum() / (centered ** 2).sum()
print(f"digit rows: PC1 explains {S[0]**2/(S**2).sum():.2f}, |corr(PC1, digit)| {abs(ordinal):.2f}, "
      f"linear-in-digit share of row variance {line_r2:.2f}")
norms = ans.norm(dim=1).numpy()

# ---------- (b) write access into the answer subspace
def basis(rows):
    c = rows - rows.mean(0)
    q, r = torch.linalg.qr(c.T)
    return q[:, : torch.linalg.matrix_rank(c)]                     # [1024, r]

Q = basis(ans)                                                      # 10-dim answer-contrast subspace
special = set(range(151643, W_U.shape[0])) | set(range(0, 300))
pool = np.array([i for i in range(20000) if i not in special])
Qnull = [basis(E[rng.choice(pool, 11, replace=False)]) for _ in range(200)]

def share(M, q):                                                    # fraction of column energy of M inside span(q)
    return float((q.T @ M).pow(2).sum() / M.pow(2).sum())

rows_head, rows_mlp = [], []
for l in range(L):
    Wo = T(P + f"layers.{l}.self_attn.o_proj.weight")              # [1024, 2048]
    Wd = T(P + f"layers.{l}.mlp.down_proj.weight")                 # [1024, 3072]
    for h in range(H):
        M = Wo[:, h * HD:(h + 1) * HD]
        s = share(M, Q)
        null = np.array([share(M, q) for q in Qnull[:50]])
        rows_head.append(dict(layer=l, head=h, share=s, null_mean=null.mean(), null_sd=null.std(),
                              ratio=s / null.mean(), z=(s - null.mean()) / null.std(),
                              line_gain=float((u_line / u_line.norm() @ M).norm() / M.norm() * np.sqrt(1024))))
    s = share(Wd, Q)
    null = np.array([share(Wd, q) for q in Qnull])
    rows_mlp.append(dict(layer=l, share=s, null_mean=null.mean(), null_sd=null.std(), ratio=s / null.mean(),
                         z=(s - null.mean()) / null.std()))
    print(f"layer {l:2d}: MLP answer-share ratio {s/null.mean():.2f}", flush=True)
wsp.write_csv(wsp.TABLES / "weights_head_write.csv", rows_head)
wsp.write_csv(wsp.TABLES / "weights_mlp_write.csv", rows_mlp)

# ---------- (c) neuron digit profiles (direct logit attribution through the weights only)
profiles, sel, mono = [], [], []
for l in range(L):
    Wd = T(P + f"layers.{l}.mlp.down_proj.weight")                 # [1024, 3072]
    prof = (ans @ Wd).T                                             # [3072, 11] logit change per unit activation
    pd = prof[:, 1:] - prof[:, 1:].mean(1, keepdim=True)           # digit contrast part
    profiles.append(prof.numpy())
    # selectivity: energy of the digit contrast relative to the neuron's total output norm (scale-free)
    sel.append((pd.norm(dim=1) / Wd.norm(dim=0)).numpy())
    mono.append(np.array([np.corrcoef(p, np.arange(10))[0, 1] if p.std() > 0 else 0 for p in pd.numpy()]))
profiles, sel, mono = np.stack(profiles), np.stack(sel), np.stack(mono)    # [L, 3072, 11], [L, 3072]
# null for selectivity: same statistic against 200 random 10-token sets
null_sel = []
for _ in range(20):
    R = E[rng.choice(pool, 10, replace=False)]
    Wd = T(P + f"layers.{rng.integers(L)}.mlp.down_proj.weight")
    pr = (R @ Wd).T
    null_sel.append(((pr - pr.mean(1, keepdim=True)).norm(dim=1) / Wd.norm(dim=0)).numpy())
null_sel = np.concatenate(null_sel)
thr = np.quantile(null_sel, 0.999)
top = np.dstack(np.unravel_index(np.argsort(-sel, axis=None)[:40], sel.shape))[0]
rows_n = [dict(layer=int(l), neuron=int(n), selectivity=float(sel[l, n]), ordinal_corr=float(mono[l, n]),
               peak_digit=int(np.argmax(profiles[l, n, 1:])), trough_digit=int(np.argmin(profiles[l, n, 1:])),
               end_minus_digits=float(profiles[l, n, 0] - profiles[l, n, 1:].mean()))
          for l, n in top]
wsp.write_csv(wsp.TABLES / "weights_top_neurons.csv", rows_n)
frac_over = (sel > thr).mean(1)
print("neurons above 99.9% random-token null per layer:", np.round(frac_over * 3072).astype(int).tolist())
np.savez(wsp.CACHE / "weights_read.npz", cos=cos, pcs=pcs, sv=S.numpy(), norms=norms, sel=sel, mono=mono,
         profiles_top=np.stack([profiles[l, n] for l, n in top]), top=top, null_sel=null_sel, thr=thr,
         n_over=np.round(frac_over * 3072), ordinal=ordinal, line_r2=float(line_r2),
         u_line=u_line.numpy(), gamma=gamma.numpy())
