#!/usr/bin/env python3
"""Ground truth for the weight reading (stage 1): measured direct effects on TRAIN images.

For every attention head and every MLP, its write into the residual at each answer step is projected through the
final norm (actual per-position rms) onto the 11 answer-token rows, centred across the 11 tokens:
  dla[h]      mean over answer steps of || centred answer-logit change ||       (how much it reorders answers)
  margin[h]   mean contribution to (logit of the correct token - mean of the other 10)
Also: activation of the weight-identified number-line neuron(s) vs target count.
Outputs: tables/measured_heads.csv, tables/measured_mlps.csv, cache/measured.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import wsp  # noqa: E402

torch.set_num_threads(32)
f = safe_open(str(wsp.MODEL_DIR / "model.safetensors"), "pt")
P = "language_model.model."
L, H, HD = 28, 16, 128
E = (f.get_tensor("language_model.lm_head.weight")[wsp.ANSWER_TOKENS].float() * f.get_tensor(P + "norm.weight").float())
Ec = E - E.mean(0)                                                    # centred answer rows [11, 1024]
Wo = torch.stack([f.get_tensor(P + f"layers.{l}.self_attn.o_proj.weight").float() for l in range(L)])  # [L,1024,2048]
# per-head readout maps: Ec @ Wo[l][:, h-slice]  -> [L, H, 11, 128]
Mh = torch.einsum("vw,lwd->lvd", Ec, Wo).reshape(L, 11, H, HD).permute(0, 2, 1, 3)

dla_h = torch.zeros(L, H); mar_h = torch.zeros(L, H); dla_m = torch.zeros(L); mar_m = torch.zeros(L); n_tot = 0
act = {}
for d in ["clean", "load"]:
    z = np.load(wsp.CACHE / f"tf_{d}_train.npz")
    valid = torch.tensor(z["valid"]); tgt = torch.tensor(np.maximum(z["target"], 0))
    rms = torch.tensor(np.sqrt((z["resid"] ** 2).mean(-1)))           # [n, 3]
    heads = torch.tensor(z["heads"])                                  # [n, 3, L, 2048] half
    comp = torch.tensor(z["comp"])                                    # [n, 3, 1+L, 1024] half
    for i in range(0, len(heads), 128):
        hb = heads[i:i + 128].float().reshape(-1, 3, L, H, HD)
        c = torch.einsum("lhvd,nslhd->nslhv", Mh, hb) / rms[i:i + 128, :, None, None, None]   # [b,3,L,H,11]
        v = valid[i:i + 128]
        dla_h += (c.norm(dim=-1) * v[..., None, None]).sum((0, 1))
        onehot = torch.nn.functional.one_hot(tgt[i:i + 128], 11).float()                    # [b,3,11]
        m = (c * onehot[:, :, None, None]).sum(-1) - (c * (1 - onehot[:, :, None, None])).sum(-1) / 10
        mar_h += (m * v[..., None, None]).sum((0, 1))
        cm = torch.einsum("vw,nslw->nslv", Ec, comp[i:i + 128, :, 1:].float()) / rms[i:i + 128, :, None, None]
        dla_m += (cm.norm(dim=-1) * v[..., None]).sum((0, 1))
        mm = (cm * onehot[:, :, None]).sum(-1) - (cm * (1 - onehot[:, :, None])).sum(-1) / 10
        mar_m += (mm * v[..., None]).sum((0, 1))
        n_tot += int(v.sum())
    act[d] = dict(t=z["t"], hid=z["mlphid"].astype(np.float32))
dla_h /= n_tot; mar_h /= n_tot; dla_m /= n_tot; mar_m /= n_tot

import csv  # noqa: E402
wr = {(int(r["layer"]), int(r["head"])): r for r in csv.DictReader(open(wsp.TABLES / "weights_head_write.csv"))}
rows = [dict(layer=l, head=h, weight_ratio=float(wr[l, h]["ratio"]), measured_dla=float(dla_h[l, h]),
             measured_margin=float(mar_h[l, h])) for l in range(L) for h in range(H)]
wsp.write_csv(wsp.TABLES / "measured_heads.csv", rows)
wm = list(csv.DictReader(open(wsp.TABLES / "weights_mlp_write.csv")))
wsp.write_csv(wsp.TABLES / "measured_mlps.csv", [dict(layer=l, weight_ratio=float(wm[l]["ratio"]),
                                                      measured_dla=float(dla_m[l]), measured_margin=float(mar_m[l]))
                                                 for l in range(L)])
x = np.array([r["weight_ratio"] for r in rows]); y = np.array([r["measured_dla"] for r in rows])
rho = spearmanr(x, y).correlation
top_w = set(np.argsort(-x)[:10]); top_m = set(np.argsort(-y)[:10])
print(f"heads: Spearman(weight ratio, measured DLA) = {rho:.2f}; top-10 overlap {len(top_w & top_m)}/10")
order = np.argsort(-y)[:10]
print("top measured heads:", [(int(i // H), int(i % H), round(float(y[i]), 2), round(float(x[i]), 2)) for i in order])
print("MLP measured DLA by layer:", np.round(dla_m.numpy(), 2).tolist())
print("MLP measured margin by layer:", np.round(mar_m.numpy(), 2).tolist())
# the number-line neuron(s) from the weights
nl = [(int(r["layer"]), int(r["neuron"]), float(r["ordinal_corr"])) for r in
      csv.DictReader(open(wsp.TABLES / "weights_top_neurons.csv")) if abs(float(r["ordinal_corr"])) > 0.9]
neur = []
for l, n, oc in nl:
    if l != 27:
        continue                                                        # activations cached for layer 27 only
    a = np.concatenate([act[d]["hid"][:, 0, n] for d in act]); t = np.concatenate([act[d]["t"] for d in act])
    r = np.corrcoef(a, t)[0, 1]
    means = np.array([a[t == k].mean() for k in range(1, 21)])
    eta2 = float(((means[t - 1] - a.mean()) ** 2).sum() / ((a - a.mean()) ** 2).sum())   # variance explained by t
    neur.append(dict(layer=l, neuron=n, weight_ordinal_corr=oc, act_vs_t_corr_step0=r, eta2_step0=eta2,
                     mean_act_by_t=[float(a[t == k].mean()) for k in range(1, 21)]))
    print(f"neuron {l}.{n}: weight profile ordinal r = {oc:.2f}; activation vs t at step 0 r = {r:.2f}, eta^2 = {eta2:.2f}")
wsp.write_csv(wsp.TABLES / "measured_numberline_neurons.csv", neur)
np.savez(wsp.CACHE / "measured.npz", dla_h=dla_h.numpy(), mar_h=mar_h.numpy(), dla_m=dla_m.numpy(),
         mar_m=mar_m.numpy(), rho=rho)
