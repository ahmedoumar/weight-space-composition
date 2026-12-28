#!/usr/bin/env python3
"""Inspection helpers on budget images (no fitting): layer-by-layer logit lens and per-component answer writes.

usage: lens.py s1 [s2 ...]   (stages to load; RULES.md R5)
"""
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parents[1]
MODEL = HERE.parent / "model" / "model.safetensors"
ANSWER = [151645] + list(range(15, 25))
LAB = ["E"] + [str(i) for i in range(10)]
f = safe_open(str(MODEL), "pt")
P = "language_model.model."
L = 28
g_fin = f.get_tensor(P + "norm.weight").float()
E = f.get_tensor("language_model.lm_head.weight")[ANSWER].float() * g_fin          # [11, 1024] effective rows
Wo = torch.stack([f.get_tensor(P + f"layers.{l}.self_attn.o_proj.weight").float() for l in range(L)])


def load(stages):
    zs = [np.load(HERE / "cache" / f"budget_{s}.npz") for s in stages]
    return {k: np.concatenate([z[k] for z in zs]) for k in zs[0].files}


def layer_resid(z):
    """Residual after each layer l (attn + mlp), [n, 3, L+1, 1024]; index 0 = decoder input."""
    comp = torch.tensor(z["comp"]).float()                                       # [n,3,1+L,w]
    heads = torch.tensor(z["heads"]).float()                                     # [n,3,L,2048]
    attn = torch.einsum("lwd,nsld->nslw", Wo, heads)
    writes = attn + comp[:, :, 1:]
    return torch.cat([comp[:, :, :1], comp[:, :, :1] + writes.cumsum(2)], 2), attn, comp[:, :, 1:]


def lens(r):
    """Logit lens with the final RMSNorm applied to residual r: answer logits [..., 11]."""
    rn = r / r.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    return rn @ E.T


if __name__ == "__main__":
    z = load(sys.argv[1:])
    R, attn, mlp = layer_resid(z)
    rms = R[:, :, -1].pow(2).mean(-1).sqrt()                                     # final residual rms [n,3]
    for i in range(len(z["t"])):
        for s in range(3):
            if not z["valid"][i, s] or (s == 1 and z["t"][i] < 10 and z["t"][i] != 1) or s == 2:
                continue
            tgt = z["target"][i, s]
            lg = lens(R[i, s])                                                   # [L+1, 11]
            rank = (lg[:, 1:] > lg[:, tgt:tgt + 1]).sum(1) if tgt > 0 else None
            top = [LAB[j] for j in lg.argmax(1).tolist()]
            print(f"t={z['t'][i]:2d} {z['domain'][i]:5s} step{s} tgt={LAB[tgt]}  lens argmax by layer (every 2nd from 10): "
                  + " ".join(f"{l}:{top[l]}" for l in range(10, L + 1, 2)))
