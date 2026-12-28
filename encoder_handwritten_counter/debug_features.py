"""Debugging stage 1: is the model healthy, and does another way of reading the patches recognise / separate better?"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from check_features import auc
from encoder import DEV, DEVICE, GRID, HERE, Encoder, coverage, dev_anns, dev_rows, read_all

if __name__ == "__main__":
    anns, rows = dev_anns(), dev_rows()[:400]
    images = list(dict.fromkeys(r["image"] for r in rows))
    enc = Encoder()
    v = enc.model.vision_model
    names = sorted({x["cat"] for a in anns.values() for x in a["anns"]})
    text = enc.text(names)
    attn = {}
    for n, layer in enumerate(v.encoder.layers):
        for k in ("q", "k", "v"):
            getattr(layer.self_attn, k + "_proj").register_forward_hook(
                lambda m, i, o, key=f"{k}{n + 1}": attn.__setitem__(key, o.float()))
    yy, xx = np.divmod(np.arange(GRID * GRID), GRID)
    dist = np.maximum(abs(yy[:, None] - yy), abs(xx[:, None] - xx))
    near = torch.tensor(-dist.astype(np.float32) ** 2 / 18, device=DEVICE)
    recog, sep, top2 = {}, {}, []
    for s in range(0, len(images), 20):
        ids = images[s:s + 20]
        pix = read_all([DEV / "images" / f"{i:012d}.jpg" for i in ids])
        with torch.inference_mode():
            hs, dense = enc.layers(pix)
            pooled = F.normalize(v.head(v.post_layernorm(hs[-1])), dim=-1)
            img = (pooled @ text.T).cpu().numpy()
            maps = {"dense": dense @ text.T}
            # last block with "similar patches only" attention: k-k / q-q / v-v similarity, optionally near patches
            last, x = v.encoder.layers[-1], hs[-2]
            val = last.self_attn.v_proj(last.layer_norm1(x)).unflatten(-1, (12, 64)).transpose(1, 2)
            for kind in ("q", "k", "v"):
                g = F.normalize(attn[kind + "12"].unflatten(-1, (12, 64)).transpose(1, 2), dim=-1)
                for tag, bias in (("", 0), (" near", near)):
                    a = (g @ g.mT * 10 + bias).softmax(-1) @ val
                    y = last.self_attn.out_proj(a.transpose(1, 2).flatten(2))
                    maps[f"last block {kind}{kind}{tag}"] = enc.dense(v.post_layernorm(y)) @ text.T
                    z = x + y
                    maps[f"last block {kind}{kind}{tag} + residual"] = enc.dense(
                        v.post_layernorm(z + last.mlp(last.layer_norm2(z)))) @ text.T
            for k in list(maps):
                maps[k + ", minus mean over names"] = maps[k] - maps[k].mean(-1, keepdim=True)
            maps = {k: m.cpu().numpy() for k, m in maps.items()}
            feats = {k: F.normalize(f - f.mean(1, keepdim=True), dim=-1).cpu().numpy() for k, f in attn.items()}
        for b, i in enumerate(ids):
            a = anns[str(i)]
            cov = [(x["cat"], coverage(x, a["size"]).ravel()) for x in a["anns"]]
            cats = {c for c, _ in cov}
            top2.append(len(cats & {names[j] for j in img[b].argsort()[-5:]}) / 2)
            for cat in cats:
                m = np.max([c2 for c, c2 in cov if c == cat], 0)
                if (m > .5).any() and (m == 0).any():
                    for k, mp in maps.items():
                        sc = mp[b, :, names.index(cat)]
                        recog.setdefault(k, []).append(auc(sc[m > .5], sc[m == 0]))
                obj = [np.flatnonzero(c2 > .5) for c, c2 in cov if c == cat]
                S = [(p, q) for o in obj for p in o for q in o if p < q and dist[p, q] == 1]
                D = [(p, q) for k, o in enumerate(obj) for u in obj[k + 1:] for p in o for q in u
                     if dist[p, q] == 1 and p not in u and q not in o]
                if S and D:
                    S, D = np.array(S), np.array(D)
                    for k, f in feats.items():
                        sep.setdefault(k, []).append(auc((f[b][S[:, 0]] * f[b][S[:, 1]]).sum(-1),
                                                         (f[b][D[:, 0]] * f[b][D[:, 1]]).sum(-1)))
    show = lambda d: dict(sorted(((k, round(float(np.mean(x)), 3)) for k, x in d.items()), key=lambda t: -t[1])[:8])
    out = {"model health: share of true categories in the image-level top 5 of 80": round(float(np.mean(top2)), 3),
           "recognition AUC, plain dense": round(float(np.mean(recog["dense"])), 3),
           "recognition AUC, best 8": show(recog), "separation AUC at distance 1, best 8 attention features": show(sep)}
    (HERE / "results_debug.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
