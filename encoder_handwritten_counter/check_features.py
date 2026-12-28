"""Stage 1, on 200 train photos: do the frozen features (a) recognise the asked object, (b) separate neighbours?"""
import json

import numpy as np
import torch

from encoder import DEV, DEVICE, GRID, HERE, Encoder, coverage, dev_anns, dev_rows, read_all


def auc(pos, neg):
    x = np.concatenate([pos, neg])
    order = x.argsort(kind="stable")
    rank = np.empty(len(x))
    rank[order] = np.arange(1, len(x) + 1)
    return (rank[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


if __name__ == "__main__":
    anns, rows = dev_anns(), dev_rows()[:400]
    images = list(dict.fromkeys(r["image"] for r in rows))
    enc = Encoder()
    names = sorted({r["target"] for r in rows})
    text = enc.text(names)
    yy, xx = np.divmod(np.arange(GRID * GRID), GRID)
    dist = np.maximum(abs(yy[:, None] - yy), abs(xx[:, None] - xx))
    sem, whole, same, diff, tags = [], {n: ([], []) for n in names}, {}, {}, [f"layer {i}" for i in range(13)] + ["dense"]
    for d in (1, 3):
        same[d], diff[d] = {t: [] for t in tags}, {t: [] for t in tags}
    for s in range(0, len(images), 20):
        ids = images[s:s + 20]
        hs, dense = enc.layers(read_all([DEV / "images" / f"{i:012d}.jpg" for i in ids]))
        feats = [torch.nn.functional.normalize(h - h.mean(1, keepdim=True), dim=-1) for h in [*hs, dense]]
        score = (dense @ text.T).cpu().numpy()
        for b, i in enumerate(ids):
            a = anns[str(i)]
            cov = [(x["cat"], coverage(x, a["size"]).ravel()) for x in a["anns"]]
            for cat in {c for c, _ in cov}:
                m = np.max([v for c, v in cov if c == cat], 0)
                if (m > .5).any() and (m == 0).any():
                    sem.append(auc(score[b, m > .5, names.index(cat)], score[b, m == 0, names.index(cat)]))
                obj = [np.flatnonzero(v > .5) for c, v in cov if c == cat]
                for d in (1, 3):
                    S = [np.array([(p, q) for p in o for q in o if p < q and dist[p, q] == d]) for o in obj]
                    D = [np.array([(p, q) for p in o for q in u if dist[p, q] == d and p not in u and q not in o])
                         for k, o in enumerate(obj) for u in obj[k + 1:]]
                    S, D = ([e for e in E if len(e)] for E in (S, D))
                    if not D or not S:
                        continue
                    S, D = np.concatenate(S), np.concatenate(D)
                    for t, f in zip(tags, feats):
                        f = f[b]
                        same[d][t].append((f[S[:, 0]] * f[S[:, 1]]).sum(-1).cpu().numpy())
                        diff[d][t].append((f[D[:, 0]] * f[D[:, 1]]).sum(-1).cpu().numpy())
    out = {"recognition: mean AUC of text score, object vs background patches": round(float(np.mean(sem)), 3),
           "share of questions with AUC > 0.9": round(float(np.mean(np.array(sem) > .9)), 3), "n": len(sem)}
    for d in (1, 3):
        out[f"separation at distance {d}: mean AUC, same vs different object of one category"] = {
            t: round(float(np.mean([auc(p, q) for p, q in zip(same[d][t], diff[d][t])])), 3) for t in tags}
        out[f"n questions at distance {d}"] = len(same[d]["dense"])
    (HERE / "results_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
