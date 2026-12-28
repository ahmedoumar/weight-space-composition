"""Choose the encoder counter's settings on COCO train photos: a plain grid over the rule itself, no gradients.

A patch is counted if  score > max(FLOOR, SLOPE * (best score in the photo) + SHIFT)  and no patch j has
score_j - score > centre distance^2 / (WIDTH * box size)^2.    (Before: SLOPE = 1, SHIFT = -0.75, WIDTH = 0.4, FLOOR = -4.)
Metric: macro-F1 on 5,000 train photos (`tune` + the earlier dev photos), averaged over neighbouring grid points, so that a
broad good region wins and not one lucky setting. The 1,000 `held` photos are only scored for the winner."""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "encoder_handwritten_counter"))
from choose_settings import greedy_keep, octave  # noqa: E402

K = 150


def load(*names):
    d = [torch.load(f"/tmp/coco_train_dev/top_{n}.pt") for n in names]
    out = {k: torch.cat([x[k] for x in d]).cuda() for k in ("score", "box", "obj", "other", "true")}
    for k in ("id", "image", "split", "noun"):
        out[k] = sum((x[k] for x in d), [])
    return out


def macro_f1(p, t):
    """p: (..., N) answers, t: (N,)"""
    n = torch.arange(1, 10, device=t.device).view(-1, *[1] * p.dim())
    a, b = p[None] == n, t == n
    return (2 * (a & b).sum(-1) / (a.sum(-1) + b.sum(-1)).clamp(min=1)).mean(0)


def scored(d, obj=0., rival=0.):
    s = d["score"] + obj * d["obj"] - rival * (d["other"] - d["score"]).clamp(min=0)
    s, i = s.topk(K, 1)
    return s, d["box"].gather(1, i[..., None].expand(-1, -1, 4))


def critical_width(s, b, shape=0., smooth=False):
    """The largest WIDTH at which each patch still survives its rivals."""
    out = []
    for x, y in zip(s.split(500), b.split(500)):
        d2 = (y[:, :, None] - y[:, None]) ** 2
        m = y[..., 2:].mean(-1).clamp(1e-4, 1) if smooth else octave(y)
        D = (d2[..., :2].sum(-1) + shape * d2[..., 2:].sum(-1)) / m[:, :, None] ** 2
        gap = x[:, None] - x[:, :, None]
        out.append(torch.where(gap > 1e-6, D / gap.clamp(min=1e-6), torch.inf).amin(-1).sqrt())
    return torch.cat(out)


if __name__ == "__main__":
    d = load("train")
    e = torch.load("/tmp/coco_train_dev/owlv2_dev.pt")
    v, i = e["logit"].topk(K, 1)
    s, b = scored(d)
    t = torch.cat([d["true"], e["true"].cuda()])
    s, b = torch.cat([s, v.cuda()]), torch.cat([b, e["box"].gather(1, i[..., None].expand(-1, -1, 4)).cuda()])
    held = torch.tensor([x == "held" for x in d["split"]] + [False] * len(v)).cuda()
    r, st, rt, tt = critical_width(s, b), s[~held], None, t[~held]
    rt = r[~held]
    axes = dict(WIDTH=[.2, .25, .3, .35, .4, .5, .6, .7], SLOPE=[.4, .5, .6, .7, .8, .9, 1., 1.1],
                SHIFT=[-1.8 + .1 * k for k in range(17)], FLOOR=[-5., -4.5, -4., -3.5, -3., -2.5])
    f = torch.zeros([len(x) for x in axes.values()])
    for a, w in enumerate(axes["WIDTH"]):
        for b_, slope in enumerate(axes["SLOPE"]):
            for c, shift in enumerate(axes["SHIFT"]):
                p = torch.stack([((rt >= w) & (st > (slope * st[:, :1] + shift).clamp(min=x))).sum(1) for x in axes["FLOOR"]])
                f[a, b_, c] = macro_f1(p, tt).cpu()
    n = torch.nn.functional.conv3d
    box = torch.ones(1, 1, 3, 3, 3)                                   # neighbours in WIDTH, SLOPE, SHIFT; every FLOOR
    g = f.permute(3, 0, 1, 2)[:, None]
    mean = (n(g, box, padding=1) / n(torch.ones_like(g), box, padding=1))[:, 0].permute(1, 2, 3, 0)
    at = [int(x) for x in torch.unravel_index(mean.argmax(), mean.shape)]
    best = {k: round(x[j], 2) for (k, x), j in zip(axes.items(), at)}

    def rule(use, WIDTH, SLOPE, SHIFT, FLOOR):
        p = ((r[use] >= WIDTH) & (s[use] > (SLOPE * s[use][:, :1] + SHIFT).clamp(min=FLOOR))).sum(1)
        return dict(macro_f1=macro_f1(p, t[use]).item(), accuracy=(p == t[use]).float().mean().item())

    old = dict(WIDTH=.4, SLOPE=1., SHIFT=-.75, FLOOR=-4.)
    out = dict(settings=best, neighbourhood_mean=mean.max().item(), single_best=f.max().item(),
               **{f"{a}, {b}": rule(u, **q) for a, u in (("tuning photos", ~held), ("held-out photos", held))
                  for b, q in (("before", old), ("chosen", best))})
    (HERE / "results_search.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
