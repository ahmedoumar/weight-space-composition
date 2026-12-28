"""Settings of the looped counter, chosen on the same 5,000 COCO train photos, with the same metric and the same smoothing as
../coco_tuned/search.py (which chose the one-pass counter's). Plain grid, no gradients; the 1,000 held-out photos are only
scored for the winner.

Rule: patch j beats patch i if  score_j - score_i > centre distance^2 / (WIDTH * box size of i)^2.
Candidates: score > max(FLOOR, SLOPE * best score in the photo + SHIFT).
Looped: a candidate is dropped only if a patch that is itself KEPT beats it. One pass: if any patch beats it."""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coco_tuned"), str(HERE.parent / "encoder_handwritten_counter")]


def beats(s, b, width):
    """(B, i, j): j beats i"""
    from choose_settings import octave
    d2 = ((b[:, :, None, :2] - b[:, None, :, :2]) ** 2).sum(-1)
    return s[:, None] - s[:, :, None] > d2 / (width * octave(b)[:, :, None]) ** 2 + 1e-6


def looped_keep(s, b, width):
    """s sorted from high to low. Later (weaker) patches never influence earlier ones, so a score cutoff can come after."""
    out = []
    for x, y in zip(s.split(500), b.split(500)):
        m, keep = beats(x, y, width), torch.ones_like(x, dtype=torch.bool)
        for k in range(x.shape[1]):
            keep[:, k + 1:] &= ~(m[:, k + 1:, k] & keep[:, k:k + 1])
        out.append(keep)
    return torch.cat(out)


def one_pass_keep(s, b, width):
    return torch.cat([~beats(x, y, width).any(-1) for x, y in zip(s.split(500), b.split(500))])


def cutoff(s, slope, shift, floor):
    return s > (slope * s[:, :1] + shift).clamp(min=floor)


if __name__ == "__main__":
    from importlib import util
    spec = util.spec_from_file_location("tuned", HERE.parent / "coco_tuned/search.py")
    tuned = util.module_from_spec(spec)
    spec.loader.exec_module(tuned)
    d, e = tuned.load("train"), torch.load("/tmp/coco_train_dev/owlv2_dev.pt")
    v, i = e["logit"].topk(tuned.K, 1)
    s, b = tuned.scored(d)
    s = torch.cat([s, v.cuda()])
    b = torch.cat([b, e["box"].gather(1, i[..., None].expand(-1, -1, 4)).cuda()])
    t = torch.cat([d["true"], e["true"].cuda()])
    held = torch.tensor([x == "held" for x in d["split"]] + [False] * len(v)).cuda()
    axes = dict(WIDTH=[.25, .3, .35, .4, .5, .6, .7, .85, 1., 1.2], SLOPE=[.4, .5, .6, .7, .8, .9, 1., 1.1],
                SHIFT=[-1.8 + .1 * k for k in range(17)], FLOOR=[-5., -4.5, -4., -3.5, -3., -2.5])
    st, tt, out = s[~held], t[~held], {}
    for name, rule in (("looped", looped_keep), ("one pass", one_pass_keep)):
        keep, f = {w: rule(s, b, w) for w in axes["WIDTH"]}, torch.zeros([len(x) for x in axes.values()])
        for a, w in enumerate(axes["WIDTH"]):
            k = keep[w][~held]
            for q, slope in enumerate(axes["SLOPE"]):
                for c, shift in enumerate(axes["SHIFT"]):
                    p = torch.stack([(k & cutoff(st, slope, shift, x)).sum(1) for x in axes["FLOOR"]])
                    f[a, q, c] = tuned.macro_f1(p, tt).cpu()
        g, box = f.permute(3, 0, 1, 2)[:, None], torch.ones(1, 1, 3, 3, 3)
        n = torch.nn.functional.conv3d
        mean = (n(g, box, padding=1) / n(torch.ones_like(g), box, padding=1))[:, 0].permute(1, 2, 3, 0)
        at = [int(x) for x in torch.unravel_index(mean.argmax(), mean.shape)]
        best = {k: round(x[j], 2) for (k, x), j in zip(axes.items(), at)}
        p = (keep[best["WIDTH"]] & cutoff(s, best["SLOPE"], best["SHIFT"], best["FLOOR"])).sum(1)
        out[name] = dict(settings=best, neighbourhood_mean=mean.max().item(), single_best=f.max().item(), by_width={
            w: round(f[a].max().item(), 4) for a, w in enumerate(axes["WIDTH"])}, **{
            part: dict(macro_f1=tuned.macro_f1(p[u], t[u]).item(), accuracy=(p[u] == t[u]).float().mean().item())
            for part, u in (("tuning photos", ~held), ("held-out photos", held))})
        print(name, json.dumps(out[name]), flush=True)
    (HERE / "results_search.json").write_text(json.dumps(out, indent=1) + "\n")
