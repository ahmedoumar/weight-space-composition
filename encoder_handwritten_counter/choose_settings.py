"""Choose the counter's four settings on 800 train photos (a grid over the rule itself, no gradients, no fitting).

Rule: patch i is counted if (1) its score s_i > FLOOR, (2) s_i > (best score in the photo) - MARGIN, and (3) no patch j has
s_j - s_i > D_ij, where D_ij = [(dx^2 + dy^2) + SHAPE (dw^2 + dh^2)] / (WIDTH m_i)^2 and m_i = i's box size on an octave
scale. Compared with ordinary greedy NMS under the same score rules. Selection metric, fixed beforehand: the mean of the
accuracy on count 1 and the accuracy on counts 2-9."""
import itertools
import json
from pathlib import Path

import torch

K = 300                                                                 # only the best-scoring patches can be counted
OCTAVES = torch.tensor([2. ** -k for k in range(7, -1, -1)])            # upper edges 1/128 ... 1


def metrics(p, t):
    ok = p == t
    return dict(balanced=((ok[t == 1].float().mean() + ok[t > 1].float().mean()) / 2).item(),
                accuracy=ok.float().mean().item(), accuracy_true_2_to_9=ok[t > 1].float().mean().item(),
                mae=(p - t).abs().float().mean().item())


def octave(box):
    m = box[..., 2:].mean(-1).clamp(1e-4, 1)
    o = OCTAVES.to(box.device)
    return o[torch.bucketize(m, o).clamp(max=len(o) - 1)]


def load(name="dev"):
    d = torch.load(f"/tmp/coco_train_dev/owlv2_{name}.pt")
    s, i = d["logit"].cuda().topk(K, 1)
    return s, d["box"].cuda().gather(1, i[..., None].expand(-1, -1, 4)), d["objectness"].cuda().gather(1, i), \
        d["true"].cuda()


def tent_keep(s, b, width, shape):
    """(3) for all patches at once."""
    d2 = (b[:, :, None] - b[:, None]) ** 2
    D = (d2[..., :2].sum(-1) + shape * d2[..., 2:].sum(-1)) / (width * octave(b)[:, :, None]) ** 2
    return ~((s[:, None] - s[:, :, None]) > D + 1e-6).any(-1)


def greedy_keep(s, b, iou):
    lo, hi = b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2
    inter = (torch.minimum(hi[:, :, None], hi[:, None]) - torch.maximum(lo[:, :, None], lo[:, None])).clamp(0).prod(-1)
    area = (hi - lo).prod(-1)
    over = inter / (area[:, :, None] + area[:, None] - inter) > iou
    keep = torch.ones_like(s, dtype=torch.bool)
    for k in range(s.shape[1]):                                         # sorted by score
        keep[:, k + 1:] &= ~(over[:, k, k + 1:] & keep[:, k:k + 1])
    return keep


if __name__ == "__main__":
    s, b, o, t = load()
    tune, held = slice(400, None), slice(0, 400)
    floors = [-99., -6, -5, -4.5, -4, -3.5, -3, -2.5, -2, -1.5]
    margins = [.5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 99]
    out = {}
    for rule, grid in (("greedy NMS", [(x, 0) for x in (.1, .2, .3, .4, .5, .6, .7)]),
                       ("attention rule", itertools.product((.1, .15, .2, .25, .3, .35, .4, .5, .6, .8),
                                                            (0, .1, .25, .5, 1)))):
        found = []
        for a, c in grid:
            f = (lambda x, y: greedy_keep(x, y, a)) if rule == "greedy NMS" else (lambda x, y: tent_keep(x, y, a, c))
            keep = torch.cat([f(x, y) for x, y in zip(s.split(250), b.split(250))])
            for fl, m in itertools.product(floors, margins):
                p = (keep & (s > fl) & (s > s[:, :1] - m)).sum(1)
                found.append((metrics(p[tune], t[tune]), (a, c, fl, m), metrics(p[held], t[held])))
        found.sort(key=lambda x: -x[0]["balanced"])
        print(rule)
        for f in found[:4]:
            print("  ", f[1], *({k: round(v, 3) for k, v in q.items()} for q in (f[0], f[2])))
        alone = max((f for f in found if f[1][3] == 99), key=lambda x: x[0]["balanced"])
        print("   without the relative rule:", alone[1], {k: round(v, 3) for k, v in alone[0].items()})
        out[rule] = dict(settings=found[0][1], tuning_photos=found[0][0], check_photos=found[0][2])
    out["always 1, tuning photos"] = metrics(torch.ones_like(t)[tune], t[tune])
    (Path(__file__).with_name("results_settings.json")).write_text(json.dumps(out, indent=1) + "\n")
    print(out["always 1, tuning photos"])
