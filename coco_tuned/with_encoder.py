"""The counter of ../encoder_handwritten_counter with its weights fixed for COCO by the settings in results_search.json.
python3.11 with_encoder.py build    weights, check against the rule in plain code on train photos; NMS tuned the same way
python3.11 with_encoder.py test     the frozen val2017 test"""
import csv
import json
import sys

import torch

from search import HERE, K, greedy_keep, load, macro_f1, scored
import write_weights as W
from model import Counter

SET = json.loads((HERE / "results_search.json").read_text())["settings"]


def build():
    W.WIDTH, W.FLOOR = SET["WIDTH"], SET["FLOOR"]
    m = W.write(Counter())
    with torch.no_grad():                                      # was: score > best - MARGIN;  now: score > SLOPE * best + SHIFT
        f = m.blocks[1].fc1
        rows = f.weight[:, W.BEST(8)].nonzero()[:, 0]
        assert len(rows) == 2
        f.weight[rows, W.BEST(8)] = W.STEP * SET["SLOPE"]
        f.bias[rows] = W.STEP * SET["SHIFT"] - torch.tensor([0., 1.], dtype=torch.float64)
    return m


def nms(s, b, iou, slope, shift, floor):
    k = torch.cat([greedy_keep(x, y, iou) for x, y in zip(s.split(500), b.split(500))])
    return (k & (s > (slope * s[:, :1] + shift).clamp(min=floor))).sum(1)


def patches(name):
    d = torch.load(f"/tmp/coco_train_dev/owlv2_{name}.pt")
    v, i = d["logit"].topk(300, 1)
    return d, v.cuda(), d["box"].gather(1, i[..., None].expand(-1, -1, 4)).cuda(), d["true"].cuda()


@torch.inference_mode()
def run(m, d):
    x = torch.cat([d["logit"][..., None], d["box"]], -1)
    return torch.cat([m(b.cuda()).argmax(-1) for b in x.split(8)])


def rule(s, b):
    from choose_settings import tent_keep
    k = torch.cat([tent_keep(x, y, SET["WIDTH"], 0) for x, y in zip(s.split(250), b.split(250))])
    return (k & (s > (SET["SLOPE"] * s[:, :1] + SET["SHIFT"]).clamp(min=SET["FLOOR"]))).sum(1)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        m = build()
        torch.save(m.state_dict(), HERE / "with_encoder.pt")
        d, s, b, t = patches("dev")
        p = run(m.cuda().eval(), d)
        print("network = rule on", int((p == rule(s, b)).sum()), "of", len(p), "dev questions")
        a = load("train")
        q = torch.tensor([x == "held" for x in a["split"]]).cuda()
        s, b = torch.cat([scored(a)[0][~q], s[:, :K]]), torch.cat([scored(a)[1][~q], b[:, :K]])
        t = torch.cat([a["true"][~q], t])
        best, slopes, shifts, floors = [], [.5, .6, .7, .8, .9, 1.], [-1.8 + .1 * k for k in range(17)], [-4., -3.]
        for iou in (.3, .4, .5, .6, .7):
            k = torch.cat([greedy_keep(x, y, iou) for x, y in zip(s.split(500), b.split(500))])
            for fl in floors:
                f = torch.stack([macro_f1(torch.stack([(k & (s > (x * s[:, :1] + y).clamp(min=fl))).sum(1) for y in shifts]), t)
                                 for x in slopes]).cpu()[None, None]
                one = torch.ones(1, 1, 3, 3)
                g = (torch.nn.functional.conv2d(f, one, padding=1) / torch.nn.functional.conv2d(torch.ones_like(f), one, padding=1))[0, 0]
                j = int(g.argmax())
                best.append((g.max().item(), (iou, slopes[j // 17], round(shifts[j % 17], 2), fl)))
        best = max(best)
        print("NMS tuned the same way", best)
        (HERE / "results_nms_settings.json").write_text(json.dumps(best[1]) + "\n")
    else:
        m = Counter()
        m.load_state_dict(torch.load(HERE / "with_encoder.pt"))
        d, s, b, t = patches("test")
        p, n = run(m.cuda().eval(), d), nms(s, b, *json.loads((HERE / "results_nms_settings.json").read_text()))
        print("network = rule on", int((p == rule(s, b)).sum()), "of", len(p), "test questions")
        with open(HERE / "predictions_with_encoder.csv", "w", newline="") as f:
            csv.writer(f).writerows([("id", "true", "predicted", "nms"), *zip(d["id"], t.tolist(), p.tolist(), n.tolist())])
