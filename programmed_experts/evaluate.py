"""python3.11 evaluate.py      runs the six experiments on the 4,000 distractor_load_v2 test images (after detections.py test)"""
import csv
import hashlib
import json
import random
import sys
import time

import numpy as np
import torch

from detections import HERE, NOUNS, images, path
from language import frozen_tokens
from model import COUNTER, ProgrammedExperts
from write_weights import FLOOR, MARGIN, WIDTH

COLOURS = [n.split()[0] for n in NOUNS]


def load(experts=2):
    """From the weight files. experts=1: the network before the comparison expert and its row of the router head were added."""
    m = ProgrammedExperts(experts)
    w = torch.load(HERE / "weights.pt")
    w |= {"experts.0." + k: v for k, v in torch.load(COUNTER / "weights.pt").items()}
    w = {k: v[:experts] if k.startswith("router.head") else v for k, v in w.items() if experts > 1 or not k.startswith("experts.1")}
    m.load_state_dict(w)
    return m.cuda().eval()


def cost(f):
    torch.cuda.synchronize()
    t = time.time()
    r = f()
    torch.cuda.synchronize()
    return r, time.time() - t


def pairs(rows, seed=0):
    """One ordered colour pair per image: the image's asked colour and a distractor colour in it (a random other colour if
    it has none), in random order. -> slot-1 colour, slot-2 colour, true count of each"""
    rng, out = random.Random(seed), []
    for _, r in rows:
        others = [c for c in (r["distractor_color"], r["distractor_color_2"]) if c] or [c for c in COLOURS if c != r["target_color"]]
        p = [r["target_color"], rng.choice(others)]
        rng.shuffle(p)
        out.append([COLOURS.index(c) for c in p] + [r["color_counts"].get(c, 0) for c in p])
    return torch.tensor(out).T


# ---- the experts on their own, and their rules in plain code
@torch.inference_mode()
def run_counting(net, s, box, batch=4):
    x = torch.cat([s[..., None], box], -1)
    return torch.cat([net(b.cuda()).argmax(-1).cpu() for b in x.split(batch)])


@torch.inference_mode()
def run_comparison(net, s1, s2, box, batch=4):
    x = torch.cat([s1[..., None], s2[..., None], box], -1)
    return torch.cat([net(b.cuda()).argmax(-1).cpu() for b in x.split(batch)]).bool()


def survivors(s, box, k=700):
    """Patches (best k by s) that no rival beats: s_j - s_i > |c_j - c_i|^2 / (WIDTH m_i)^2, m = size rounded up to a power of 2"""
    keep, index = [], []
    for v, b in zip(s.split(50), box.split(50)):
        v, i = v.cuda().double().topk(k, 1)
        b = b.cuda().double().gather(1, i[..., None].expand(-1, -1, 4))
        size = b[..., 2:].mean(-1)
        m = 2. ** size.log2().ceil().clamp(-7, 0)
        d2 = torch.cdist(b[..., :2], b[..., :2], compute_mode="donot_use_mm_for_euclid_dist") ** 2
        beaten = (v[:, None] - v[..., None] > d2 / (WIDTH * m[..., None]) ** 2).any(-1)
        keep.append(~beaten), index.append(i)
    return torch.cat(keep), torch.cat(index)


def counting_rule(s, box):
    keep, i = survivors(s, box)
    v = s.cuda().gather(1, i).double()
    ok = (v > FLOOR) & (v > v[:, :1] - MARGIN)
    assert not ok[:, -1].any()
    return (keep & ok).sum(1).cpu()


def comparison_rule(s1, s2, box):
    keep, i = survivors(torch.maximum(s1, s2), box)
    a, b = (x.cuda().double().gather(1, i) for x in (s1, s2))
    best1, best2 = (x.cuda().double().max(1, keepdim=True).values for x in (s1, s2))
    k1 = keep & (a > b) & (a > FLOOR) & (a > best1 - MARGIN)
    k2 = keep & (b >= a) & (b > FLOOR) & (b > best2 - MARGIN)
    return (k1.sum(1) > k2.sum(1)).cpu()


# ---- questions
class Reader:
    """Turns a question into the frozen token vectors the network reads."""
    def __init__(self):
        self.tok, self.E, self.ids = frozen_tokens()
        n = [self.tok(x, add_special_tokens=False).input_ids for x in NOUNS]
        self.nouns = self.E[[i for x in n for i in x]].cuda()
        self.owner = torch.tensor([k for k, x in enumerate(n) for _ in x])       # noun of each noun token

    def __call__(self, question):
        return self.E[self.tok(question).input_ids].cuda()


@torch.inference_mode()
def route(m, reader, question):
    """-> expert chosen, nouns selected by the slots (checked to be exact one-hot choices)"""
    eye = torch.eye(len(NOUNS), dtype=torch.float64, device="cuda")[reader.owner][None]
    logits, slots = m.router(reader.nouns, reader(question), eye)
    return int(logits.argmax()), slots[0].argmax(-1).tolist()


def answer(m, reader, d, items):
    """items: [(image index, question)] -> [(expert, answer)]. The whole network, end to end."""
    groups, out = {}, [None] * len(items)
    for n, (i, q) in enumerate(items):
        groups.setdefault(q, []).append((n, i))
    for q, g in groups.items():
        for s in range(0, len(g), 64):
            part = g[s:s + 64]
            i = torch.tensor([i for _, i in part])
            e, a = m(reader.nouns, reader(q), d["logit"][i][:, :, reader.owner].transpose(1, 2).cuda(), d["box"][i].cuda())
            for (n, _), v in zip(part, a.tolist()):
                out[n] = (e, v)
    return out


# ---- scores
def macro_f1(p, t, w):
    """as in ../encoder_handwritten_counter/f1.py: classes = true labels present"""
    c = np.unique(t)
    P, T = p[:, None] == c, t[:, None] == c
    tp, n = w @ (P & T).astype(float), w @ P.astype(float) + w @ T.astype(float)
    present = (w @ T.astype(float)) > 0
    return (np.where(n > 0, 2 * tp / np.maximum(n, 1), 0) * present).sum(-1) / present.sum(-1)


def summary(p, t, scene):
    """macro-F1 with a 95% interval from 2,000 bootstrap draws of whole scenes (the four sets reuse the same scenes)"""
    p, t = np.asarray(p).astype(int), np.asarray(t).astype(int)
    u, g = np.unique(scene, return_inverse=True)
    rng = np.random.default_rng(42)
    w = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[g] for _ in range(2000)]).astype(float)
    b = macro_f1(p, t, w)
    return {"n": len(t), "macro_f1": round(float(macro_f1(p, t, np.ones((1, len(t))))[0]), 4),
            "ci": [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])], "accuracy": round(float((p == t).mean()), 4)}


def true_detections(rows, size=128):
    """What a perfect detector would give: one box per square, score 0 for its own colour and -10 for the others."""
    logit, box = torch.full((len(rows), size, len(NOUNS)), -20.), torch.zeros(len(rows), size, 4)
    box[..., 2:] = .05
    for n, (_, r) in enumerate(rows):
        colour = {v: COLOURS.index(k) for k, v in r["color_label_map"].items()}
        cells = [(i, c) for i, c in enumerate(r["color_cell_labels"]) if c != "."]
        assert len(cells) == r["total_objects"]
        for k, (i, c) in enumerate(cells):
            logit[n, k] = -10
            logit[n, k, colour[c]] = 0
            box[n, k] = torch.tensor([(i % 10 + .5) / 10, (i // 10 + .5) / 10, 24 / 320, 24 / 320])
    return {"logit": logit, "box": box}


ASK = {0: "How many {a} squares are in this image?", 1: "Are there more {a} squares than {b} squares?"}


def language():
    """Every template with every colour pair, no images: right expert, and right colours in the right order?"""
    m, reader, out, wrong = load(), Reader(), {}, {}
    known = json.loads((HERE / "templates.json").read_text())
    known["other author"] = json.loads((HERE / "templates_other_author.json").read_text())
    for name, kinds in known.items():
        for kind, templates in kinds.items():
            res = []
            for t in templates:
                ok = []
                for a in range(3):
                    for b in range(3):
                        if a != b:
                            e, s = route(m, reader, t.format(a=COLOURS[a], b=COLOURS[b]))
                            want = {"count": [a], "more": [a, b], "fewer": [b, a]}[kind]
                            ok.append((e == (kind != "count"), e == (kind != "count") and s[:len(want)] == want))
                res.append(np.mean(ok, 0))
                if res[-1].min() < 1:
                    wrong.setdefault(f"{name}, {kind}", []).append([t, *res[-1].round(2).tolist()])
            r = np.array(res)
            out[f"{name}, {kind}"] = {"templates": len(r), "right expert": int((r[:, 0] == 1).sum()), "fully understood": int((r[:, 1] == 1).sum())}
            print(f"{name}, {kind}", out[f"{name}, {kind}"])
    (HERE / "results_language.json").write_text(json.dumps({"summary": out, "failures [template, right expert, right expert and colours]": wrong}, indent=1, ensure_ascii=False) + "\n")


def main():
    rows, d = images("test"), torch.load(path("test"))
    a, b, na, nb = pairs(rows)
    r, scene = torch.arange(len(rows)), [x["id"] for _, x in rows]
    target = torch.tensor([COLOURS.index(x["target_color"]) for _, x in rows])
    count, more = torch.tensor([x["count"] for _, x in rows]), na > nb
    s = lambda c, d=d: d["logit"][r, :, c]
    both, one, reader = load(2), load(1), Reader()
    how_many = [(i, ASK[0].format(a=COLOURS[c])) for i, c in enumerate(target.tolist())]
    are_more = [(i, ASK[1].format(a=COLOURS[x], b=COLOURS[y])) for i, (x, y) in enumerate(zip(a.tolist(), b.tolist()))]
    P = {}
    P["count_alone"] = run_counting(both.experts[0], s(target), d["box"]).tolist()                       # 1
    print("1 done", flush=True)
    P["compare_alone"] = run_comparison(both.experts[1], s(a), s(b), d["box"]).int().tolist()            # 2
    print("2 done", flush=True)
    routed = answer(both, reader, d, how_many + are_more)                                               # 3
    P["count_routed"], P["compare_routed"] = [v for _, v in routed[:len(rows)]], [v for _, v in routed[len(rows):]]
    print("3 done", flush=True)
    P["count_before"] = [v for _, v in answer(one, reader, d, how_many)]                                 # 4
    print("4 done", flush=True)
    t = true_detections(rows)                                                                           # 6
    perfect = answer(both, reader, t, how_many + are_more)
    P["count_true_boxes"], P["compare_true_boxes"] = [v for _, v in perfect[:len(rows)]], [v for _, v in perfect[len(rows):]]
    P["count_rule"], P["compare_rule"] = counting_rule(s(target), d["box"]).tolist(), comparison_rule(s(a), s(b), d["box"]).int().tolist()
    P["compare_count_twice"] = (counting_rule(s(a), d["box"]) > counting_rule(s(b), d["box"])).int().tolist()

    same = lambda x, y: int((np.array(P[x]) == np.array(P[y])).sum())
    out = {k: summary(v, count if k.startswith("count") else more, scene) for k, v in P.items()}
    x, y, diff = na > 0, nb > 0, (na - nb).abs()
    parts = {"both colours present": x & y, "one colour absent": x ^ y, "both absent": ~x & ~y, "tie": diff == 0,
             "differ by 1": diff == 1, "differ by 2-4": (diff > 1) & (diff < 5), "differ by 5+": diff > 4}
    ok = {k: torch.tensor(P[k]).bool() == more for k in ("compare_routed", "compare_count_twice")}
    out["comparison accuracy by case"] = {k: {"n": int(v.sum()), **{j: round(float(o[v].float().mean()), 4) for j, o in ok.items()}} for k, v in parts.items()}
    out["share of comparison questions with answer yes"] = round(float(more.float().mean()), 4)
    out["right expert"] = {"counting questions": sum(e == 0 for e, _ in routed[:len(rows)]), "comparison questions": sum(e == 1 for e, _ in routed[len(rows):]), "of": len(rows)}
    out["same answers"] = {"counting, before / after adding comparison": same("count_before", "count_routed"),
                           "counting, alone / routed": same("count_alone", "count_routed"), "comparison, alone / routed": same("compare_alone", "compare_routed"),
                           "counting, network / rule": same("count_alone", "count_rule"), "comparison, network / rule": same("compare_alone", "compare_rule"), "of": len(rows)}
    old = {(q["set"], q["id"]): int(q["counter"]) for q in csv.DictReader(open(COUNTER / "predictions_synthetic_repo.csv"))}
    out["same answers"]["counting, routed / published run"] = sum(old[f"distractor_load_v2/{d_}", q["id"]] == v for (d_, q), v in zip(rows, P["count_routed"]))
    out["counting weights unchanged"] = all(torch.equal(v.cpu(), both.experts[0].state_dict()[k].cpu()) for k, v in torch.load(COUNTER / "weights.pt").items())
    out["sha256"] = {f: hashlib.sha256(p.read_bytes()).hexdigest() for f, p in (("counter weights.pt", COUNTER / "weights.pt"), ("weights.pt", HERE / "weights.pt"))}
    (HERE / "results_test.json").write_text(json.dumps(out, indent=1) + "\n")
    with open(HERE / "predictions_test.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["set", "id", "count_colour", "true_count", "colour_1", "colour_2", "n_1", "n_2", "true_more", *P])
        w.writerows([q[0], q[1]["id"], COLOURS[c], int(n), COLOURS[i], COLOURS[j], u, v, int(u > v), *z]
                    for q, c, n, i, j, u, v, *z in zip(rows, target.tolist(), count.tolist(), a.tolist(), b.tolist(), na.tolist(), nb.tolist(), *P.values()))
    print(json.dumps(out, indent=1))


def wordings():
    """The whole network on the test images, each image asked in one of the other author's wordings."""
    rows, d = images("test"), torch.load(path("test"))
    a, b, na, nb = pairs(rows)
    m, reader, rng = load(), Reader(), random.Random(1)
    T = json.loads((HERE / "templates_other_author.json").read_text())
    items, true, kinds, prompts = [], [], [], []
    for i, (x, y, u, v) in enumerate(zip(a.tolist(), b.tolist(), na.tolist(), nb.tolist())):
        kind = ("count", "more", "fewer")[i % 3]
        prompts.append(rng.choice(T[kind]))
        items.append((i, prompts[-1].format(a=COLOURS[x], b=COLOURS[y])))
        kinds.append(kind), true.append({"count": u, "more": int(u > v), "fewer": int(u < v)}[kind])
    got = answer(m, reader, d, items)
    with (HERE / "predictions_wordings.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["set", "id", "kind", "template", "question", "n_1", "n_2", "expert", "answer"])
        for i, (split, row) in enumerate(rows):
            w.writerow([split, row["id"], kinds[i], prompts[i], items[i][1], int(na[i]), int(nb[i]), *got[i]])
    out = {}
    for k in ("count", "more", "fewer"):
        j = [i for i in range(len(rows)) if kinds[i] == k]
        # an answer from the wrong expert is wrong, whatever its value
        out[k] = summary([got[i][1] if got[i][0] == (k != "count") else -1 for i in j], [true[i] for i in j], [rows[i][1]["id"] for i in j])
    (HERE / "results_wordings.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"language": language, "wordings": wordings}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
