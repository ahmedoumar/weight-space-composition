"""The looped network of ../handwritten_vit_looped with weights fixed for COCO. No encoder, no gradients.

    logit(n) = log P(n | noun) + log P(gray-region bin | n) + BIAS(n)        n = 1..9
P(n | noun): how often each count occurs for the noun in COCO train annotations (noun_counts.json), stored in the word
embeddings. The loop counts the gray regions of the photo (64 x 64 px); the readout turns them into 5 bins, whose table comes
from the 4,000 `tune` photos. BIAS: coordinate search for macro-F1 on the same photos.

python3.11 no_encoder.py build          tables, weights, held-out photos (also with a blank image)
python3.11 no_encoder.py test           the frozen val2017 test"""
import csv
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "handwritten_vit_looped"))
sys.path.insert(1, str(HERE.parent / "inputs" / "scripts/coco_transfer"))
from model import Config, LoopedViT  # noqa: E402
from prepare import PLURALS  # noqa: E402
from write_weights import ASK, COUNT, IS_COLOUR, IS_START, MEAN, UNIT, WORD, write  # noqa: E402

SIDE, SMOOTH, RARE = 64, 20, 30
NOUN, SAID, FLAG = 307, 316, 400                                   # word: 9 noun logits; start token: the copy; bin flags
STUDY = HERE.parent / "inputs" / "results/distractor_load_v2_coco_lr4e-4/seed_42"
SETS = {"train": (HERE / "train.jsonl", "/tmp/coco_train_dev/images/"), "test": (STUDY / "pairs.jsonl", "/tmp/dlv2_coco_42/val2017/")}
TABLE = json.loads((HERE / "noun_counts.json").read_text())
words = lambda s: re.findall(r"[a-z]+", s.lower())
KEY, VOCAB = {}, ["<start>", "<other>"]                            # the word that names each noun; "teddy", "hot" beat "bears", "dogs"
for noun in TABLE:
    w = words(PLURALS.get(noun, noun + "s"))
    KEY[noun] = w[0] if noun in ("teddy bear", "hot dog", "wine glass", "baseball bat", "baseball glove", "remote", "mouse",
                                 "cell phone", "dining table") and w[0] != "baseball" else w[-1]
    VOCAB.append(KEY[noun])
assert len(set(VOCAB)) == len(VOCAB)
CONFIG = Config(words=len(VOCAB), dim=448)


def tokenize(q):
    return [0] + [VOCAB.index(w) if w in VOCAB else 1 for w in words(q)]


def build(noun_logits, edges, bins, bias):
    """All weights. bins: (5, 9) logits per bin of the region count; edges: 4 thresholds."""
    m = write(LoopedViT(CONFIG))
    with torch.no_grad():
        m.word.weight[2:, WORD:] = 0
        for i, noun in enumerate(TABLE):
            w = m.word.weight[2 + i]
            w[WORD:WORD + 3] = .5                                  # every noun asks for gray regions
            w[IS_COLOUR] = 2 if KEY[noun] in ("teddy", "hot") else 1
            w[NOUN:NOUN + 9] = torch.tensor(noun_logits[i])
        b = m.setup[0]                                             # the head that copies the colour also copies the noun's logits
        for n in range(9):
            b.v.weight[3 + n, NOUN + n] = b.o.weight[SAID + n, 3 + n] = 1
        b = m.readout                                              # flag e = 1 if count > edge e;  MEAN = count / T, UNIT = 1 / T
        b.fc1.weight.zero_(), b.fc1.bias.zero_(), b.fc2.weight.zero_()
        for e, edge in enumerate(edges):
            for j in (0, 1):
                b.fc1.weight[2 * e + j, MEAN], b.fc1.weight[2 * e + j, UNIT] = 1000, -1000 * edge
                b.fc1.weight[2 * e + j, IS_START], b.fc1.bias[2 * e + j] = -j, 0
                b.fc2.weight[FLAG + e, 2 * e + j] = 1 - 2 * j
        h = m.head
        h.weight.zero_()
        h.bias[:] = -1000
        h.bias[1:10] = torch.tensor(bins[0] + bias, dtype=torch.float)
        for n in range(9):
            h.weight[1 + n, SAID + n] = 1
            for e in range(len(edges)):
                h.weight[1 + n, FLAG + e] = float(bins[e + 1, n] - bins[e, n])
    return m


def photos(files, folder):
    with ThreadPoolExecutor(16) as pool:
        f = lambda x: np.asarray(Image.open(folder + x).convert("RGB").resize((SIDE, SIDE), Image.Resampling.BICUBIC))
        return dict(zip(files, pool.map(f, files)))


@torch.inference_mode()
def answer(m, rows, images, blank=False, batch=250):
    """-> answers, region counts"""
    by, out, seen = {}, {}, {}
    for r in rows:
        by.setdefault(len(tokenize(r["question"].replace("Answer:", ""))), []).append(r)
    grab = m.loop.register_forward_hook(lambda _, a, o: seen.update(n=o[:, :, COUNT].sum(1)))
    for g in by.values():
        for s in range(0, len(g), batch):
            x = np.stack([images[r["filename"]] for r in g[s:s + batch]]).astype(np.float32) / 255
            w = torch.tensor([tokenize(r["question"].replace("Answer:", "")) for r in g[s:s + batch]]).cuda()
            y = m(torch.from_numpy(x * (not blank)).cuda().permute(0, 3, 1, 2), w).argmax(-1).tolist()
            out.update({r["id"]: v for r, v in zip(g[s:s + batch], zip(y, seen["n"].round().int().tolist()))})
    grab.remove()
    return np.array([out[r["id"]] for r in rows]).T


def macro_f1(p, t):
    c = np.zeros((1001, 10))
    np.add.at(c, (p, t), 1)
    return float(np.mean([2 * c[n, n] / max(c[n].sum() + c[:, n].sum(), 1) for n in range(1, 10)]))


def choose_bias(L, t, prior):
    best = (0, None)
    for start in (0, .5, .8):
        b = -start * np.log(prior)
        now = macro_f1((L + b).argmax(1) + 1, t)
        for step in (.8, .4, .2, .1):
            for n in list(range(9)) * 3:
                for d in (-step, step):
                    new = b + d * (np.arange(9) == n)
                    v = macro_f1((L + new).argmax(1) + 1, t)
                    if v > now:
                        now, b = v, new
        best = max(best, (now, b), key=lambda x: x[0])
    return best[1]


if __name__ == "__main__":
    name = "train" if sys.argv[1] == "build" else "test"
    rows = [json.loads(line) for line in open(SETS[name][0])]
    images, t = photos(list(dict.fromkeys(r["filename"] for r in rows)), SETS[name][1]), np.array([r["t"] for r in rows])
    if name == "train":
        a = np.array(list(TABLE.values()), float)
        prior = a.sum(0) / a.sum()
        noun = np.log((a + SMOOTH * prior) / (a.sum(1, keepdims=True) + SMOOTH))
        tune = np.array([r["split"] == "tune" for r in rows])
        count = answer(build(noun, [1, 2, 3, 4], np.zeros((5, 9)), np.zeros(9)).cuda().eval(), rows, images)[1]
        edges = np.unique(np.quantile(count[tune], [.2, .4, .6, .8]).round())
        z, h = np.searchsorted(edges, count, side="left"), np.zeros((len(edges) + 1, 9))    # bin = number of edges below count
        np.add.at(h, (z[tune], t[tune] - 1), 1)
        share = h.sum(1, keepdims=True) / h.sum()
        bins = np.log((h + RARE * share) / (h.sum(0) + RARE) / share)
        table = noun[[list(TABLE).index(r["target"]) for r in rows]] + bins[z]
        bias = choose_bias(table[tune], t[tune], prior)
        m = build(noun, edges + .5, bins, bias)
        torch.save(m.state_dict(), HERE / "no_encoder.pt")
        m = m.cuda().eval()
        p = answer(m, rows, images)[0]
        print("network = tables on", int((p == (table + bias).argmax(1) + 1).sum()), "of", len(p), " edges", edges)
        blank = answer(m, rows, images, True)[0]
        for part, use in (("tune", tune), ("held", ~tune)):
            print(part, *(f"{k}: macro-F1 {macro_f1(q[use], t[use]):.3f} accuracy {(q[use] == t[use]).mean():.3f};"
                          for k, q in (("full", p), ("blank image", blank))))
        print(f"{sum(v.numel() for v in m.parameters()):,} parameters, {sum(int((v != 0).sum()) for v in m.parameters()):,} nonzero")
    else:
        m = LoopedViT(CONFIG)
        m.load_state_dict(torch.load(HERE / "no_encoder.pt"))
        m = m.cuda().eval()
        p, blank = answer(m, rows, images)[0], answer(m, rows, images, True)[0]
        with open(HERE / "predictions_no_encoder.csv", "w", newline="") as f:
            csv.writer(f).writerows([("id", "true", "predicted", "blank_image"), *zip([r["id"] for r in rows], t, p, blank)])
        print("test macro-F1", macro_f1(p, t), "blank image", macro_f1(blank, t))
