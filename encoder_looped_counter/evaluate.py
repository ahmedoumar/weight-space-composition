"""python3.11 evaluate.py check | test      train photos: network against the rule in plain code;   frozen val2017 test, once"""
import csv
import json
import sys

import torch

from search import HERE, cutoff, looped_keep, one_pass_keep   # adds the sibling folders behind this one
sys.path.insert(0, str(HERE))
from model import LoopedCounter

SET = json.loads((HERE / "results_search.json").read_text())["looped"]["settings"]


def load():
    m = LoopedCounter()
    m.load_state_dict(torch.load(HERE / "weights.pt"))
    return m.cuda().eval()


def rule(keep, s, b, WIDTH, SLOPE, SHIFT, FLOOR):
    return (keep(s, b, WIDTH) & cutoff(s, SLOPE, SHIFT, FLOOR)).sum(1)


@torch.inference_mode()
def run(m, s, b, batch=100):
    """Patches that miss the cutoffs change nothing, so feeding the best-scoring patches gives the network's full answer
    as long as all candidates are among them (asserted)."""
    assert not cutoff(s, SET["SLOPE"], SET["SHIFT"], SET["FLOOR"])[:, -1].any() or s.shape[1] == 3600
    out, loops = [], []
    for x in torch.cat([s[..., None], b], -1).split(batch):
        out.append(m(x.cuda()).argmax(-1))
        loops.append(m.loops)
    return torch.cat(out), loops


def patches(name, k):
    d = torch.load(f"/tmp/coco_train_dev/owlv2_{name}.pt")
    s, i = d["logit"].topk(k, 1)
    return d, s.cuda(), d["box"].gather(1, i[..., None].expand(-1, -1, 4)).cuda()


if __name__ == "__main__":
    m, name = load(), sys.argv[1]
    d, s, b = patches("dev" if name == "check" else "test", 300)
    p, loops = run(m, s, b)
    r, one = rule(looped_keep, s, b, **SET), rule(one_pass_keep, s, b, **SET)
    print("network = looped rule on", int((p == r).sum()), "of", len(p), "| loops per batch", min(loops), "-", max(loops),
          "| differs from one pass on", int((p != one).sum()))
    if name == "check":
        full, _ = run(m, d["logit"][:24].cuda(), d["box"][:24].cuda(), 2)          # all 3,600 patches
        print("all 3,600 patches: same answer on", int((full == p[:24]).sum()), "of 24")
    else:
        with open(HERE / "predictions_test.csv", "w", newline="") as f:
            csv.writer(f).writerows([("id", "true", "looped", "one_pass"), *zip(d["id"], d["true"].tolist(), p.tolist(), one.tolist())])
