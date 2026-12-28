"""Design check on validation images (never the test images):  python3.11 check.py"""
import torch

from detections import NOUNS, images, path
from evaluate import comparison_rule, cost, counting_rule, load, pairs, run_comparison

if __name__ == "__main__":
    rows, d = images("val"), torch.load(path("val"))
    a, b, na, nb = pairs(rows)
    r = torch.arange(len(rows))
    s1, s2, box = d["logit"][r, :, a], d["logit"][r, :, b], d["box"]
    true = na > nb
    m = load()
    pick = torch.randperm(len(rows), generator=torch.Generator().manual_seed(0))[:400]
    p, sec = cost(lambda: run_comparison(m.experts[1], s1[pick], s2[pick], box[pick]))
    rule = comparison_rule(s1, s2, box)
    twice = counting_rule(s1, box) > counting_rule(s2, box)
    print(f"network = rule on {int((p == rule[pick]).sum())} of {len(pick)}   ({sec / len(pick):.3f} s an image)")
    both = (na > 0) & (nb > 0)
    for name, sel in (("all", both | ~both), ("both colours present", both), ("one absent", (na > 0) ^ (nb > 0)), ("tie", na == nb)):
        print(f"{name:22s} n {int(sel.sum()):5d}  one colour per object {float((rule == true)[sel].float().mean()):.3f}"
              f"   count twice {float((twice == true)[sel].float().mean()):.3f}   yes in truth {float(true[sel].float().mean()):.2f}")
