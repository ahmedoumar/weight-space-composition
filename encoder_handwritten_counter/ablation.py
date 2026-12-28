"""What does each condition of the counting rule contribute? Settings unchanged; analysis only."""
import csv
import json

import numpy as np
import torch

from choose_settings import metrics, tent_keep
from evaluate import HERE, rules
from write_weights import FLOOR, MARGIN, WIDTH

out = {}
for name in ("dev", "test"):
    d = torch.load(f"/tmp/coco_train_dev/owlv2_{name}.pt")
    s, i = d["logit"].cuda().topk(300, 1)
    b, t = d["box"].cuda().gather(1, i[..., None].expand(-1, -1, 4)), d["true"].cuda()
    keep = torch.cat([tent_keep(x, y, WIDTH, 0) for x, y in zip(s.split(250), b.split(250))])
    near, floor = s > s[:, :1] - MARGIN, s > FLOOR
    p = {"full rule": keep & near & floor, "without duplicate removal": near & floor, "without the margin": keep & floor}
    p = {k: v.sum(1) for k, v in p.items()}
    out[name] = {k: {a: round(x, 3) for a, x in metrics(v, t).items()} for k, v in p.items()}
    if name == "test":                                                  # single answers, for f1.py
        cols = {"nms": rules(d)[1], "no_duplicate_removal": p["without duplicate removal"], "no_margin": p["without the margin"]}
        with open(HERE / "predictions_test_variants.csv", "w", newline="") as f:
            csv.writer(f).writerows([("id", *cols), *zip(d["id"], *(v.tolist() for v in cols.values()))])
    a, c = p["full rule"], p["without duplicate removal"]
    out[name]["duplicate removal: changed the answer / fixed it / broke it"] = [
        int((a != c).sum()), int(((a == t) & (c != t)).sum()), int(((a != t) & (c == t)).sum())]
    photo = np.unique([x.split("_")[0] for x in d["id"]], return_inverse=True)[1]
    n = photo.max() + 1
    diff = np.bincount(photo, ((a == t).float() - (c == t).float()).cpu().numpy(), n)
    size = np.bincount(photo, minlength=n)
    w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), 5000)
    out[name]["accuracy gain from duplicate removal, 95% CI"] = [round(float(x), 3) for x in np.percentile(w @ diff / (w @ size), [2.5, 97.5])]
(HERE / "results_ablation.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
