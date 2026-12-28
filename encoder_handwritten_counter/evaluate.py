"""Run the written counter.   python evaluate.py dev | test      (after detector.py dev | test)"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from choose_settings import greedy_keep, metrics, tent_keep
from model import Counter
from write_weights import FLOOR, MARGIN, WIDTH

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "inputs" / "results/distractor_load_v2_coco_lr4e-4/seed_42"


def load():
    m = Counter()
    m.load_state_dict(torch.load(HERE / "weights.pt"))
    return m.cuda().eval()


@torch.inference_mode()
def count(model, score, box, batch=4):
    x = torch.cat([score[..., None], box], -1)
    return torch.cat([model(b.cuda()).argmax(-1).cpu() for b in x.split(batch)])


def rules(d, k=300):
    """The same rule in plain code, and ordinary greedy NMS with the settings chosen on the train photos."""
    s, i = d["logit"].cuda().topk(k, 1)
    b = d["box"].cuda().gather(1, i[..., None].expand(-1, -1, 4))
    iou, _, floor, margin = json.loads((HERE / "results_settings.json").read_text())["greedy NMS"]["settings"]
    out = []
    for f, fl, m in ((lambda x, y: tent_keep(x, y, WIDTH, 0), FLOOR, MARGIN), (lambda x, y: greedy_keep(x, y, iou), floor, margin)):
        keep = torch.cat([f(x, y) for x, y in zip(s.split(250), b.split(250))])
        out.append((keep & (s > fl) & (s > s[:, :1] - m)).sum(1).cpu())
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    d = torch.load(f"/tmp/coco_train_dev/owlv2_{name}.pt")
    t, p = d["true"], count(load(), d["logit"], d["box"])
    rule, nms = rules(d)
    print("network equals the rule in plain code on", int((p == rule).sum()), "of", len(p), "questions")
    out = {}
    parts = {"800 tuning photos": slice(400, None), "200 check photos": slice(0, 400)} if name == "dev" else {"test": slice(None)}
    for part, sl in parts.items():
        out[part] = {"hand-written counter": metrics(p[sl], t[sl]), "greedy NMS": metrics(nms[sl], t[sl]),
                     "always 1": metrics(torch.ones_like(t[sl]), t[sl])}
    if name == "test":
        for path in sorted(STUDY.glob("*/raw.csv")):
            r = {x["id"]: x["predicted_answer"] for x in csv.DictReader(open(path))}
            v = torch.tensor([float(r[i]) if r[i].strip() else float("nan") for i in d["id"]])
            q = metrics(v, t)
            q["mae"] = float(np.nanmean(np.abs(v.numpy() - t.numpy())))
            out["test"]["VLM " + path.parent.name] = q
        with open(HERE / "predictions_test.csv", "w", newline="") as f:
            csv.writer(f).writerows([("id", "true", "predicted"), *zip(d["id"], t.tolist(), p.tolist())])
    (HERE / f"results_{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    for part, x in out.items():
        for k, v in x.items():
            print(f"{part:18s} {k:22s}", {a: round(b, 3) for a, b in v.items()})
