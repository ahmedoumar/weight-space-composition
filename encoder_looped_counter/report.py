"""Macro-F1 of the looped counter and of the one-pass counter with the same settings -> results_test.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "encoder_handwritten_counter"))
import f1 as m  # noqa: E402

out = {}


def add(name, r, cols, group):
    t, g = np.array([int(x["true"]) for x in r]), [group(x) for x in r]
    p = {k: np.array([int(x[k]) for x in r]) for k in cols}
    out[name] = {k: m.summary(v, t, g) for k, v in p.items()}
    for a, b in (cols[:2], cols[2:]):
        d = m.f1(p[a], t, g).mean(1) - m.f1(p[b], t, g).mean(1)
        out[name][f"{a} minus {b}"] = dict(points=d[0], ci=np.percentile(d[1:], [2.5, 97.5]).tolist(), answers_changed=int((p[a] != p[b]).sum()),
                                           fixed=int(((p[a] == t) & (p[b] != t)).sum()), broken=int(((p[a] != t) & (p[b] == t)).sum())) if a != b else None


r = m.read(HERE / "predictions_test.csv")
add("COCO", r, ["looped", "one_pass", "looped", "one_pass"], lambda x: x["id"].split("_")[0])
r = m.read(HERE / "predictions_synthetic.csv")
old = {(x["set"].split("/")[1], x["id"]): x["counter"] for x in m.read(HERE.parent / "encoder_handwritten_counter/predictions_synthetic_repo.csv")
       if x["set"].startswith("distractor_load_v2/")}
print("one pass, old settings: same as the network's earlier answers on", sum(old[x["set"], x["id"]] == x["one_pass_old_settings"] for x in r), "of", len(r))
cols = ["looped", "one_pass", "looped_old_settings", "one_pass_old_settings"]
add("synthetic v2", r, cols, lambda x: x["id"])
for s in ("d0", "d1", "d2", "fixed_total"):
    add("synthetic " + s, [x for x in r if x["set"] == s], cols, lambda x: x["id"])
(HERE / "results_test.json").write_text(json.dumps(out, indent=1) + "\n")
for k, v in out.items():
    print(k)
    for a, b in v.items():
        print("   ", a, {i: np.round(j, 4).tolist() for i, j in b.items()})
