"""Macro-F1 of all counters on COCO and on the synthetic images -> results_f1.json. Same definition as the repo's
scripts/coco_transfer/report_f1.py: F1 is computed for every true count separately and averaged, so each count weighs the
same however many questions it has. An answer that is no true count of the test (or missing) is simply wrong.

python3.11 f1.py       after evaluate.py test, true_boxes.py and synthetic.py repo | stress"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "inputs" / "results"
STUDY = RESULTS / "distractor_load_v2_coco_lr4e-4/seed_42"
SYNTH = RESULTS / "distractor_load_v2_lr4e-4"
LOOP = HERE.parent / "handwritten_vit_looped"
VLMS = {"qwen8b": ("Qwen3-VL-8B", "Qwen3-VL-8B-Instruct"), "qwen4b": ("Qwen3-VL-4B", "Qwen3-VL-4B-Instruct"),
        "internvl8b": ("InternVL3.5-8B", "InternVL3_5-8B-HF"), "qwen2b": ("Qwen3-VL-2B", "Qwen3-VL-2B-Instruct"),
        "internvl4b": ("InternVL3.5-4B", "InternVL3_5-4B-HF"), "internvl1b": ("InternVL3.5-1B", "InternVL3_5-1B-HF")}


def read(path):
    return list(csv.DictReader(open(path)))


def f1(pred, true, group, labels=None, draws=2000):
    """-> per-count F1 (draws + 1, counts); row 0 is the estimate, the others resample whole groups (photos, scenes)."""
    pred, true = np.asarray(pred), np.asarray(true)
    labels = np.unique(true) if labels is None else np.asarray(labels)
    g = np.unique(group, return_inverse=True)[1]
    n, k = g.max() + 1, len(labels)
    t, p = true[:, None] == labels, pred[:, None] == labels
    stats = np.zeros((n, 2 * k))
    np.add.at(stats, g, np.hstack([2. * (t & p), 1. * t + p]))
    w = np.vstack([np.ones(n), np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=draws)])
    num, den = np.hsplit(w @ stats, 2)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def summary(pred, true, group, labels=None):
    by = f1(pred, true, group, labels)
    m = by.mean(1)
    return dict(n=len(true), macro_f1=m[0], ci=np.percentile(m[1:], [2.5, 97.5]).tolist(),
                accuracy=float(np.mean(np.asarray(pred) == np.asarray(true))),
                mae=float(np.mean(np.abs(np.where(np.asarray(pred) < 0, 0, pred) - np.asarray(true)))))


def coco():
    """{method: answers}, true counts, photos"""
    r = read(HERE / "predictions_test.csv")
    ids = [x["id"] for x in r]
    out = {"counter": np.array([int(x["predicted"]) for x in r])}
    for path, key, col in ((HERE / "predictions_test_variants.csv", None, None),
                           (LOOP / "coco_predictions/320_original.csv", "looped", "predicted"),
                           *((STUDY / v / "raw.csv", v, "predicted_answer") for v in VLMS)):
        by = {x["id"]: x for x in read(path)}
        for k in [key] if key else [c for c in next(iter(by.values())) if c != "id"]:
            out[k] = np.array([int(by[i][col or k] or -1) for i in ids])
    return out, np.array([int(x["true"]) for x in r]), np.array([i.split("_")[0] for i in ids])


def synthetic():
    """The 4,000 distractor_load_v2 test images, on which the VLMs were run too: {method: answers}, true, scene, set"""
    r = [x for x in read(HERE / "predictions_synthetic_repo.csv") if x["set"].startswith("distractor_load_v2/")]
    dom = [x["set"].split("/")[1] for x in r]
    out = {k: np.array([int(x[k]) for x in r]) for k in ("counter", "nms")}
    for v, (_, folder) in VLMS.items():
        by = {(d, x["id"]): x for d in dict.fromkeys(dom) for x in read(SYNTH / folder / f"states/raw/{d}_predictions.csv")}
        assert all(int(by[d, x["id"]]["true_answer"]) == int(x["true"]) for d, x in zip(dom, r))
        out[v] = np.array([int(by[d, x["id"]]["predicted_answer"] or -1) for d, x in zip(dom, r)])
    true = np.array([int(x["true"]) for x in r])
    kept = json.loads((LOOP / "results_test.json").read_text())        # the network without encoder: every answer right
    assert all(kept[f"distractor_load_v2/{d}"]["correct"] == kept[f"distractor_load_v2/{d}"]["n"] for d in set(dom))
    out["looped"] = true.copy()
    return out, true, np.array([x["id"] for x in r]), np.array(dom)


if __name__ == "__main__":
    out = {}
    p, t, g = coco()
    out["COCO test"] = {k: summary(v, t, g) for k, v in p.items()}
    for x in read(STUDY / "macro_f1.csv"):                              # must equal the repo's own numbers
        if x["condition"] == "raw":
            assert abs(out["COCO test"][x["model"]]["macro_f1"] - float(x["macro_f1"])) < 1e-9, x["model"]
    d = {k: f1(p["counter"], t, g).mean(1) - f1(v, t, g).mean(1) for k, v in p.items() if k != "counter"}
    out["COCO test: counter minus the other, 95% CI"] = {k: [v[0], *np.percentile(v[1:], [2.5, 97.5])] for k, v in d.items()}
    r = read(HERE / "predictions_true_boxes.csv")
    tb = [np.array([int(x[k]) for x in r]) for k in ("predicted", "true")]
    out["counter on COCO's true boxes, train photos"] = {"counter": summary(*tb, [x["id"].split("_")[0] for x in r])}
    p, t, g, dom = synthetic()
    out["synthetic v2, pooled"] = {k: summary(v, t, g) for k, v in p.items()}
    for s in dict.fromkeys(dom):
        out[f"synthetic v2, {s}"] = {k: summary(v[dom == s], t[dom == s], g[dom == s]) for k, v in p.items()}
    for which in ("repo", "stress"):
        r = read(HERE / f"predictions_synthetic_{which}.csv")
        for s in dict.fromkeys(x["set"] for x in r):
            q = [x for x in r if x["set"] == s]
            out[f"{which}: {s}"] = {k: summary([int(x[k]) for x in q], [int(x["true"]) for x in q], [x["id"] for x in q])
                                    for k in ("counter", "nms", "looped") if q[0][k]}
    (HERE / "results_f1.json").write_text(json.dumps(out, indent=1) + "\n")
    for a, x in out.items():
        print(a)
        for k, v in x.items():
            print(f"    {k:28s}", {i: np.round(j, 3).tolist() for i, j in v.items()} if isinstance(v, dict) else np.round(v, 3))
