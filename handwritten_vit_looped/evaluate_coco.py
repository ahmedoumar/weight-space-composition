"""Zero-shot test on real photos: the repo's frozen COCO val2017 questions (scripts/coco_transfer). Weights unchanged.

python evaluate_coco.py --side 320              the original questions ("How many people are in this image?")
python evaluate_coco.py --side 128 --colours    also "How many {colour} objects are in this image?" for all 11 colours
python evaluate_coco.py --report                accuracy of everything run so far, with baselines
Photos are resized so that the longer side is --side px (the network takes at most 512).
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from evaluate import HERE, ROOT, load, predict
from write_weights import COLOURS

PHOTOS = "/tmp/dlv2_coco_42/val2017/"                                  # see scripts/coco_transfer/run.sh
STUDY = ROOT / "results/distractor_load_v2_coco_lr4e-4/seed_42"
OUT = HERE / "coco_predictions"


def run(side, colours, limit):
    rows = [json.loads(line) for line in open(STUDY / "pairs.jsonl")]
    names = sorted({r["filename"] for r in rows})
    if limit:
        names = sorted(np.random.default_rng(0).choice(names, limit, replace=False))
    keep = set(names)
    rows = [r for r in rows if r["filename"] in keep]

    def read(name):
        im = Image.open(PHOTOS + name).convert("RGB")
        f = side / max(im.size)
        return np.asarray(im.resize([max(1, round(v * f)) for v in im.size], Image.Resampling.BICUBIC))

    with ThreadPoolExecutor(8) as pool:
        images = dict(zip(names, pool.map(read, names)))
    model, start = load(), time.time()
    batch = max(1, min(64, 40 * 320 ** 2 // side ** 2))

    def answer(items):
        """items: (key, filename, question) -> {key: count}; batches need one image size and question length."""
        groups, out = defaultdict(list), {}
        for it in items:
            groups[images[it[1]].shape, len(it[2].split())].append(it)
        for g in groups.values():
            p = predict(model, [images[f] for _, f, _ in g], [q for *_, q in g], batch)
            out.update({k: int(v) for (k, *_), v in zip(g, p)})
        return out

    OUT.mkdir(exist_ok=True)
    suffix = f"_sample{limit}" if limit else ""
    tasks = {"original": [(r["id"], r["filename"], r["question"].replace("Answer:", "").strip()) for r in rows]}
    if colours:
        tasks = {c: [(n, n, f"How many {c} objects are in this image?") for n in names] for c in COLOURS}
    for task, items in tasks.items():
        got = answer(items)
        with open(OUT / f"{side}_{task}{suffix}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "category", "true", "predicted"])
            for r in rows:
                w.writerow([r["id"], r["target"], r["t"], got[r["id"] if task == "original" else r["filename"]]])
        print(side, task, f"{time.time() - start:.0f}s", flush=True)


def stats(true, pred):
    """pred: NaN = no valid answer (counts as wrong, left out of the MAE)."""
    ok, many, valid = pred == true, true >= 2, ~np.isnan(pred)
    r = np.corrcoef(true[valid], pred[valid])[0, 1] if np.ptp(pred[valid]) else float("nan")
    return dict(n=len(true), accuracy=ok.mean(), accuracy_true_2_to_9=ok[many].mean(),
                mae=np.abs(pred - true)[valid].mean(), median=np.median(pred[valid]), correlation=r)


def report():
    out = {}
    for path in sorted(OUT.glob("*.csv")):
        d = list(csv.DictReader(open(path)))
        out["hand-written: " + path.stem] = stats(*(np.array([float(r[k]) for r in d]) for k in ("true", "predicted")))
    rows = [json.loads(line) for line in open(STUDY / "pairs.jsonl")]
    true = np.array([float(r["t"]) for r in rows])
    out["always answer 1"] = stats(true, np.ones(len(true)))
    for path in sorted(STUDY.glob("*/raw.csv")):
        d = {r["id"]: r for r in csv.DictReader(open(path))}
        num = lambda v: float(v) if v.strip() else float("nan")
        out["VLM, not fine-tuned: " + path.parent.name] = stats(
            true, np.array([num(d[r["id"]]["predicted_answer"]) for r in rows]))
    out = {k: {a: round(float(b), 3) for a, b in v.items()} for k, v in out.items()}
    (HERE / "results_coco.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(f"{k:40s}", *(f"{a}={b:g}" for a, b in v.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int)
    ap.add_argument("--colours", action="store_true")
    ap.add_argument("--limit", type=int, help="random subset of this many photos")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.side:
        run(a.side, a.colours, a.limit)
    if a.report:
        report()
