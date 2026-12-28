"""The encoder + counter on the synthetic images of ../handwritten_vit_looped, nothing changed: same encoder, same prompt
template, same counter weights and settings (chosen on COCO train photos).

python3.11 synthetic.py repo      the 14 synthetic test sets, 11,000 images
python3.11 synthetic.py stress    200 random scenes for each of the 13 stress tests      (both together: 40 minutes, A40)

Writes predictions_synthetic_{repo,stress}.csv: hand-written counter, standard NMS, and the looped network without encoder."""
import csv
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from detector import Encoder, pad
from evaluate import count, load, rules

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "inputs"
LOOP = HERE.parent / "handwritten_vit_looped"


def looped():
    """../handwritten_vit_looped/evaluate.py, whose imports share file names with this folder."""
    mine = {k: sys.modules.pop(k) for k in ("model", "write_weights", "evaluate")}
    sys.path.insert(0, str(LOOP))
    spec = importlib.util.spec_from_file_location("looped_evaluate", LOOP / "evaluate.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["looped_evaluate"] = m
    spec.loader.exec_module(m)
    sys.path.pop(0)
    sys.modules.update(mine)
    return m


L = looped()


def repo_item(job):
    key, r = job
    im = Image.open(ROOT / r["image_path"]).convert("RGB")
    return key, f"{r['id']}", im, pad(im), r["question"], f"{r['target_color']} {r['target_shape']}", r["count"]


def stress_item(job):
    a, colour, true = L.make(job)
    im = Image.fromarray(a)
    return job[2], str(job[1]), im, pad(im), f"How many {colour} objects are in this image?", f"{colour} object", true


def items(which):
    if which == "repo":
        jobs = [(f"{d}/{v}", r) for d, vs in L.DATASETS.items() for v in vs
                for r in map(json.loads, open(ROOT / "data" / d / v / "metadata.jsonl")) if r["split"] == "test"]
        with ThreadPoolExecutor(8) as pool:
            for s in range(0, len(jobs), 200):
                yield from pool.map(repo_item, jobs[s:s + 200])
    else:
        with ProcessPoolExecutor(8) as pool:
            yield from pool.map(stress_item, [(s, i, k) for s, k in enumerate(L.TESTS) for i in range(200)], chunksize=10)


def main(which):
    nouns = [f"{c} {'square' if which == 'repo' else 'object'}" for c in L.COLOURS]
    encoder, counter, loop_net = Encoder(nouns), load(), L.load()
    out, batch = [("set", "id", "asked", "true", "counter", "nms", "looped")], []

    def flush():
        logits, _, box = encoder([b[3] for b in batch])
        score = logits[torch.arange(len(batch)), :, [nouns.index(b[5]) for b in batch]]
        nms = rules({"logit": score, "box": box})[1]
        ours = count(counter, score, box)
        for b, p, q in zip(batch, ours.tolist(), nms.tolist()):
            alone = L.predict(loop_net, [np.asarray(b[2])], [b[4]])[0] if which == "stress" else ""
            out.append((b[0], b[1], b[5], int(b[6]), p, q, alone))
        batch.clear()

    for x in items(which):
        batch.append(x)
        if len(batch) == 16:
            flush()
            if len(out) % 800 == 1:
                print(len(out) - 1, flush=True)
    if batch:
        flush()
    with open(HERE / f"predictions_synthetic_{which}.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)


if __name__ == "__main__":
    main(sys.argv[1])
