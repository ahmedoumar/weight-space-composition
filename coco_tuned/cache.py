"""Frozen OWLv2 Base on COCO photos: for every question the 300 best patches with score, box, objectness and the best score
any other COCO name gets on that patch.   python3.11 cache.py train | dev | test   -> /tmp/coco_train_dev/top_*.pt"""
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "encoder_handwritten_counter"))
from detector import SETS, Encoder, pad  # noqa: E402

TMP, TOP = Path("/tmp/coco_train_dev"), 300
SETS = {**SETS, "train": (HERE / "train.jsonl", TMP / "images")}


def main(name):
    path, folder = SETS[name]
    rows = [json.loads(line) for line in open(path)]
    nouns = sorted(json.loads((HERE / "noun_counts.json").read_text()))
    by = defaultdict(list)
    for r in rows:
        by[r["filename"]].append(r)
    files, encoder, out = list(by), Encoder(nouns), {}

    def read(f):
        while not (folder / f).exists():                       # the download may still be running
            time.sleep(2)
        return pad(Image.open(folder / f).convert("RGB"))

    with ThreadPoolExecutor(8) as pool:
        for s in range(0, len(files), 16):
            logit, obj, box = encoder(list(pool.map(read, files[s:s + 16])))
            for f, l, o, b in zip(files[s:s + 16], logit, obj, box):
                for r in by[f]:
                    c = nouns.index(r["target"])
                    v, i = l[:, c].topk(TOP)
                    other = l[i].index_fill(1, torch.tensor([c], device=l.device), -1e9).max(1).values
                    out[r["id"]] = v.cpu(), b[i].cpu(), o[i].cpu(), other.cpu()
            if s % 800 == 0:
                print(s, flush=True)
    cols = [torch.stack(c) for c in zip(*(out[r["id"]] for r in rows))]
    torch.save(dict(zip(("score", "box", "obj", "other"), cols), true=torch.tensor([r["t"] for r in rows]),
                    id=[r["id"] for r in rows], image=[str(r["filename"]) for r in rows], noun=[r["target"] for r in rows],
                    split=[r.get("split", name) for r in rows]), TMP / f"top_{name}.pt")
    print("done", name, len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
