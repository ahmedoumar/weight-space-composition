"""Cache what the frozen encoder sees:  python3.11 detections.py val | test

For every distractor_load_v2 image: the match score of each of the 3,600 patches with each noun, and its box."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "encoder_handwritten_counter"))
ROOT = HERE.parent / "inputs"
NOUNS = ["red square", "blue square", "black square"]
SETS = ("d0", "d1", "d2", "fixed_total")


def path(split):
    return Path(f"/tmp/coco_train_dev/experts_{split}.pt")


def images(split):
    """[(set name, metadata row)]"""
    return [(d, r) for d in SETS for r in map(json.loads, open(ROOT / f"data/distractor_load_v2/{d}/metadata.jsonl"))
            if r["split"] == split]


if __name__ == "__main__":
    from detector import Encoder, pad
    rows, encoder, logits, boxes = images(sys.argv[1]), Encoder(NOUNS), [], []
    read = lambda x: pad(Image.open(ROOT / x[1]["image_path"]).convert("RGB"))
    with ThreadPoolExecutor(8) as pool:
        for k in range(0, len(rows), 16):
            logit, _, box = encoder(list(pool.map(read, rows[k:k + 16])))
            logits.append(logit.cpu()), boxes.append(box.cpu())
    path(sys.argv[1]).parent.mkdir(exist_ok=True)
    torch.save({"logit": torch.cat(logits), "box": torch.cat(boxes)}, path(sys.argv[1]))
    print(sys.argv[1], len(rows), "images")
