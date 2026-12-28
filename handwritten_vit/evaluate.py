"""Score weights.pt.   python evaluate.py --split train   (repo datasets)      python evaluate.py --stress"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from model import ViT
from write_weights import COLOURS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "inputs"
DATASETS = {"distractor_load_v1": ("clean", "load", "fixed_total"),
            "distractor_load_v1_confirm": ("clean", "load", "fixed_total"),
            "distractor_load_v2": ("d0", "d1", "d2", "fixed_total"),
            "distractor_load_v2_confirm": ("d0", "d1", "d2", "fixed_total")}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(cut_neighbour_heads=False):
    model = ViT()
    model.load_state_dict(torch.load(HERE / "weights.pt", weights_only=True))
    if cut_neighbour_heads:
        torch.nn.init.zeros_(model.blocks[1].attn.o.weight)
    return model.to(DEVICE).eval()


@torch.inference_mode()
def predict(model, images, questions, batch=100):
    """images: list of (320, 320, 3) uint8 arrays."""
    out = []
    for s in range(0, len(images), batch):
        x = torch.from_numpy(np.stack(images[s:s + batch])).to(DEVICE).permute(0, 3, 1, 2).float() / 255
        out.append(model(x, torch.tensor(questions[s:s + batch], device=DEVICE)).argmax(-1).cpu())
    return torch.cat(out).numpy()


def score(pred, true):
    true = np.asarray(true)
    return {"n": len(true), "correct": int((pred == true).sum()), "accuracy": round(float((pred == true).mean()), 4),
            "mae": round(float(np.abs(pred - true).mean()), 4), "max_count": int(true.max())}


def repo_data(split):
    model, cut, results = load(), load(cut_neighbour_heads=True), {}
    read = lambda r: np.asarray(Image.open(ROOT / r["image_path"]).convert("RGB"))
    for name, variants in DATASETS.items():
        for variant in variants:
            rows = map(json.loads, open(ROOT / "data" / name / variant / "metadata.jsonl"))
            rows = [r for r in rows if r["split"] == split]
            if not rows:
                continue
            with ThreadPoolExecutor(16) as pool:
                images = list(pool.map(read, rows))
            q, true = [COLOURS.index(r["target_color"]) for r in rows], [r["count"] for r in rows]
            res = score(predict(model, images, q), true)
            res["accuracy_without_neighbour_heads"] = score(predict(cut, images, q), true)["accuracy"]
            results[f"{name}/{variant}"] = res
            print(f"{name}/{variant:12s}", res, flush=True)
    return results


def scene(rng, shapes, lo, hi, gap, most=30):
    """Objects of random size and colour at free pixel positions, bounding boxes at least `gap` px apart."""
    image = Image.new("RGB", (320, 320), "white")
    draw, boxes, counts = ImageDraw.Draw(image), [], [0, 0, 0]
    want = rng.integers(0, most + 1)
    for _ in range(400):
        if len(boxes) == want:
            break
        w, h = rng.integers(lo, hi + 1, 2)
        shape = shapes[rng.integers(len(shapes))]
        if shape != "rectangle":
            h = w
        x, y = rng.integers(0, 321 - w), rng.integers(0, 321 - h)
        if any(x < X + W + gap and X < x + w + gap and y < Y + H + gap and Y < y + h + gap for X, Y, W, H in boxes):
            continue
        boxes.append((x, y, w, h))
        col = rng.integers(3)
        counts[col] += 1
        box, fill = tuple(int(v) for v in (x, y, x + w - 1, y + h - 1)), COLOURS[col]
        if shape == "disc":
            draw.ellipse(box, fill=fill)
        elif shape == "triangle":
            draw.polygon([(box[0], box[3]), (box[2], box[3]), ((box[0] + box[2]) // 2, box[1])], fill=fill)
        elif shape == "ring":
            draw.ellipse(box, outline=fill, width=6)
        else:
            draw.rectangle(box, fill=fill)
    return np.asarray(image), counts


def noisy(a, rng, sigma):
    return np.clip(a + rng.normal(0, sigma, a.shape), 0, 255).round().astype(np.uint8)


def jpeg(a, rng):
    buf = BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=90)
    return np.asarray(Image.open(buf).convert("RGB"))


def stress(n=1000):
    rect, same = ("rectangle",), lambda a, rng: a
    tests = {  # name: (shapes, min size, max size, min gap, corruption)
        "rectangles 4-60 px, free positions, gap >= 4": (rect, 4, 60, 4, same),
        "rectangles + discs + triangles, 12-60 px": (("rectangle", "disc", "triangle"), 12, 60, 4, same),
        "expected to fail: rectangles with gaps down to 1 px": (rect, 12, 60, 1, same),
        "expected to fail: rectangles 2-3 px": (rect, 2, 3, 4, same),
        "expected to fail: rings (holes)": (("ring",), 30, 60, 4, same),
        "pixel noise, sigma 2/255": (rect, 12, 60, 4, lambda a, r: noisy(a, r, 2)),
        "pixel noise, sigma 10/255": (rect, 12, 60, 4, lambda a, r: noisy(a, r, 10)),
        "JPEG quality 90": (rect, 12, 60, 4, jpeg),
    }
    model, results = load(), {}
    for seed, (name, (shapes, lo, hi, gap, corrupt)) in enumerate(tests.items()):
        rng = np.random.default_rng(seed)
        images, q, true = [], [], []
        for _ in range(n):
            image, counts = scene(rng, shapes, lo, hi, gap)
            images.append(corrupt(image, rng))
            q.append(int(rng.integers(3)))
            true.append(counts[q[-1]])
        results[name] = score(predict(model, images, q), true)
        print(f"{name:55s}", results[name], flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "val", "test"))
    ap.add_argument("--stress", action="store_true")
    args = ap.parse_args()
    if not (args.split or args.stress):
        ap.error("give --split or --stress")
    if args.split:
        (HERE / f"results_{args.split}.json").write_text(json.dumps(repo_data(args.split), indent=1) + "\n")
    if args.stress:
        (HERE / "results_stress.json").write_text(json.dumps(stress(), indent=1) + "\n")
