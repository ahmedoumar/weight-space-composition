"""python evaluate.py --split test [--only distractor_load_v2]     python evaluate.py --stress"""
import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from model import LoopedViT
from write_weights import COLOURS, TOLERANCE, tokenize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "inputs"
DATASETS = {"distractor_load_v1": ("clean", "load", "fixed_total"),
            "distractor_load_v1_confirm": ("clean", "load", "fixed_total"),
            "distractor_load_v2": ("d0", "d1", "d2", "fixed_total"),
            "distractor_load_v2_confirm": ("d0", "d1", "d2", "fixed_total")}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RGB = {k: tuple(int(255 * v + .5) for v in rgb) for k, rgb in COLOURS.items()}


def load():
    model = LoopedViT()
    model.load_state_dict(torch.load(HERE / "weights.pt", weights_only=True))
    return model.to(DEVICE).eval()


@torch.inference_mode()
def predict(model, images, questions, batch=50):
    """images: uint8 (H, W, 3) arrays, one size per call; questions: strings with equally many words."""
    out = []
    for s in range(0, len(images), batch):
        x = torch.from_numpy(np.stack(images[s:s + batch])).to(DEVICE).permute(0, 3, 1, 2).float() / 255
        words = torch.tensor([tokenize(q) for q in questions[s:s + batch]], device=DEVICE)
        out.append(model(x, words).argmax(-1).cpu())
    return torch.cat(out).numpy()


def score(pred, true):
    true = np.asarray(true)
    return {"n": len(true), "correct": int((pred == true).sum()), "accuracy": round(float((pred == true).mean()), 4),
            "mae": round(float(np.abs(pred - true).mean()), 4), "max_count": int(true.max())}


def repo_data(split, only):
    model, results = load(), {}
    read = lambda r: np.asarray(Image.open(ROOT / r["image_path"]).convert("RGB"))
    for name in only or DATASETS:
        for variant in DATASETS[name]:
            rows = map(json.loads, open(ROOT / "data" / name / variant / "metadata.jsonl"))
            rows = [r for r in rows if r["split"] == split]
            if rows:
                with ThreadPoolExecutor(8) as pool:
                    images = list(pool.map(read, rows))
                key = f"{name}/{variant}"
                results[key] = score(predict(model, images, [r["question"] for r in rows]), [r["count"] for r in rows])
                print(key, results[key], flush=True)
    return results


def scene(rng, size=(320, 320), shapes=("rectangle",), lo=12, hi=60, gap=1, most=30, colours=tuple(COLOURS),
          background=None, corrupt=None, **_):
    """Objects at free positions, bounding boxes at least `gap` px apart -> image, asked colour, count."""
    H, W = size
    background = background or str(rng.choice(colours))
    colours = [c for c in colours if c != background]
    image = Image.new("RGB", (W, H), RGB[background])
    draw, taken, counts = ImageDraw.Draw(image), np.zeros((H, W), bool), dict.fromkeys(colours, 0)
    want, placed = rng.integers(0, most + 1), 0
    for _ in range(20 * most):
        if placed == want:
            break
        w, h = (int(v) for v in rng.integers(lo, hi + 1, 2))
        shape, col = str(rng.choice(shapes)), str(rng.choice(colours))
        if shape != "rectangle":
            h = w
        x, y = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
        if taken[max(0, y - gap):y + h + gap, max(0, x - gap):x + w + gap].any():
            continue
        taken[y:y + h, x:x + w] = True
        placed += 1
        counts[col] += 1
        box, fill = (x, y, x + w - 1, y + h - 1), RGB[col]
        if shape == "disc":
            draw.ellipse(box, fill=fill)
        elif shape == "triangle":
            draw.polygon([(x, box[3]), (box[2], box[3]), ((x + box[2]) // 2, y)], fill=fill)
        elif shape in ("ring", "nested"):
            draw.ellipse(box, outline=fill, width=max(2, w // 10))
            if shape == "nested":                      # same-colour square inside the ring's hole: one more object
                q = w // 2 - w // 8
                draw.rectangle((x + q, y + q, box[2] - q, box[3] - q), fill=fill)
                counts[col] += 1
        else:
            draw.rectangle(box, fill=fill)
    a = np.asarray(image)
    if corrupt == "jpeg":
        buf = BytesIO()
        image.save(buf, "JPEG", quality=90)
        a = np.asarray(Image.open(buf).convert("RGB"))
    elif corrupt:
        a = np.clip(a + rng.normal(0, corrupt, a.shape), 0, 255).round().astype(np.uint8)
    asked = str(rng.choice(colours))
    return a, asked, counts[asked]


def flood_count(mask):
    """Number of 8-connected components, by plain flood fill (independent of the network's algorithm)."""
    left, n = set(zip(*(v.tolist() for v in np.nonzero(mask)))), 0
    while left:
        n, stack = n + 1, [left.pop()]
        while stack:
            y, x = stack.pop()
            for q in [(y + a, x + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]:
                if q in left:
                    left.remove(q)
                    stack.append(q)
    return n


def blobs(rng, size=(110, 110), **_):
    """Random tangled two-colour texture; the truth comes from a flood fill."""
    z = rng.random(size)
    for _ in range(int(rng.integers(0, 4))):
        z = (z + np.roll(z, 1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 0) + np.roll(z, -1, 1)) / 5
    mask = z > np.quantile(z, rng.uniform(.3, .95))
    fg, bg = (str(c) for c in rng.choice(list(COLOURS), 2, replace=False))
    a = np.where(mask[..., None], RGB[fg], RGB[bg]).astype(np.uint8)
    return a, fg, flood_count(mask)


def gradients(rng, size=(110, 110), **_):
    """Photo-like: every pixel has its own smoothly varying colour, many right at the matching threshold."""
    z = rng.random((*size, 3))
    for _ in range(int(rng.integers(1, 8))):
        z = (z + np.roll(z, 1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 0) + np.roll(z, -1, 1)) / 5
    a = ((z - z.min()) / np.ptp(z) * 255).round().astype(np.uint8)
    asked = str(rng.choice(["gray", "purple", "green", "black", "white"]))
    return a, asked, flood_count(np.abs(a / 255 - np.array(COLOURS[asked])).sum(-1) < TOLERANCE)


ORIGINAL = dict(colours=("red", "blue", "black", "white"), background="white")
SOLID = ("rectangle", "disc", "triangle")
TESTS = {
    "11 colours, any background, gaps down to 1 px": dict(shapes=SOLID),
    "objects 1-3 px wide, gaps down to 1 px": dict(lo=1, hi=3, most=100),
    "rings": dict(shapes=("ring",), lo=30),
    "rings with an object inside": dict(shapes=("nested",), lo=30),
    "up to 2,500 small objects in all (counts to ~300)": dict(lo=2, hi=5, most=2500),
    "image 512 x 512": dict(size=(512, 512), shapes=SOLID, hi=150),
    "image 201 x 333": dict(size=(201, 333), shapes=SOLID),
    "random tangled blobs, truth from flood fill": dict(make=blobs),
    "photo-like colour gradients, truth from flood fill": dict(make=gradients),
    "pixel noise, sigma 10/255": dict(shapes=SOLID, corrupt=10),
    "pixel noise, sigma 20/255": dict(shapes=SOLID, corrupt=20),
    "JPEG 90, red/blue/black on white, gap >= 4": dict(gap=4, corrupt="jpeg", **ORIGINAL),
    "JPEG 90, 11 colours, any background, gap >= 4": dict(gap=4, corrupt="jpeg"),
}


def make(args):
    seed, i, name = args
    kw = TESTS[name]
    return kw.get("make", scene)(np.random.default_rng([seed, i]), **kw)


def stress(n):
    model, results = load(), {}
    with ProcessPoolExecutor(16) as pool:
        data = {k: pool.map(make, [(s, i, k) for i in range(n)], chunksize=10) for s, k in enumerate(TESTS)}
        for name, items in data.items():
            images, asked, true = zip(*items)
            questions = [f"How many {c} objects are in this image?" for c in asked]
            big = images[0].shape[0] > 320
            results[name] = score(predict(model, images, questions, 16 if big else 50), true)
            print(f"{name:52s}", results[name], "loops in last batch:", model.loops, flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "val", "test"))
    ap.add_argument("--only", nargs="+", choices=DATASETS)
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--n", type=int, default=200, help="scenes per stress test")
    args = ap.parse_args()
    if args.stress:
        (HERE / "results_stress.json").write_text(json.dumps(stress(args.n), indent=1) + "\n")
    elif args.split:
        results = repo_data(args.split, args.only)
        path = HERE / f"results_{args.split}.json"
        with open(path.with_suffix(".lock"), "w") as lock:          # datasets may be scored in parallel (--only)
            fcntl.flock(lock, fcntl.LOCK_EX)
            old = json.loads(path.read_text()) if path.exists() else {}
            path.write_text(json.dumps(dict(sorted({**old, **results}.items())), indent=1) + "\n")
    else:
        ap.error("give --split or --stress")
