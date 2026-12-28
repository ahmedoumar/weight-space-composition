"""Frozen OWLv2 Base. For one photo and one object name, every one of its 60 x 60 patches gives a match score (logit),
an objectness logit and a box (centre x, centre y, width, height; 1 = longer photo side).

python detector.py dev    caches the 1,000 train photos      python detector.py test   caches the frozen val2017 test"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, Owlv2ForObjectDetection

HERE = Path(__file__).resolve().parent
NAME, SIDE = "google/owlv2-base-patch16-ensemble", 960
REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
SETS = {"dev": (HERE / "dev.jsonl", Path("/tmp/coco_train_dev/images")),
        "test": (HERE.parent / "inputs" / "results/distractor_load_v2_coco_lr4e-4/seed_42/pairs.jsonl",
                 Path("/tmp/dlv2_coco_42/val2017"))}
CACHE = Path("/tmp/coco_train_dev")


def rows_of(name):
    return [json.loads(line) for line in open(SETS[name][0])]


def pad(im):
    """Resize to a longer side of 960 and pad right / below with gray, as OWLv2 expects."""
    f = SIDE / max(im.size)
    im = im.resize([max(1, round(v * f)) for v in im.size], Image.Resampling.BICUBIC)
    out = Image.new("RGB", (SIDE, SIDE), (128, 128, 128))
    out.paste(im, (0, 0))
    return np.asarray(out)


class Encoder:
    @torch.inference_mode()
    def __init__(self, nouns):
        self.model = Owlv2ForObjectDetection.from_pretrained(NAME, revision=REVISION, dtype=torch.float32).cuda().eval()
        tok = AutoTokenizer.from_pretrained(NAME, revision=REVISION)
        ids = tok([f"a photo of a {n}" for n in nouns], padding="max_length", max_length=16, truncation=True,
                  return_tensors="pt").to("cuda")
        q = self.model.owlv2.text_projection(self.model.owlv2.text_model(**ids).pooler_output)
        self.q = torch.nn.functional.normalize(q, dim=-1)
        self.mean = torch.tensor([.48145466, .4578275, .40821073], device="cuda").view(3, 1, 1)
        self.std = torch.tensor([.26862954, .26130258, .27577711], device="cuda").view(3, 1, 1)

    @torch.inference_mode()
    def __call__(self, images):
        """padded uint8 images -> logits (B, 3600, nouns), objectness (B, 3600), boxes (B, 3600, 4)"""
        m = self.model
        x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float() / 255
        f = m.owlv2.vision_model((x - self.mean) / self.std).last_hidden_state   # half precision moves logits by > 1
        f = m.owlv2.vision_model.post_layernorm(f)
        f = m.layer_norm(f[:, 1:] * f[:, :1])
        return (m.class_head(f, self.q[None].expand(len(f), -1, -1), None)[0], m.objectness_predictor(f),
                m.box_predictor(f, f.unflatten(1, (SIDE // 16, SIDE // 16))))


def cache(name):
    rows, folder = rows_of(name), SETS[name][1]
    nouns = sorted({r["target"] for r in rows})
    encoder = Encoder(nouns)
    files = list(dict.fromkeys(r["filename"] for r in rows))
    out = {}
    with ThreadPoolExecutor(16) as pool:
        loaded = pool.map(lambda f: pad(Image.open(folder / f).convert("RGB")), files)
        for s in range(0, len(files), 16):
            b = files[s:s + 16]
            for file, *v in zip(b, *(x.cpu() for x in encoder([next(loaded) for _ in b]))):
                out[file] = v
    d = dict(logit=torch.stack([out[r["filename"]][0][:, nouns.index(r["target"])] for r in rows]),
             objectness=torch.stack([out[r["filename"]][1] for r in rows]),
             box=torch.stack([out[r["filename"]][2] for r in rows]),
             true=torch.tensor([r["t"] for r in rows]), id=[r["id"] for r in rows])
    torch.save(d, CACHE / f"owlv2_{name}.pt")
    print(name, {k: tuple(v.shape) for k, v in d.items() if k != "id"})


if __name__ == "__main__":
    cache(sys.argv[1])
