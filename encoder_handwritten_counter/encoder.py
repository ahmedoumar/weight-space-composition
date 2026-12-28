"""Frozen SigLIP 2 Base (patch 16, 512 px): dense patch features, and one text vector per object name."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoTokenizer, SiglipModel

NAME = "google/siglip2-base-patch16-512"
REVISION = "a89f5c5093f902bf39d3cd4d81d2c09867f0724b"
SIDE, GRID = 512, 32
HERE = Path(__file__).resolve().parent
DEV = Path("/tmp/coco_train_dev")
DEVICE = "cuda"


class Encoder:
    def __init__(self):
        self.model = SiglipModel.from_pretrained(NAME, revision=REVISION, dtype=torch.float32).to(DEVICE).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(NAME, revision=REVISION)

    @torch.inference_mode()
    def text(self, nouns, templates=("a photo of a {}.",)):
        out = 0
        for t in templates:
            ids = self.tokenizer([t.format(n).lower() for n in nouns], padding="max_length", max_length=64,
                                 truncation=True, return_tensors="pt").input_ids.to(DEVICE)
            v = self.model.text_model(input_ids=ids).pooler_output
            out = out + torch.nn.functional.normalize(v, dim=-1)
        return torch.nn.functional.normalize(out, dim=-1)

    def dense(self, x):
        """Text-comparable feature of every patch: the pooling head applied to each patch on its own."""
        head = self.model.vision_model.head
        x = head.attention.out_proj(self._value(head.attention, x))
        return torch.nn.functional.normalize(x + head.mlp(head.layernorm(x)), dim=-1)

    @staticmethod
    def _value(attn, x):
        d = attn.embed_dim
        return torch.nn.functional.linear(x, attn.in_proj_weight[2 * d:], attn.in_proj_bias[2 * d:])

    @torch.inference_mode()
    def layers(self, images):
        """images: uint8 (B, 512, 512, 3) -> list of 13 (B, 1024, 768) states, and the dense text-comparable ones."""
        x = torch.from_numpy(images).to(DEVICE).permute(0, 3, 1, 2).float() / 127.5 - 1
        v = self.model.vision_model                      # full precision: half precision visibly changes the features
        x = v.embeddings(x)
        hs = [x]
        for layer in v.encoder.layers:
            x = layer(x, None)
            x = x[0] if isinstance(x, tuple) else x
            hs.append(x)
        last = v.post_layernorm(x.float())
        return hs, self.dense(last)


def read(path):
    return np.asarray(Image.open(path).convert("RGB").resize((SIDE, SIDE), Image.Resampling.BICUBIC))


def read_all(paths):
    with ThreadPoolExecutor(16) as pool:
        return np.stack(list(pool.map(read, paths)))


def coverage(ann, size):
    """Fraction of each patch covered by one annotated object: (32, 32)."""
    f = 128
    im = Image.new("L", (f, f))
    for poly in ann["seg"]:
        p = np.array(poly).reshape(-1, 2) * [f / size[0], f / size[1]]
        ImageDraw.Draw(im).polygon([tuple(q) for q in p], fill=1, outline=1)
    return np.asarray(im, float).reshape(GRID, 4, GRID, 4).mean((1, 3))


def dev_rows():
    return [json.loads(line) for line in open(HERE / "dev.jsonl")]


def dev_anns():
    return json.loads((DEV / "anns.json").read_text())
