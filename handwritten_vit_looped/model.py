"""A small looped vision transformer. Nothing here is specific to counting: all task logic is in the weights.

    x = [question words, patches]                              (word embeddings; patch embedding + 2-D position table)
    x = setup blocks(x);  repeat x = loop block(x) until x stops changing;  x = readout block(x)
    logits = Linear(x[first token])
Every block is  x += Attention(x);  x += MLP(x)  with softmax attention, a ReLU MLP and no LayerNorm.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Config:
    patch: int = 8
    max_side: int = 64      # patches, i.e. images up to 512 x 512
    dim: int = 320
    heads: int = 8
    hidden: int = 384
    words: int = 32
    classes: int = 1001     # answers 0..1000


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.q, self.k, self.v, self.o = (nn.Linear(c.dim, c.dim) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(c.dim, c.hidden), nn.Linear(c.hidden, c.dim)

    def forward(self, x, cache=None):
        """cache: a dict kept between loops. Speed only: if queries and keys are exactly those of the previous loop,
        the softmax would give the same attention pattern again, so it is reused."""
        q, k, v = (f(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f in (self.q, self.k, self.v))
        if cache is None or not cache or not (torch.equal(q, cache["q"]) and torch.equal(k, cache["k"])):
            shared = bool((q == q[:1]).all() and (k == k[:1]).all())        # same pattern for the whole batch
            a = (q[:1] @ k[:1].mT if shared else q @ k.mT) / q.shape[-1] ** 0.5
            a = a.softmax(-1)
            if cache is not None:
                cache.update(q=q, k=k, a=a)
        else:
            a = cache["a"]
        if len(a) == 1:                                                      # one pattern: one big matmul per head
            v = (a[0] @ v.permute(1, 2, 0, 3).flatten(2)).unflatten(-1, (len(x), -1)).permute(2, 0, 1, 3)
        else:
            v = a @ v
        x = x + self.o(v.transpose(1, 2).flatten(2))
        return x + self.fc2(torch.relu(self.fc1(x)))


class LoopedViT(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.config = c
        self.reuse_attention = True
        self.word = nn.Embedding(c.words, c.dim)
        self.patch = nn.Conv2d(3, c.dim, c.patch, c.patch)
        self.pos = nn.Parameter(torch.zeros(c.dim, c.max_side, c.max_side))
        self.setup = nn.ModuleList([Block(c), Block(c)])
        self.loop = Block(c)
        self.readout = Block(c)
        self.head = nn.Linear(c.dim, c.classes)

    def forward(self, image, words):
        """image: (B, 3, H, W) in [0, 1], any H, W <= 512; words: (B, L) word ids -> (B, classes) logits."""
        p, (h, w) = self.config.patch, image.shape[-2:]
        image = F.pad(image, (0, -w % p, 0, -h % p), value=-1.0)      # -1 = "no pixel here"
        patches = self.patch(image)
        patches = patches + self.pos[:, :patches.shape[2], :patches.shape[3]]
        x = torch.cat([self.word(words), patches.flatten(2).transpose(1, 2)], 1)
        for block in self.setup:
            x = block(x)
        self.loops, cache = 0, {}
        while self.loops < h + w + 2 * p:                               # generic cap; normally stops far earlier
            before, x = x, self.loop(x, cache if self.reuse_attention else None)
            self.loops += 1
            if self.loops % 8 == 0 and (x - before).abs().max() < 1e-3:
                break
        return self.head(self.readout(x)[:, 0])
