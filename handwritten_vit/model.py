"""A plain small vision transformer. Nothing here is specific to counting: all task logic is in the weights.

    x = [question token, 400 patch tokens] + position embedding
    3 x  { x += Attention(x);  x += MLP(x) }      (softmax attention, ReLU MLP, no LayerNorm)
    logits = Linear(x[question token])
"""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Config:
    image: int = 320
    patch: int = 16
    dim: int = 88
    heads: int = 4
    layers: int = 3
    hidden: int = 144
    questions: int = 3   # "how many red / blue / black"
    classes: int = 41    # answers 0..40

    @property
    def side(self):
        return self.image // self.patch

    @property
    def tokens(self):
        return self.side ** 2 + 1


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x):
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        a = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1)
        return self.o((a @ v).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn = Attention(c.dim, c.heads)
        self.fc1, self.fc2 = nn.Linear(c.dim, c.hidden), nn.Linear(c.hidden, c.dim)

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.fc2(torch.relu(self.fc1(x)))


class ViT(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.config = c
        self.patch = nn.Conv2d(3, c.dim, c.patch, c.patch)
        self.question = nn.Embedding(c.questions, c.dim)
        self.pos = nn.Parameter(torch.zeros(c.tokens, c.dim))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.head = nn.Linear(c.dim, c.classes)

    def forward(self, image, question):
        """image: (B, 3, 320, 320) in [0, 1]; question: (B,) colour id -> (B, classes) logits."""
        patches = self.patch(image).flatten(2).transpose(1, 2)
        x = torch.cat([self.question(question)[:, None], patches], 1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, 0])
