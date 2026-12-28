"""The small transformer on top of the frozen encoder. Generic code: all counting logic is in the weights.

    tokens = [start token, one token per encoder patch: Linear(match score, box centre x, y, width, height)]
    4 x { x += Attention(x);  x += MLP(x) }        softmax attention, ReLU MLP, no LayerNorm, float64
    logits = Linear(start token)                   answers 0..100
"""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        q, k, v = (f(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f in (self.q, self.k, self.v))
        if self.q.weight.any() or self.q.bias.any():
            v = (q @ k.mT / q.shape[-1] ** .5).softmax(-1) @ v
        else:                                                # all queries 0: softmax is uniform, so just average (speed)
            v = v.mean(2, keepdim=True).expand_as(v)
        x = x + self.o(v.transpose(1, 2).flatten(2))
        return x + self.fc2(torch.relu(self.fc1(x)))


class Counter(nn.Module):
    def __init__(self, inputs=5, dim=36, heads=9, hidden=(1038, 20, 1, 1), classes=101):
        super().__init__()
        self.embed = nn.Linear(inputs, dim)
        self.start = nn.Parameter(torch.zeros(dim))
        self.blocks = nn.ModuleList(Block(dim, heads, h) for h in hidden)
        self.head = nn.Linear(dim, classes)
        self.double()

    def forward(self, patches):
        """patches: (B, N, 5) -> (B, classes)"""
        x = torch.cat([self.start.expand(len(patches), 1, -1), self.embed(patches.double())], 1)
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, 0])
