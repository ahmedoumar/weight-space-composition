"""A looped transformer on top of the frozen encoder. Generic code: all counting logic is in the weights.

    tokens = [start token, one token per encoder patch: Linear(match score, box centre x, y, width, height)]
    x = setup blocks(x);   repeat x = loop block(x) until x stops changing;   logits = Linear(readout block(x)[start])
Every block: x += Attention(x); x += MLP(x), with softmax attention, ReLU MLP, no LayerNorm, float64.
"""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, dim, heads, head_dim, hidden):
        super().__init__()
        self.heads, inner = heads, heads * head_dim
        self.q, self.k, self.v, self.o = *(nn.Linear(dim, inner) for _ in range(3)), nn.Linear(inner, dim)
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        q, k, v = (f(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f in (self.q, self.k, self.v))
        if self.q.weight.any() or self.q.bias.any():
            v = (q @ k.mT / q.shape[-1] ** .5).softmax(-1) @ v
        else:                                                # all queries 0: softmax is uniform, so just average (speed)
            v = v.mean(2, keepdim=True).expand_as(v)
        x = x + self.o(v.transpose(1, 2).flatten(2))
        return x + self.fc2(torch.relu(self.fc1(x)))


class LoopedCounter(nn.Module):
    def __init__(self, inputs=5, dim=40, classes=101, max_loops=100):
        super().__init__()
        self.max_loops = max_loops
        self.embed, self.start = nn.Linear(inputs, dim), nn.Parameter(torch.zeros(dim))
        self.setup = nn.ModuleList([Block(dim, 1, 4, 1038), Block(dim, 1, 4, 4), Block(dim, 1, 4, 2)])
        self.loop = Block(dim, 16, 4, 65)
        self.readout, self.head = Block(dim, 1, 4, 1), nn.Linear(dim, classes)
        self.double()

    def forward(self, patches):
        """patches: (B, N, 5) -> (B, classes)"""
        x = torch.cat([self.start.expand(len(patches), 1, -1), self.embed(patches.double())], 1)
        for block in self.setup:
            x = block(x)
        for self.loops in range(1, self.max_loops + 1):
            before, x = x, self.loop(x)
            if torch.equal(before, x):
                break
        return self.head(self.readout(x)[:, 0])
