"""Frozen encoder -> programmed router (top-1) -> one of two programmed experts. Generic code: nothing here knows what
counting, comparing, a colour or a cue word is. All of that is in the weights (write_weights.py).

    question reader + router   transformer over [router token, 2 slot tokens, noun tokens, question tokens]
    selection                  cross-attention: each slot looks up one noun and copies that noun's match scores
    expert 1                   ../encoder_handwritten_counter, its weights file loaded as it is      0-100
    expert 2                   transformer over the patches                                          no / yes
Only the expert with the highest router logit is run."""
import importlib.util
from pathlib import Path

import torch
from torch import nn

COUNTER = Path(__file__).resolve().parent.parent / "encoder_handwritten_counter"
_spec = importlib.util.spec_from_file_location("counter_model", COUNTER / "model.py")
counter_model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(counter_model)
Block, Counter = counter_model.Block, counter_model.Counter

TOKENS, SLOTS, POSITIONS = 512, 2, 128                # width of the frozen token vectors; slot tokens; longest input


class Router(nn.Module):
    def __init__(self, extra=64, heads=4, hidden=(96, 2, 8, 1), experts=2):
        super().__init__()
        dim = TOKENS + extra                          # stream = frozen token vector + programmed dimensions
        self.special = nn.Parameter(torch.zeros(1 + SLOTS, dim))
        self.kind = nn.Parameter(torch.zeros(2, dim))                    # added to noun tokens / question tokens
        self.position = nn.Parameter(torch.zeros(POSITIONS, dim))        # added to question tokens
        self.blocks = nn.ModuleList(Block(dim, heads, h) for h in hidden)
        self.head = nn.Linear(dim, experts)
        self.q, self.k = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.double()

    def forward(self, nouns, question, scores):
        """nouns, question: frozen token vectors (n, 512), (m, 512); scores: (images, n, patches), the match scores of
        the noun each noun token belongs to. -> router logits (experts,), selected scores (images, slots, patches)"""
        pad = lambda x: nn.functional.pad(x.double(), (0, self.kind.shape[1] - TOKENS))
        x = torch.cat([self.special, pad(nouns) + self.kind[0], pad(question) + self.kind[1] + self.position[:len(question)]])[None]
        for block in self.blocks:
            x = block(x)
        x = x[0]
        slots = x[1:1 + SLOTS]
        attention = (self.q(slots) @ self.k(x).T).softmax(-1)            # over all tokens; only noun tokens carry scores
        n = 1 + SLOTS
        return self.head(x[0]), attention[:, n:n + len(nouns)] @ scores.double()


class Comparer(nn.Module):
    def __init__(self, inputs=6, dim=40, heads=10, hidden=(1041, 22, 2, 1), classes=2):
        super().__init__()
        self.embed = nn.Linear(inputs, dim)
        self.start = nn.Parameter(torch.zeros(dim))
        self.blocks = nn.ModuleList(Block(dim, heads, h) for h in hidden)
        self.head = nn.Linear(dim, classes)
        self.double()

    def forward(self, patches):
        """patches: (B, N, 6) = scores of slot 1 and slot 2, box -> (B, classes)"""
        x = torch.cat([self.start.expand(len(patches), 1, -1), self.embed(patches.double())], 1)
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, 0])


class ProgrammedExperts(nn.Module):
    """experts: list of (network, how many slots it reads)."""
    def __init__(self, experts=2):
        super().__init__()
        self.router = Router(experts=experts)
        self.experts = nn.ModuleList([Counter(), Comparer()][:experts])
        self.reads = [1, 2][:experts]

    @torch.inference_mode()
    def forward(self, nouns, question, scores, box, batch=4):
        """One question about a batch of images. scores: (B, noun tokens, patches), box: (B, patches, 4).
        -> (index of the expert that ran, its answers (B,))"""
        logits, slots = self.router(nouns, question, scores)
        e = int(logits.argmax())
        x = torch.cat([slots[:, :self.reads[e]].transpose(1, 2), box.double()], -1)
        return e, torch.cat([self.experts[e](b).argmax(-1) for b in x.split(batch)])
