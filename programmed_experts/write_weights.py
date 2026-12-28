"""Set every new weight by formula: the router, and the comparison expert. No gradients, no fitting, no data.
The counting expert is ../encoder_handwritten_counter/weights.pt, loaded unchanged; its three settings (WIDTH, FLOOR,
MARGIN) are reused for comparison, so nothing was chosen on the images used here.

ROUTER. A word is recognised by one linear unit on the encoder's frozen token vectors E. With mean m and covariance C of
the whole vocabulary, the unit for token t is  w = C^-1 (E_t - m),  scaled so that it answers 1 for t itself. No other of
the 49,408 tokens gets above 0.79 for any word below, so a threshold at 0.9 recognises exactly that token.

COMPARISON. Yes if more patches are kept for slot 1 than for slot 2. Every patch belongs to the slot whose score is
higher, so one object cannot count for both; duplicates are removed by the counter's rule."""
import math
import sys
from pathlib import Path

import torch

from model import COUNTER, TOKENS, Comparer, ProgrammedExperts, Router

sys.path.append(str(COUNTER))
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("counter_weights", COUNTER / "write_weights.py")
_mine = sys.modules.pop("model")                      # the counter's script does `from model import Counter`
sys.modules["model"] = sys.modules["counter_model"] = __import__("model").counter_model
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)
sys.modules["model"] = _mine
WIDTH, FLOOR, MARGIN, EDGES, KNOTS, SHARP, STEP = C.WIDTH, C.FLOOR, C.MARGIN, C.EDGES, C.KNOTS, C.SHARP, C.STEP

HERE = Path(__file__).resolve().parent

# Words the router knows, as tokens of the encoder's tokenizer ("</w>" ends a word; "outnumber" is "out" + "number</w>").
COLOURS = ["red", "blue", "black", "green", "yellow", "white", "gray", "grey", "orange", "purple", "pink", "brown"]
COUNT = ["many", "count", "counting", "number", "numbers", "total", "amount", "quantity", "tally", "sum"]
GREATER = ["more", "greater", "larger", "bigger", "higher", "exceed", "exceeds", "surpass", "majority", "than"]
SMALLER = ["fewer", "less", "lesser", "smaller", "lower", "below", "minority"]
PIECES = {"out": "greater", "numbered</w>": "smaller"}      # outnumber(s), outnumbered

# Programmed dimensions of the router, after the 512 of the token vector
P = lambda i: TOKENS + i
ROUTER, SLOT1, SLOT2, NOUN, POS = (P(i) for i in range(5))
N_COUNT, N_COMPARE, N_SMALLER, IS_COLOUR = (P(i) for i in range(5, 9))                   # flags on question tokens
M_COUNT, M_COMPARE, M_SMALLER, M_ONE = (P(i) for i in range(9, 13))                      # their averages over all tokens
FLIP, FIRST, LAST = (P(i) for i in range(13, 16))
COL = lambda c: P(16 + c)                                                                # colour of a token
WANT = lambda c: P(32 + c)                                                               # colour a slot asks for


@torch.no_grad()
def write_router(m, E, ids):
    """E: frozen token table (49408, 512); ids: token string -> row"""
    for p in m.parameters():
        p.zero_()
    E = E.double()
    mean = E.mean(0)
    inv = torch.linalg.inv((E - mean).T @ (E - mean) / len(E))
    m.special[0, ROUTER] = m.special[1, SLOT1] = m.special[2, SLOT2] = 1
    m.kind[0, NOUN] = 1
    m.position[:, POS] = torch.arange(len(m.position), dtype=torch.float64)

    # Block 1 (attention zero). MLP: 0/1 flags for the known words. Special tokens have a zero token vector: response
    # -w.m, checked below to stay under the threshold as well.
    b, n, worst = m.blocks[0], 0, -9.
    words = [(w + "</w>", [(COL(c), 1), (IS_COLOUR, 1)]) for c, w in enumerate(COLOURS)]
    words += [(w + "</w>", [(N_COUNT, 1)]) for w in COUNT]
    words += [(w + "</w>", [(N_COMPARE, 1)]) for w in GREATER]
    words += [(w + "</w>", [(N_COMPARE, 1), (N_SMALLER, 1)]) for w in SMALLER]
    words += [(w, [(N_COMPARE, 1)] + ([(N_SMALLER, 1)] if v == "smaller" else [])) for w, v in PIECES.items()]
    for w, writes in words:
        d = E[ids[w]] - mean
        w_ = inv @ d / (d @ inv @ d)
        other = (E - mean) @ w_
        other[ids[w]] = -9
        worst = max(worst, float(other.max()), float(-mean @ w_))
        for j in (0, 1):                              # step from 0 to 1 at a response of 0.9
            b.fc1.weight[n, :TOKENS], b.fc1.bias[n] = STEP * w_, -STEP * (.9 + float(mean @ w_)) - j
            for d_, v in writes:
                b.fc2.weight[d_, n] = v * (1 - 2 * j)
            n += 1
    assert worst < .8, worst

    # Block 2 attention (all queries zero = plain average over the T tokens). MLP: FLIP = 1 if any "smaller" word.
    b = m.blocks[1]
    for i, (a, o) in enumerate(((N_COUNT, M_COUNT), (N_COMPARE, M_COMPARE), (N_SMALLER, M_SMALLER), (ROUTER, M_ONE))):
        b.v.weight[i, a] = b.o.weight[o, i] = 1
    for j in (0, 1):
        b.fc1.weight[j, M_SMALLER], b.fc1.weight[j, M_ONE], b.fc1.bias[j] = STEP, -STEP / 2, -j
        b.fc2.weight[FLIP, j] = 1 - 2 * j

    # Block 3 (attention zero). MLP: slot 1 wants the first colour named and slot 2 the last; with a "smaller" word the
    # other way round, because "fewer A than B" is "more B than A".
    b = m.blocks[2]
    for n, (slot, flip, out) in enumerate(((SLOT1, 0, FIRST), (SLOT2, 1, FIRST), (SLOT2, 0, LAST), (SLOT1, 1, LAST))):
        b.fc1.weight[n, slot], b.fc1.weight[n, FLIP], b.fc1.bias[n] = 1, 2 * flip - 1, -flip
        b.fc2.weight[out, n] = 1

    # Block 4 attention: a slot looks at the first / last colour word of the question and copies which colour it is.
    # logit_j = G [ 1000 (IS_COLOUR_j - NOUN_j) -+ position_j ]
    b, dh = m.blocks[3], (TOKENS + 64) // 4
    g = 100 * math.sqrt(dh)
    b.q.weight[0, SLOT1] = b.q.weight[0, SLOT2] = 1
    b.k.weight[0, IS_COLOUR], b.k.weight[0, NOUN] = 1000 * g, -1000 * g
    b.q.weight[1, FIRST], b.q.weight[1, LAST], b.k.weight[1, POS] = -1, 1, g
    for c in range(len(COLOURS)):
        b.v.weight[c, COL(c)] = b.o.weight[WANT(c), c] = 1

    # Selection: slot asking for colour c -> noun token of colour c.
    for c in range(len(COLOURS)):
        m.q.weight[c, WANT(c)], m.k.weight[c, COL(c)] = 1000, 1
    m.q.weight[20, SLOT1] = m.q.weight[20, SLOT2] = 1000
    m.k.weight[20, NOUN] = 1

    # Router logits, all divided by T: one comparison word outweighs any count words ("number of A greater than ...").
    m.head.weight[0, M_COUNT], m.head.weight[0, M_ONE] = 1, 1
    if len(m.head.weight) > 1:
        m.head.weight[1, M_COMPARE] = POSITION_BOUND
    return m


POSITION_BOUND = 128.                                 # more than the number of count words a question can hold


@torch.no_grad()
def write_comparer(m):
    for p in m.parameters():
        p.zero_()
    dh = 4
    S, X, Y, SIZE, R2 = range(5)                      # S = better of the two scores
    BIGGER, BEST = (lambda o: 5 + o), (lambda h: 12 + h)              # 5-11, 12-21 (20, 21: best score of slot 1, 2)
    BAD, START, MEAN, UNIT, S1, S2, SECOND, VOTE = range(22, 30)
    for d, i in ((S1, 0), (S2, 1), (S, 1), (X, 2), (Y, 3)):
        m.embed.weight[d, i] = 1
    m.embed.weight[SIZE, 4] = m.embed.weight[SIZE, 5] = .5
    m.start[START] = 1
    m.start[[S, S1, S2]] = -1e3

    # Block 1 (attention zero). MLP: squares and size octaves as in the counter, S = max(S1, S2), SECOND = S2 >= S1.
    b, n = m.blocks[0], 0
    for d in (X, Y):
        for k in range(KNOTS):
            b.fc1.weight[n, d], b.fc1.bias[n] = 1, -k / KNOTS
            b.fc2.weight[R2, n] = (1 if k == 0 else 2) / KNOTS
            n += 1
    for o in range(7):
        for j in (0, 1):
            b.fc1.weight[n, SIZE], b.fc1.bias[n] = STEP, -STEP * EDGES[o] - j
            b.fc2.weight[BIGGER(o), n] = 1 - 2 * j
            n += 1
    b.fc1.weight[n, S1], b.fc1.weight[n, S2], b.fc2.weight[S, n] = 1, -1, 1
    for j in (0, 1):
        b.fc1.weight[n + 1 + j, S1], b.fc1.weight[n + 1 + j, S2], b.fc1.bias[n + 1 + j] = -STEP, STEP, 1 - j
        b.fc2.weight[SECOND, n + 1 + j] = 1 - 2 * j

    # Block 2 attention: strongest rival per octave (the counter's formula, on S), and the best score of each slot.
    b, g = m.blocks[1], SHARP * math.sqrt(dh)
    for h in range(10):
        o, source = h * dh, S if h < 8 else (S1, S2)[h - 8]
        b.q.bias[o] = 1
        b.k.weight[o, source] = g
        if h < 8:
            w2 = (WIDTH * EDGES[h]) ** 2
            b.k.weight[o, R2] = -g / w2
            for a, d in ((1, X), (2, Y)):
                b.q.weight[o + a, d], b.k.weight[o + a, d] = 1, 2 * g / w2
        b.v.weight[o, source] = b.o.weight[BEST(h), o] = 1

    # Block 2 MLP: BAD += 1 for each failed condition.
    n, off = 0, 1e9
    def step(terms, bias):
        nonlocal n
        for j in (0, 1):
            for d, v in terms:
                b.fc1.weight[n, d] += v
            b.fc1.bias[n], b.fc2.weight[BAD, n] = bias - j, 1 - 2 * j
            n += 1
    for h in range(8):
        terms, bias = [(BEST(h), STEP), (S, -STEP)], 0.
        if h > 0:
            terms, bias = terms + [(BIGGER(h - 1), off)], bias - off
        if h < 7:
            terms = terms + [(BIGGER(h), -off)]
        step(terms, bias)
    step([(S, -STEP)], STEP * FLOOR)
    step([(BEST(8), STEP), (S, -STEP), (SECOND, -off)], -STEP * MARGIN)            # slot 1 patches: against slot 1's best
    step([(BEST(9), STEP), (S, -STEP), (SECOND, off)], -STEP * MARGIN - off)       # slot 2 patches: against slot 2's best

    # Block 3 (attention zero). MLP: VOTE = +1 for a kept slot-1 patch, -1 for a kept slot-2 patch.
    b = m.blocks[2]
    for n, sign in ((0, -1), (1, 1)):
        b.fc1.weight[n, BAD], b.fc1.weight[n, SECOND], b.fc1.bias[n] = -1, sign, (1 if sign < 0 else 0)
        b.fc2.weight[VOTE, n] = -sign

    # Block 4 attention: average -> (kept 1 - kept 2) / T and 1 / T. Yes if the difference is above 1/2; a tie is No.
    b = m.blocks[3]
    b.v.weight[0, VOTE] = b.o.weight[MEAN, 0] = b.v.weight[1, START] = b.o.weight[UNIT, 1] = 1
    m.head.weight[1, MEAN], m.head.weight[0, UNIT] = 1, .5
    return m


def build(E, ids, experts=2):
    m = ProgrammedExperts(experts)
    write_router(m.router, E, ids)
    m.experts[0].load_state_dict(torch.load(COUNTER / "weights.pt"))
    if experts > 1:
        write_comparer(m.experts[1])
    return m


if __name__ == "__main__":
    from language import frozen_tokens
    _, E, ids = frozen_tokens()
    model = build(E, ids)
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("experts.0")}, HERE / "weights.pt")
    for name, part in (("router", model.router), ("counting expert (unchanged)", model.experts[0]), ("comparison expert", model.experts[1])):
        print(f"{name:28s} {sum(p.numel() for p in part.parameters()):>10,} parameters "
              f"{sum(int((p != 0).sum()) for p in part.parameters()):>8,} nonzero")
