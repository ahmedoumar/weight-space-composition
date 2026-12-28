"""Set every weight of the counter by formula. No gradients, no fitting. The only numbers taken from data are the three
settings FLOOR, MARGIN and WIDTH, picked by choose_settings.py on 800 COCO train photos.

A patch counts as an object if its match score s is above FLOOR, within MARGIN of the best score in the photo, and no
patch j has  s_j - s > |centre_j - centre|^2 / (WIDTH m)^2,  with m the patch's box size rounded up to a power of 2."""
import math
from pathlib import Path

import torch

from model import Counter

WIDTH, FLOOR, MARGIN = 0.4, -4.0, 0.75
EDGES = [2. ** -k for k in range(7, -1, -1)]      # box-size octaves: up to 1/128, 1/64, ..., 1; one attention head each
KNOTS = 512                                       # pieces of the piecewise-linear x^2
SHARP = 1e5                                       # attention sharpness per unit of score
STEP = 1e5                                        # steepness of 0/1 decisions

# Residual stream (36 dims)
S, X, Y, SIZE, R2 = range(5)                      # score, box centre, (width + height) / 2, x^2 + y^2
BIGGER = lambda o: 5 + o                          # 5-11: 1 if SIZE > EDGES[o]
BEST = lambda h: 12 + h                           # 12-19: score of the strongest rival found by octave head h; 20: photo max
BAD, KEEP, START, MEAN, UNIT = 21, 22, 23, 24, 25


@torch.no_grad()
def write(m):
    for p in m.parameters():
        p.zero_()
    dh = 4
    m.embed.weight[S, 0] = m.embed.weight[X, 1] = m.embed.weight[Y, 2] = 1
    m.embed.weight[SIZE, 3] = m.embed.weight[SIZE, 4] = .5
    m.start[START], m.start[S] = 1, -1e3          # the start token has a hopeless score, so it never rivals a patch

    # Block 1 (attention zero). MLP: x^2 and y^2 as piecewise-linear functions, and the size octave as 0/1 flags.
    b, n = m.blocks[0], 0
    for d in (X, Y):
        for k in range(KNOTS):                    # slope of x^2 between knots k/K and (k+1)/K is (2k + 1) / K
            b.fc1.weight[n, d], b.fc1.bias[n] = 1, -k / KNOTS
            b.fc2.weight[R2, n] = (1 if k == 0 else 2) / KNOTS
            n += 1
    for o in range(7):
        for j in (0, 1):
            b.fc1.weight[n, SIZE], b.fc1.bias[n] = STEP, -STEP * EDGES[o] - j
            b.fc2.weight[BIGGER(o), n] = 1 - 2 * j
            n += 1

    # Block 2 attention. Head h looks for the strongest rival at the distance scale of octave h:
    #     s_j - |c_j - c_i|^2 / w^2 = [s_j - R2_j / w^2] + 2 c_i . c_j / w^2 - const_i,   w = WIDTH * EDGES[h]
    # and copies its score. Head 8 copies the best score of the whole photo.
    b, g = m.blocks[1], SHARP * math.sqrt(dh)
    for h in range(9):
        o = h * dh
        b.q.bias[o] = 1
        b.k.weight[o, S] = g
        if h < 8:
            w2 = (WIDTH * EDGES[h]) ** 2
            b.k.weight[o, R2] = -g / w2
            for a, d in ((1, X), (2, Y)):
                b.q.weight[o + a, d], b.k.weight[o + a, d] = 1, 2 * g / w2
        b.v.weight[o, S] = b.o.weight[BEST(h), o] = 1

    # Block 2 MLP: BAD += 1 for each failed condition. Each is a step made of two ReLUs.
    n, off = 0, 1e9
    def step(terms, bias):
        nonlocal n
        for j in (0, 1):
            for d, v in terms:
                b.fc1.weight[n, d] += v
            b.fc1.bias[n], b.fc2.weight[BAD, n] = bias - j, 1 - 2 * j
            n += 1
    for h in range(8):                            # a rival beats me, and h is my octave (else pushed far below 0)
        terms, bias = [(BEST(h), STEP), (S, -STEP)], 0.
        if h > 0:
            terms, bias = terms + [(BIGGER(h - 1), off)], bias - off
        if h < 7:
            terms = terms + [(BIGGER(h), -off)]
        step(terms, bias)
    step([(S, -STEP)], STEP * FLOOR)              # score below FLOOR
    step([(BEST(8), STEP), (S, -STEP)], -STEP * MARGIN)

    # Block 3 (attention zero). MLP: KEEP = 1 if nothing failed. The start token always fails (score -1000).
    b = m.blocks[2]
    b.fc1.weight[0, BAD], b.fc1.bias[0], b.fc2.weight[KEEP, 0] = -1, 1, 1

    # Block 4 attention: plain average over all T tokens -> count / T and 1 / T.
    # Head: logit_n = 2 n count/T - n^2 / T, largest at n = count.
    b = m.blocks[3]
    b.v.weight[0, KEEP] = b.o.weight[MEAN, 0] = b.v.weight[1, START] = b.o.weight[UNIT, 1] = 1
    n = torch.arange(m.head.out_features, dtype=torch.float64)
    m.head.weight[:, MEAN], m.head.weight[:, UNIT] = 2 * n, -n ** 2
    return m


if __name__ == "__main__":
    model = write(Counter())
    torch.save(model.state_dict(), Path(__file__).with_name("weights.pt"))
    print(f"weights.pt: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{sum(int((p != 0).sum()) for p in model.parameters()):,} nonzero")
