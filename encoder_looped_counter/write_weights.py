"""Every weight of the looped counter by formula. No gradients. The four settings come from results_search.json.

State of a patch: OPEN (candidate, undecided), KEPT, or neither (dropped). One loop, for every open patch:
    beaten by no open or kept patch -> KEPT        beaten by a kept patch -> dropped        else it stays open
The loop ends when nothing is open. KEPT patches are the count."""
import json
from pathlib import Path

import torch

from model import LoopedCounter

EDGES, KNOTS, SHARP, STEP, OFF, FAR = [2. ** -k for k in range(7, -1, -1)], 512, 1e5, 1e5, 1e9, 1e3
S, X, Y, SIZE, R2 = range(5)                     # score, box centre, (width + height) / 2, x^2 + y^2
BIGGER = lambda o: 5 + o                         # 5-11   1 if SIZE > EDGES[o]
TOP, BAD, OPEN, KEPT, START, MEAN, UNIT = range(12, 19)
RIVAL = lambda group, h: 20 + 8 * group + h      # 20-27  score of the strongest open or kept rival; 28-35  of the strongest kept one


@torch.no_grad()
def write(m, WIDTH, SLOPE, SHIFT, FLOOR):
    for p in m.parameters():
        p.zero_()
    m.embed.weight[S, 0] = m.embed.weight[X, 1] = m.embed.weight[Y, 2] = 1
    m.embed.weight[SIZE, 3] = m.embed.weight[SIZE, 4] = .5
    m.start[START], m.start[S] = 1, -FAR
    g = SHARP * 2                                # 2 = sqrt(head dim)

    # Setup 1 (attention zero). MLP: x^2 + y^2, piecewise linear, and the size octave as 0/1 flags.
    b, n = m.setup[0], 0
    for d in (X, Y):
        for k in range(KNOTS):
            b.fc1.weight[n, d], b.fc1.bias[n] = 1, -k / KNOTS
            b.fc2.weight[R2, n] = (1 if k == 0 else 2) / KNOTS
            n += 1
    for o in range(7):
        for j in (0, 1):
            b.fc1.weight[n, SIZE], b.fc1.bias[n], b.fc2.weight[BIGGER(o), n] = STEP, -STEP * EDGES[o] - j, 1 - 2 * j
            n += 1

    # Setup 2. Attention: best score of the photo. MLP: BAD += 1 for each missed cutoff.   Setup 3: OPEN = 1 - BAD, if > 0.
    b = m.setup[1]
    b.q.bias[0], b.k.weight[0, S], b.v.weight[0, S], b.o.weight[TOP, 0] = 1, g, 1, 1
    for j in (0, 1):
        b.fc1.weight[j, S], b.fc1.bias[j], b.fc2.weight[BAD, j] = -STEP, STEP * FLOOR - j, 1 - 2 * j
        b.fc1.weight[2 + j, S], b.fc1.weight[2 + j, TOP] = -STEP, STEP * SLOPE
        b.fc1.bias[2 + j], b.fc2.weight[BAD, 2 + j] = STEP * SHIFT - j, 1 - 2 * j
    b = m.setup[2]
    b.fc1.weight[0, BAD], b.fc1.bias[0], b.fc2.weight[OPEN, 0] = -1, 1, 1

    # Loop attention. Patch i looks for the j with the largest  s_j - |c_j - c_i|^2 / w^2,  w = WIDTH * octave h; |c_i|^2 is the
    # same for all j and left out. Heads 0-7: j open or kept (i itself is one of them, with s_i). Heads 8-15: j kept; here the
    # start token stands in for i itself (its score is set to s_i), and wins if no kept patch beats i.
    b, n = m.loop, 0
    for group in (0, 1):
        for h in range(8):
            o, w2 = 4 * (8 * group + h), (WIDTH * EDGES[h]) ** 2
            b.q.bias[o], b.k.weight[o, S], b.k.weight[o, R2], b.k.bias[o] = 1, g, -g / w2, -g * FAR
            for d in (OPEN, KEPT)[group:]:
                b.k.weight[o, d] = g * FAR
            for a, d in ((1, X), (2, Y)):
                b.q.weight[o + a, d], b.k.weight[o + a, d] = 1, 2 * g / w2
            if group:
                b.k.weight[o, START] = 2 * g * FAR                 # cancels its score of -FAR and the penalty
                b.q.weight[o + 3, S], b.q.weight[o + 3, R2], b.k.weight[o + 3, START] = 1, 1 / w2, g
            b.v.weight[o, S] = b.o.weight[RIVAL(group, h), o] = 1
            # MLP: BEATEN = 1 if i is open, h is its octave and the rival's score is higher.
            for j in (0, 1):
                f = b.fc1.weight[n]
                f[RIVAL(group, h)], f[S], f[OPEN], b.fc1.bias[n] = STEP, -STEP, OFF, -OFF - j
                if h > 0:
                    f[BIGGER(h - 1)] = OFF
                    b.fc1.bias[n] -= OFF
                if h < 7:
                    f[BIGGER(h)] = -OFF
                sign = 1 - 2 * j
                if group == 0:                                     # OPEN <- beaten by anyone;  KEPT += OPEN - beaten by anyone
                    b.fc2.weight[OPEN, n], b.fc2.weight[KEPT, n] = sign, -sign
                else:                                              # minus beaten by a kept patch
                    b.fc2.weight[OPEN, n] = -sign
                n += 1
            for sign in (1, -1):                                   # erase the rival's score for the next loop
                b.fc1.weight[n, RIVAL(group, h)], b.fc2.weight[RIVAL(group, h), n] = sign, -sign
                n += 1
    # The old OPEN (0 or 1) leaves OPEN and enters KEPT; the units above put back what is beaten.
    b.fc1.weight[n, OPEN], b.fc2.weight[OPEN, n], b.fc2.weight[KEPT, n] = 1, -1, 1

    # Readout: averages over T tokens, count / T and 1 / T; logit_n = 2 n count / T - n^2 / T is largest at n = count.
    b = m.readout
    b.v.weight[0, KEPT] = b.o.weight[MEAN, 0] = b.v.weight[1, START] = b.o.weight[UNIT, 1] = 1
    n = torch.arange(m.head.out_features, dtype=torch.float64)
    m.head.weight[:, MEAN], m.head.weight[:, UNIT] = 2 * n, -n ** 2
    return m


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    m = write(LoopedCounter(), **json.loads((here / "results_search.json").read_text())["looped"]["settings"])
    torch.save(m.state_dict(), here / "weights.pt")
    print(f"weights.pt: {sum(p.numel() for p in m.parameters()):,} parameters, {sum(int((p != 0).sum()) for p in m.parameters()):,} nonzero")
