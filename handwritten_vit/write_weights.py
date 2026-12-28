"""Set every weight of the ViT by formula. No data, no loss, no gradients. Writes weights.pt.

Algorithm: sample each colour's mask on a 4-px lattice, then use the Euler characteristic of a lattice shape,
    objects = (points on) - (left-right pairs on) - (up-down pairs on) + (2x2 blocks fully on),
which holds for any set of separate, hole-free objects, whatever their size, position or shape.
"""
import math
from pathlib import Path

import torch

from model import Config, ViT

COLOURS = ("red", "blue", "black")
STEP, OFFSET, S = 4, 1, 4        # lattice spacing (px), first sampled pixel in a patch, samples per patch side

# Residual stream: who lives in which of the 88 dimensions (dim 87 is unused)
PTS = lambda c, i, j: c * 16 + i * S + j  # 0-47   mask of colour c at lattice point (i, j) of this patch
LEFT = lambda c, i: 48 + c * S + i        # 48-59  rightmost lattice column of the patch to the left
UP = lambda c, j: 60 + c * S + j          # 60-71  bottom lattice row of the patch above
DIAG = lambda c: 72 + c                   # 72-74  bottom-right lattice point of the patch above-left
POS = 75                                  # 75-78  cos/sin of the patch row, cos/sin of the patch column
CNT = lambda c: 79 + c                    # 79-81  objects of colour c (per patch, then summed on the question token)
ASK = lambda c: 82 + c                    # 82-84  one-hot asked colour (question token only)
ISQ = 85                                  # 1 on the question token
ANS = 86                                  # the answer

ANGLE = 2 * math.pi / 24   # one patch step on the position circle; 24 > 20 patches, so the edges never wrap round
SHARP = 2000.0             # attention sharpness
STEEP = 10.0               # slope of the 0/1 snap
GATE = 1000.0              # suppresses colours that were not asked about


@torch.no_grad()
def write(model: ViT) -> ViT:
    c = model.config
    for p in model.parameters():
        p.zero_()

    # --- Patch embedding: read the colour masks at 16 pixels. Exact on pure white/red/blue/black pixels:
    #     red = R - G,  blue = B - G,  black = 1 - R + G - B
    rgb = {0: (1, -1, 0), 1: (0, -1, 1), 2: (-1, 1, -1)}
    for col, w in rgb.items():
        for i in range(S):
            for j in range(S):
                y, x = OFFSET + STEP * i, OFFSET + STEP * j
                model.patch.weight[PTS(col, i, j), :, y, x] = torch.tensor(w, dtype=torch.float)
                model.patch.bias[PTS(col, i, j)] = float(col == 2)

    # --- Question embedding and positions
    for col in range(c.questions):
        model.question.weight[col, ASK(col)] = 1
    model.pos[0, ISQ] = 1
    for r in range(c.side):
        for k in range(c.side):
            a, b = r * ANGLE, k * ANGLE
            model.pos[1 + r * c.side + k, POS:POS + 4] = torch.tensor(
                [math.cos(a), math.sin(a), math.cos(b), math.sin(b)])

    # --- Block 0 (its attention stays zero): the MLP snaps every sampled value x to 0 or 1, so that pixel noise does
    #     not add up over the image. It adds clip(STEEP (x - 1/2) + 1/2, 0, 1) - x, using x = relu(x + 1) - 1 (x >= -1).
    mlp = model.blocks[0]
    for d in range(3 * S * S):
        for k, (gain, bias, out) in enumerate([(STEEP, (1 - STEEP) / 2, 1), (STEEP, (-1 - STEEP) / 2, -1), (1, 1, -1)]):
            mlp.fc1.weight[3 * d + k, d], mlp.fc1.bias[3 * d + k] = gain, bias
            mlp.fc2.weight[d, 3 * d + k] = out
        mlp.fc2.bias[d] = 1

    # --- Block 1 attention: heads 0/1/2 look exactly one patch left / up / up-left.
    #     score = SHARP * (cos(row error) + cos(column error)): 2 for the wanted patch, <= 1 + cos(ANGLE) for others.
    #     The question token scores halfway between. It wins only when the wanted patch is outside the image, and
    #     its mask values are 0, so it acts as white padding.
    attn, dh = model.blocks[1].attn, c.dim // c.heads
    null = (3 + math.cos(ANGLE)) / 2
    for h, (dr, dc) in enumerate([(0, 1), (1, 0), (1, 1)]):
        at = h * dh
        for axis, d in enumerate((dr, dc)):      # query = own position rotated back by d steps
            co, si, p = math.cos(d * ANGLE), math.sin(d * ANGLE), 2 * axis
            attn.q.weight[at + p, POS + p], attn.q.weight[at + p, POS + p + 1] = co, si
            attn.q.weight[at + p + 1, POS + p], attn.q.weight[at + p + 1, POS + p + 1] = -si, co
            for m in (p, p + 1):
                attn.k.weight[at + m, POS + m] = SHARP * math.sqrt(dh)
        attn.q.bias[at + 4] = 1
        attn.k.weight[at + 4, ISQ] = SHARP * math.sqrt(dh) * null
    moves = [(0, PTS(col, i, S - 1), LEFT(col, i)) for col in range(3) for i in range(S)]
    moves += [(1, PTS(col, S - 1, j), UP(col, j)) for col in range(3) for j in range(S)]
    moves += [(2, PTS(col, S - 1, S - 1), DIAG(col)) for col in range(3)]
    slot = [0, 0, 0]
    for h, src, dst in moves:
        attn.v.weight[h * dh + slot[h], src] = 1
        attn.o.weight[dst, h * dh + slot[h]] = 1
        slot[h] += 1

    # --- Block 1 MLP: one AND neuron per pair / block, relu(sum - (n - 1)), added to the patch's object count.
    def at(col, i, j):                           # residual dim of lattice point (i, j), i or j = -1: neighbour patch
        if i < 0 and j < 0:
            return DIAG(col)
        return UP(col, j) if i < 0 else LEFT(col, i) if j < 0 else PTS(col, i, j)

    mlp, n = model.blocks[1], 0
    for col in range(3):
        for i in range(S):
            for j in range(S):
                here, left, up, diag = at(col, i, j), at(col, i, j - 1), at(col, i - 1, j), at(col, i - 1, j - 1)
                for inputs, sign in (((here, left), -1), ((here, up), -1), ((here, left, up, diag), +1)):
                    for d in inputs:
                        mlp.fc1.weight[n, d] = 1
                    mlp.fc1.bias[n] = 1 - len(inputs)
                    mlp.fc2.weight[CNT(col), n] = sign
                    n += 1
    assert n == c.hidden

    # --- Block 2 attention: head 0 has q = k = 0, so it averages all tokens; times the token count = a sum.
    attn = model.blocks[2].attn
    for col in range(3):
        attn.v.weight[col, CNT(col)] = 1         # -pairs + blocks
        for i in range(S):
            for j in range(S):
                attn.v.weight[col, PTS(col, i, j)] = 1   # + points
        attn.o.weight[CNT(col), col] = c.tokens

    # --- Block 2 MLP: keep only the asked colour's count.
    mlp = model.blocks[2]
    for col in range(3):
        mlp.fc1.weight[col, CNT(col)] = 1
        mlp.fc1.weight[col, ASK(col)] = GATE
        mlp.fc1.bias[col] = -GATE
        mlp.fc2.weight[ANS, col] = 1

    # --- Head: logit_n = 2 n x - n^2 = x^2 - (x - n)^2, so the argmax is the integer nearest to x.
    n = torch.arange(c.classes, dtype=torch.float)
    model.head.weight[:, ANS] = 2 * n
    model.head.bias[:] = -n ** 2
    return model


if __name__ == "__main__":
    model = write(ViT())
    out = Path(__file__).with_name("weights.pt")
    torch.save(model.state_dict(), out)
    total = sum(p.numel() for p in model.parameters())
    print(f"{out.name}: {total:,} parameters, {sum(int((p != 0).sum()) for p in model.parameters()):,} nonzero")
