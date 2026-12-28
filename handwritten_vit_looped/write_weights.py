"""Set every weight of the looped ViT by formula. No data, no loss, no gradients. Writes weights.pt.

Algorithm (Levialdi 1972): with r, d, g = the pixels right, below and diagonally below-right of pixel a, repeat
    a <- 1 if (a and (r or d or g)) or (r and d) else 0
Every 8-connected object shrinks to one isolated pixel and then vanishes, without merging or splitting on the way,
even if it has holes or other objects inside them. Counting isolated pixels over all steps counts the objects.
"""
import math
import re
from pathlib import Path

import torch

from model import Config, LoopedViT

COLOURS = {"red": (1, 0, 0), "green": (0, .5, 0), "blue": (0, 0, 1), "black": (0, 0, 0), "white": (1, 1, 1),
           "yellow": (1, 1, 0), "cyan": (0, 1, 1), "magenta": (1, 0, 1), "orange": (1, .5, 0),
           "purple": (.5, 0, .5), "gray": (.5, .5, .5)}
VOCAB = ["<start>", "<other>", *COLOURS]


def tokenize(question):
    words = re.findall(r"[a-z]+", question.lower())
    return [0] + [VOCAB.index(w) if w in COLOURS else 1 for w in words]


P = 8
# Residual stream (320 dims, the last ones unused)
RAW = lambda ch, i, j: ch * 64 + i * P + j    # 0-191    pixel values
MASK = lambda i, j: 192 + i * P + j           # 192-255  1 = this pixel belongs to an object of the asked colour
HALO = 256                                    # 256-291  the ring of 36 pixels around the patch
POS = 292                                     # 292-295  cos/sin of patch row, cos/sin of patch column
WORD = 296                                    # 296-298  RGB named by a colour word
ASK = 299                                     # 299-301  RGB asked about, copied to every token
IS_COLOUR, IS_START, COUNT, MEAN, UNIT = 302, 303, 304, 305, 306

# Neighbour patches: (row step, column step) -> [(pixel read there, position it takes around this patch)]
RING = {}
for dr in (-1, 0, 1):
    for dc in (-1, 0, 1):
        if dr or dc:
            RING[dr, dc] = [((i, j), (i + dr * P, j + dc * P)) for i in range(P) for j in range(P)
                            if -1 <= i + dr * P <= P and -1 <= j + dc * P <= P]
SLOT = {place: HALO + n for n, (_, place) in enumerate(x for cells in RING.values() for x in cells)}
AT = lambda i, j: MASK(i, j) if 0 <= i < P and 0 <= j < P else SLOT[i, j]

ANGLE = 2 * math.pi / 66      # one patch step on the position circle (66 > 64 patches: the edges never wrap round)
SHARP = 12000.0               # attention sharpness: the wanted patch beats every other token by e^27
TOLERANCE = 0.25              # a pixel matches if |R-r| + |G-g| + |B-b| < TOLERANCE
STEEP = 2000.                 # the ramp is 0.25 +- 0.00025; distances of 8-bit pixels are multiples of 1/510 and never
                              # come closer to 0.25 than 0.00098, so every mask value is exactly 0 or 1


@torch.no_grad()
def write(model):
    c = model.config
    for p in model.parameters():
        p.zero_()
    dh = c.dim // c.heads

    # --- Embeddings. Words get pixel value -1 ("no pixel"), so they never match a colour.
    for ch in range(3):
        for i in range(P):
            for j in range(P):
                model.patch.weight[RAW(ch, i, j), ch, i, j] = 1
    model.word.weight[:, :192] = -1
    model.word.weight[0, IS_START] = 1
    for name, rgb in COLOURS.items():
        model.word.weight[VOCAB.index(name), WORD:WORD + 3] = torch.tensor(rgb, dtype=torch.float)
        model.word.weight[VOCAB.index(name), IS_COLOUR] = 1
    a = torch.arange(c.max_side) * ANGLE
    model.pos[POS], model.pos[POS + 1] = a.cos()[:, None], a.sin()[:, None]
    model.pos[POS + 2], model.pos[POS + 3] = a.cos()[None], a.sin()[None]

    # --- Setup 1: attention copies the asked RGB from the colour word to every token;
    #     the MLP computes the colour distance of each pixel, |x - y| = relu(x - y) + relu(y - x), summed over RGB.
    b = model.setup[0]
    b.q.bias[0], b.k.weight[0, IS_COLOUR] = 1, 40 * math.sqrt(dh)
    for ch in range(3):
        b.v.weight[ch, WORD + ch] = b.o.weight[ASK + ch, ch] = 1
    n = 0
    for ch in range(3):
        for i in range(P):
            for j in range(P):
                for sign in (1, -1):
                    b.fc1.weight[n, RAW(ch, i, j)], b.fc1.weight[n, ASK + ch] = sign, -sign
                    b.fc2.weight[MASK(i, j), n] = 1
                    n += 1

    # --- Setup 2 (attention zero): replace distance D by the mask clip(STEEP (TOLERANCE - D) + 1/2, 0, 1).
    b = model.setup[1]
    for n in range(64):
        m, mid = 192 + n, STEEP * TOLERANCE
        for k, (gain, bias, out) in enumerate([(-STEEP, mid + .5, 1), (-STEEP, mid - .5, -1), (1, 0, -1)]):
            b.fc1.weight[3 * n + k, m], b.fc1.bias[3 * n + k], b.fc2.weight[m, 3 * n + k] = gain, bias, out

    # --- Loop attention: 8 heads, each fetches the touching pixels of one neighbour patch.
    #     score = SHARP (cos(row error) + cos(column error)). <start> scores halfway between the wanted patch and the
    #     runner-up, so it wins only beyond the image edge, where its zero mask acts as empty space.
    b, null = model.loop, (3 + math.cos(ANGLE)) / 2
    for h, ((dr, dc), cells) in enumerate(RING.items()):
        o = h * dh
        for axis, d in enumerate((dr, dc)):          # query = own position rotated by d steps
            co, si, p = math.cos(d * ANGLE), math.sin(d * ANGLE), 2 * axis
            b.q.weight[o + p, POS + p], b.q.weight[o + p, POS + p + 1] = co, -si
            b.q.weight[o + p + 1, POS + p], b.q.weight[o + p + 1, POS + p + 1] = si, co
            for m in (p, p + 1):
                b.k.weight[o + m, POS + m] = SHARP * math.sqrt(dh)
        b.q.bias[o + 4], b.k.weight[o + 4, IS_START] = 1, SHARP * math.sqrt(dh) * null
        for s, ((i, j), place) in enumerate(cells):
            b.v.weight[o + s, MASK(i, j)] = b.o.weight[SLOT[place], o + s] = 1

    # --- Loop MLP: the shrinking rule is one threshold, 1.5 a + r + d + 0.5 g >= 2 (sums are multiples of 0.5; the
    #     ramp 1.625..1.875 lies strictly between them, so rounding errors are erased in every loop).
    n = 0
    for i in range(P):
        for j in range(P):
            me = MASK(i, j)
            for bias, out in ((-6.5, 1), (-7.5, -1)):                               # new value
                for w, d in ((1.5, me), (1, AT(i, j + 1)), (1, AT(i + 1, j)), (.5, AT(i + 1, j + 1))):
                    b.fc1.weight[n, d] = 4 * w
                b.fc1.bias[n], b.fc2.weight[me, n] = bias, out
                n += 1
            b.fc1.weight[n, me], b.fc2.weight[me, n] = 1, -1                        # erase the old value
            n += 1
            for di in (-1, 0, 1):                                                   # isolated: a and no neighbour
                for dj in (-1, 0, 1):
                    b.fc1.weight[n, AT(i + di, j + dj)] = 1 if di == dj == 0 else -1
            b.fc2.weight[COUNT, n] = 1
            n += 1
    for d in range(HALO, HALO + 36):                                                # erase the halo for the next loop
        b.fc1.weight[n, d], b.fc2.weight[d, n] = 1, -1
        n += 1

    # --- Readout: uniform attention gives MEAN = count / T and UNIT = 1 / T for T tokens. Then
    #     logit_n = 2 n MEAN - n^2 UNIT = (count^2 - (count - n)^2) / T, largest at n = count for any image size T.
    b = model.readout
    for s, (src, dst) in enumerate(((COUNT, MEAN), (IS_START, UNIT))):
        b.v.weight[s, src] = b.o.weight[dst, s] = 1
    n = torch.arange(c.classes, dtype=torch.float)
    model.head.weight[:, MEAN], model.head.weight[:, UNIT] = 2 * n, -n ** 2
    return model


if __name__ == "__main__":
    model = write(LoopedViT())
    torch.save(model.state_dict(), Path(__file__).with_name("weights.pt"))
    print(f"weights.pt: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{sum(int((p != 0).sum()) for p in model.parameters()):,} nonzero")
