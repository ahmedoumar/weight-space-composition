"""How far does SigLIP 2 alone get? Threshold its best patch map and count connected regions, on the train photos.
The threshold is picked on photos 200-999, the score is for photos 0-199."""
import json

import numpy as np
import torch

from encoder import DEV, GRID, HERE, Encoder, dev_anns, dev_rows, read_all


def regions(m):
    """(N, 32, 32) masks -> number of 8-connected regions each: spread the largest cell index within every region."""
    m = torch.as_tensor(m, device="cuda")
    own = torch.arange(1., GRID * GRID + 1, device="cuda").view(1, GRID, GRID)
    x = own * m
    while True:
        y = torch.nn.functional.max_pool2d(x[:, None], 3, 1, 1)[:, 0] * m
        if torch.equal(x, y):
            return ((x == own) & m).sum((1, 2)).cpu().numpy()
        x = y


if __name__ == "__main__":
    rows, enc = dev_rows(), Encoder()
    names = sorted({x["cat"] for a in dev_anns().values() for x in a["anns"]})
    text, files, maps = enc.text(names), list(dict.fromkeys(r["filename"] for r in rows)), {}
    for s in range(0, len(files), 40):
        d = enc.layers(read_all([DEV / "images" / f for f in files[s:s + 40]]))[1] @ text.T
        maps.update(zip(files[s:s + 40], (d - d.mean(-1, keepdim=True)).cpu().numpy()))
    M = np.stack([maps[r["filename"]][:, names.index(r["target"])] for r in rows]).reshape(-1, GRID, GRID)
    t = np.array([r["t"] for r in rows])
    bal = lambda p, t: ((p == t)[t == 1].mean() + (p == t)[t > 1].mean()) / 2
    best = max(((bal(p[400:], t[400:]), q, rel, p) for rel in (0, 1) for q in np.linspace(0, .98, 50)
                for p in [regions(M > (q * M.max((1, 2), keepdims=True) if rel else np.quantile(M[::20], .5 + q / 1.961)))]),
               key=lambda x: x[0])
    p, t = best[3][:400], t[:400]
    out = dict(threshold=float(best[1]), relative_to_photo_max=bool(best[2]), n=400, accuracy=float((p == t).mean()),
               accuracy_true_2_to_9=float((p == t)[t > 1].mean()), mae=float(abs(p - t).mean()),
               always_1=float((t == 1).mean()))
    (HERE / "results_siglip_count.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)
