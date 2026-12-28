#!/usr/bin/env python3
"""Reference edit, FITTED rather than programmed: refit the 11 answer rows of lm_head (<|im_end|>, 0-9) as a
multinomial logistic readout of the final-norm state, jointly over all answer steps of TRAIN images (no intercept:
lm_head has no bias). Regularisation C chosen on VAL with the exact offline simulator. No gradient descent through
the network; this is a convex fit of 11 x 1024 readout weights to labels, i.e. a linear probe written into lm_head.
Output: edits/fitted_readout.safetensors (rows) + .json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
import wsp  # noqa: E402
from program_circuit import Simulator, accuracy  # noqa: E402

data = {}
for split in ["train", "val"]:
    for d in ["clean", "load"]:
        z = np.load(wsp.CACHE / f"tf_{d}_{split}.npz")
        data[split, d] = {k: z[k] for k in ["mlpin", "mlphid", "resid", "final", "target", "valid", "t"]}
X = np.concatenate([data["train", d]["final"][data["train", d]["valid"]] for d in ["clean", "load"]])
y = np.concatenate([data["train", d]["target"][data["train", d]["valid"]] for d in ["clean", "load"]])
sc = X.std(0) + 1e-3
sim = Simulator()
val = {d: data["val", d] for d in ["clean", "load"]}
train = {d: data["train", d] for d in ["clean", "load"]}
# The fitted logits are on the probe's own scale; to compete with the other ~151k vocabulary tokens the new rows
# keep the mean of the original 11 answer rows (a shared "answer token" offset that does not change their ranking)
# and add beta * the fitted readout. C and beta are chosen on VAL.
from safetensors import safe_open  # noqa: E402
W0 = safe_open(str(wsp.MODEL_DIR / "model.safetensors"), "pt").get_tensor("language_model.lm_head.weight")[
    wsp.ANSWER_TOKENS].float().numpy()
rows, best = [], None
for C in [0.01, 0.03, 0.1, 0.3]:
    lr = LogisticRegression(C=C, max_iter=20000, fit_intercept=False).fit(X / sc, y)
    for beta in [1, 3, 10, 30]:
        W = W0.mean(0, keepdims=True) + beta * lr.coef_ / sc
        a_va, a_tr = accuracy(sim, val, lm_rows=W), accuracy(sim, train, lm_rows=W)
        row = dict(C=C, beta=beta, **{f"train_{k}": v for k, v in a_tr.items()},
                   **{f"val_{k}": v for k, v in a_va.items()}, val_mean=(a_va["clean"] + a_va["load"]) / 2)
        rows.append(row)
        print(row, flush=True)
        if best is None or row["val_mean"] > best[0]["val_mean"]:
            best = (row, W)
wsp.write_csv(wsp.TABLES / "fitted_readout_grid.csv", rows)
save_file({"rows": torch.tensor(best[1]).bfloat16()}, str(wsp.EDITS / "fitted_readout.safetensors"))
json.dump(dict(selected=best[0], token_ids=wsp.ANSWER_TOKENS, n_weights_changed=11 * 1024),
          open(wsp.EDITS / "fitted_readout.json", "w"), indent=1)
