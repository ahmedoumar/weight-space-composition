#!/usr/bin/env python3
"""Stage 2 - forward passes on TRAIN and VAL images (Clean and Load) for the unedited model.

Per domain x split: teacher-forced captures (wsp.teacher_forced, with per-head/per-MLP writes and layer-27 MLP
inputs) to cache/tf_<domain>_<split>.npz, and greedy answers to cache/greedy_<domain>_<split>.csv.
Sanity check: decoder input + all head writes + all MLP writes must reconstruct the pre-norm residual.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import wsp  # noqa: E402

model, processor = wsp.load_model()
Wo = torch.stack([l.self_attn.o_proj.weight.float() for l in wsp.decoder(model).layers]).cpu()   # [L, 1024, 2048]
for split in ["train", "val"]:
    for domain in ["clean", "load"]:
        out = wsp.CACHE / f"tf_{domain}_{split}.npz"
        if out.exists():
            print("skip", out)
            continue
        exs = wsp.examples(domain, split)
        recs, summ = wsp.greedy_eval(model, processor, exs, batch_size=8)
        wsp.write_csv(wsp.CACHE / f"greedy_{domain}_{split}.csv", recs)
        tf = wsp.teacher_forced(model, processor, exs, batch_size=16, components=True, mlp_in_layer=27)
        # reconstruction check on the first 64 images, step 0
        h = torch.tensor(tf["heads"][:64, 0]).float()                      # [64, L, 2048]
        attn = torch.einsum("lwd,nld->nw", Wo, h)
        recon = torch.tensor(tf["comp"][:64, 0]).float().sum(1) + attn
        err = float((recon - torch.tensor(tf["resid"][:64, 0])).norm() / torch.tensor(tf["resid"][:64, 0]).norm())
        print(f"{domain}/{split}: greedy acc {summ['accuracy']:.3f}  reconstruction rel. error {err:.4f}", flush=True)
        assert err < 0.02, err
        meta = wsp.metadata(domain)
        np.savez(out, **tf, ids=np.array([e.sample_id for e in exs]),
                 t=np.array([e.target_count for e in exs]),
                 k=np.array([meta[e.sample_id]["distractor_count"] for e in exs]),
                 colour=np.array([meta[e.sample_id]["target_color"] for e in exs]))
