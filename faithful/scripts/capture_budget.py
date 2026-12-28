#!/usr/bin/env python3
"""The forward-pass budget: 50 random TRAIN images (Clean + Load pooled), split into reveal stages.

Stage files (RULES.md R5; later stages are not read until the earlier edit is frozen):
  cache/budget_s1.npz  images 1-10
  cache/budget_s2.npz  images 11-25
  cache/budget_s3.npz  images 26-50
Each image is ONE teacher-forced forward pass. Captured: final-norm state, pre-norm residual, answer logits, every
head's and MLP's write, and layer 27's MLP input and hidden activations, at each answer step.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import wsp  # noqa: E402

CACHE = HERE / "cache"
STAGES = {"s1": (0, 10), "s2": (10, 25), "s3": (25, 50)}

pool = [("clean", e) for e in wsp.examples("clean", "train")] + [("load", e) for e in wsp.examples("load", "train")]
order = np.random.default_rng(20261105).permutation(len(pool))[:50]
chosen = [pool[i] for i in order]
meta = {d: wsp.metadata(d) for d in ("clean", "load")}
model, processor = wsp.load_model()
for name, (a, b) in STAGES.items():
    out = CACHE / f"budget_{name}.npz"
    if out.exists():
        print("exists", out)
        continue
    part = chosen[a:b]
    exs = [e for _, e in part]
    tf = wsp.teacher_forced(model, processor, exs, batch_size=8, components=True, mlp_in_layer=27)
    np.savez(out, **tf,
             domain=np.array([d for d, _ in part]),
             ids=np.array([e.sample_id for e in exs]),
             t=np.array([e.target_count for e in exs]),
             k=np.array([meta[d][e.sample_id]["distractor_count"] for d, e in part]))
    print(f"{name}: {len(exs)} forward passes -> {out.name}", flush=True)
