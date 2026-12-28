#!/usr/bin/env python3
"""Edit: re-space the digit readout along the model's own number line (lm_head rows only, no fitting).

Reasoning. At step 0 the final digit logits form a bump whose peak q lags the true count t (compressed tuning).
lm_head row v is replaced by the model's own row interpolated at position p(v):
    e'_v = (1 - lam) e_floor(p) + lam e_ceil(p),   lam = p - floor(p)
so digit v now wins where the ORIGINAL bump peaks at p(v). p is the identity for v <= 2 and piecewise-linear through
anchors (t, mean peak position) read off the budget images (RULES.md R3). Above the last anchor p continues with
slope 1 (no extrapolated compression). <end> and digit rows 0-2 are untouched; interpolated logits never exceed the
largest original digit logit, so decisions where <end> wins are unchanged by construction.

usage: remap.py <tag> <stage> [<stage> ...]     e.g.  remap.py E10 s1
       remap.py check <tag> <unseen stage> ...  score a frozen edit on images it was not built from
Writes edits/remap_<tag>.safetensors (+ .json) and prints the exact offline effect on the budget images.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from lens import ANSWER, HERE, LAB, f, load  # noqa: E402

W = f.get_tensor("language_model.lm_head.weight")            # [V, 1024] bf16, the full readout
ROWS = W[ANSWER].float()                                     # raw answer rows (index 0 = <end>, 1+d = digit d)


def peak_position(logits11):
    """Sub-digit peak of the digit bump: parabola through the top digit among 2..9 and its two neighbours."""
    d = logits11[1:]                                         # digits 0..9
    j = int(np.argmax(d[2:])) + 2
    if j == 9:
        return 9.0
    a, b, c = d[j - 1], d[j], d[j + 1]
    den = a - 2 * b + c
    return float(j + (0.5 * (a - c) / den if den < 0 else 0.0))


def anchors(z):
    """Mean step-0 peak position per observed count 2..9 on CLEAN budget images, made non-decreasing.

    Clean only: Load bumps are flat (low peak contrast), so their peak positions are unreliable measurements of the
    number line. (Decided on the stage-1 budget: pooled anchors fixed nothing there, R4.)"""
    t = z["t"]
    obs = {}
    for i in range(len(t)):
        if 2 <= t[i] <= 9 and z["domain"][i] == "clean":
            obs.setdefault(int(t[i]), []).append(peak_position(z["logits"][i, 0]))
    pts = sorted((k, float(np.mean(v)), len(v)) for k, v in obs.items())
    out, run, prev_k = [], -1.0, None
    for k, q, n in pts:
        # E10/E25 used a plain running max, which creates plateaus (two digits with identical rows, so the higher one
        # can never win). From E50 on, each anchor must rise by at least MIN_STEP per count.
        floor = run if prev_k is None or MIN_STEP == 0 else run + MIN_STEP * (k - prev_k)
        run = max(floor, q); prev_k = k
        out.append((k, run, n))
    return out


MIN_STEP = 0.0


def p_of(anc):
    xs = [2.0] + [a[0] for a in anc]
    ys = [2.0] + [a[1] for a in anc]
    p = {}
    for v in range(10):
        if v <= 2:
            p[v] = float(v)
        elif v <= xs[-1]:
            p[v] = float(np.interp(v, xs, ys))
        else:
            p[v] = ys[-1] + (v - xs[-1])
        p[v] = min(p[v], 9.0)
    return p


def new_rows(p):
    R = ROWS.clone()
    for v in range(3, 10):
        lo = int(np.floor(p[v])); hi = min(lo + 1, 9); lam = p[v] - lo
        R[1 + v] = (1 - lam) * ROWS[1 + lo] + lam * ROWS[1 + hi]
    return R


def offline(z, R):
    """Exact effect on captured budget passes: full-vocabulary argmax at every step with the edited answer rows."""
    fin = torch.tensor(z["final"]).to(torch.bfloat16)                          # [n,3,1024]
    full = (fin.float() @ W.float().T)                                           # [n,3,V]
    base_ok = full.argmax(-1)
    edit = full.clone()
    edit[..., ANSWER] = fin.float() @ R.to(torch.bfloat16).float().T
    tgt = torch.tensor(z["target"]); valid = torch.tensor(z["valid"])
    tok = torch.tensor(ANSWER)[tgt.clamp(min=0)]
    ok0 = ((base_ok == tok) | ~valid).all(1); ok1 = ((edit.argmax(-1) == tok) | ~valid).all(1)
    return ok0.numpy(), ok1.numpy(), base_ok, edit.argmax(-1)


def check(tag, stages):
    """Score a frozen edit on budget images it was not built from."""
    from safetensors.torch import load_file
    R = load_file(str(HERE / "edits" / f"remap_{tag}.safetensors"))["answer_rows"].float()
    z = load(stages)
    ok0, ok1, _, _ = offline(z, R)
    print(f"frozen {tag} on unseen {'+'.join(stages)} ({len(ok0)} images): unedited {ok0.mean():.2f} -> edited {ok1.mean():.2f}")
    for i in np.argsort(z["t"]):
        if ok0[i] != ok1[i]:
            print(f"   t={z['t'][i]:2d} {z['domain'][i]:5s}: {'fixed' if ok1[i] else 'BROKEN'}")
    return ok0, ok1


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3:]); sys.exit()
    tag, stages = sys.argv[1], sys.argv[2:]
    MIN_STEP = 0.3 if tag == "E50" else 0.0
    z = load(stages)
    anc = anchors(z)
    p = p_of(anc)
    R = new_rows(p)
    ok0, ok1, _, _ = offline(z, R)
    print("anchors (t, peak, n):", [(a, round(b, 2), n) for a, b, n in anc])
    print("p(v):", {v: round(x, 2) for v, x in p.items()})
    print(f"budget images ({len(ok0)}): unedited {ok0.mean():.2f} -> edited {ok1.mean():.2f}")
    for i in np.argsort(z["t"]):
        if ok0[i] != ok1[i]:
            print(f"   t={z['t'][i]:2d} {z['domain'][i]:5s}: {'fixed' if ok1[i] else 'BROKEN'}")
    out = HERE / "edits" / f"remap_{tag}.safetensors"
    save_file({"answer_rows": R.to(torch.bfloat16).contiguous()}, str(out))
    json.dump(dict(tag=tag, stages=stages, min_step=MIN_STEP, n_forward_passes=len(ok0), anchors=anc, p=p,
                   scalars_from_observation=[f"peak position at t={a}" for a, _, _ in anc],
                   rows_changed=[str(v) for v in range(3, 10)], n_weights_changed=7 * 1024,
                   budget_offline=dict(unedited=float(ok0.mean()), edited=float(ok1.mean()))),
              open(out.with_suffix(".json"), "w"), indent=1)
    print("saved", out.name)
