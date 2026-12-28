#!/usr/bin/env python3
"""Stage 3 - write a counting readout into the last MLP of the unedited model (no gradient descent).

The circuit lives in K recycled neurons of layer 27's SwiGLU MLP (the least-used ones on TRAIN images). A neuron
computes silu(g.x) * (u.x) and writes down[:, j] into the residual just before the final norm, so it can only change
the logits at its own position. Three neuron groups, one per answer context:

  A  prompt-final token (step 0): first token of the answer     n<=9 -> "n",  10..19 -> "1",  20 -> "2"
  B  current token "1" at step 1: units digit or end            n=1 -> <end>, 2..5 -> <end>, 6..9 -> "0", 10..19 -> "n-10"
  C  current token "2" at step 1: end or "0"                    c < 11.5 -> <end> (keep model), c >= 11.5 -> "0"

Within a group, f_v(c) = sum_n [token(n) = v] * phi_n(c), with phi_n a partition of unity of piecewise-linear "hats"
on integer knots, written exactly as a sum of ReLUs: f_v(c) = sum_theta a[v, theta] * relu(c - theta). argmax_v f_v(c)
is then round(c) mapped to the right token. One neuron per knot theta:

  gate g = s * (w_k - theta * q_k) + S * (d_k - q_all)    silu(g.x)/s ~ relu(c_k(x) - theta) inside context k,
                                                          ~ 0 elsewhere (the S term drives the gate negative)
  up   u = q_k / s                                        ~ 1/s (constant)
  down M_k * sum_v a[v, theta] * r_v                      r_v moves answer logit v by 1 unit, other answer logits by 0

Estimated from TRAIN activations by ridge regression (no intercept; this is the only data-fitted part):
  w_k   count reader: w_k . x = t in context k, = OFF (-3) in the other answer contexts (self-gating)
  q_k   = q_all, constant reader (q_all . x ~ 1 in every answer context)
  d_k   context detector (1 in context k, 0 in the other answer contexts)   q_all constant over all answer contexts
Programmed by hand: the knots, the token tables, the ReLU coefficients a, the write directions r_v (pseudo-inverse of
the answer rows of lm_head), s and S. Chosen on VAL: the gains M_A, M_B, M_C (3 scalars).

The edit is evaluated exactly, offline, on the teacher-forced captures (bf16-rounded weights, full-vocabulary argmax),
which is equivalent to greedy accuracy; evaluate.py then confirms it by real decoding.
Outputs: edits/circuit*.safetensors + .json, tables/circuit_grid.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
import wsp  # noqa: E402

LAYER = 27
OFF = -3.0                     # reader target outside its own context
P = f"language_model.model.layers.{LAYER}.mlp."


def ridge(X, y, alpha):
    """Ridge without intercept, closed form (float64)."""
    X = X.astype(np.float64)
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y.astype(np.float64))


def load(split):
    out = {}
    for d in ["clean", "load"]:
        z = np.load(wsp.CACHE / f"tf_{d}_{split}.npz")
        out[d] = {k: z[k] for k in ["mlpin", "mlphid", "resid", "target", "valid", "t"]}
    return out


def contexts(z):
    """Boolean masks [n, 3] of the three answer contexts on the teacher-forced path, plus 'any answer context'."""
    t = z["t"][:, None]
    step = np.arange(3)[None]
    A = (step == 0) & np.ones_like(t, bool)
    B = (step == 1) & ((t == 1) | ((t >= 10) & (t <= 19)))          # current token "1" at step 1
    C = (step == 1) & ((t == 2) | (t == 20))                        # current token "2" at step 1
    return dict(A=A, B=B, C=C, any=z["valid"])


# -------- the programmed logic: token tables and ReLU coefficients
def table(group):
    """token(n) for n = 1..20 (index into wsp.ANSWER_TOKENS: 0 = <end>, 1 + d = digit d) or None = no vote."""
    if group == "A":
        return {n: (1 + n if n <= 9 else (2 if n <= 19 else 3)) for n in range(1, 21)}
    if group == "B":
        return {n: (0 if n <= 5 else (1 if n <= 9 else 1 + n - 10)) for n in range(1, 20)}
    raise ValueError(group)


def hat_coeffs(tab, n_max):
    """a[v, theta] such that sum_theta a[v, theta] relu(c - theta) = sum_n [tab[n] = v] phi_n(c).

    phi_1 rises from c=0 (c ~ 0 does not occur), phi_n (1 < n < n_max) are hats on [n-1, n+1], phi_{n_max} is a
    right shoulder (= 1 for c >= n_max). Knots theta = 0 .. n_max.
    """
    knots = np.arange(0, n_max + 1)
    a = np.zeros((11, len(knots)))
    for n, v in tab.items():
        if v is None:
            continue
        a[v, n - 1] += 1                       # relu(c - (n-1))
        a[v, n] -= 1 if n == n_max else 2      # -2 relu(c - n)  (shoulder: -1)
        if n < n_max:
            a[v, n + 1] += 1                   # + relu(c - (n+1))
    return knots, a


def build(train, alpha=10.0, s=8.0, S=60.0, recycle=None, reader_shuffle=None, seed=0):
    """Return the programmed tensors (float32) for layer 27 and the list of recycled neuron ids."""
    f = safe_open(str(wsp.MODEL_DIR / "model.safetensors"), "pt")
    gate = f.get_tensor(P + "gate_proj.weight").float().numpy()     # [3072, 1024]
    up = f.get_tensor(P + "up_proj.weight").float().numpy()
    down = f.get_tensor(P + "down_proj.weight").float().numpy()     # [1024, 3072]
    W_U = f.get_tensor("language_model.lm_head.weight").float().numpy()
    gamma = f.get_tensor("language_model.model.norm.weight").float().numpy()
    E = (W_U[wsp.ANSWER_TOKENS] * gamma)                              # effective answer rows [11, 1024]

    X = {k: [] for k in "ABC"}; Y = {k: [] for k in "ABC"}; ctx_X, ctx_Y, rms = [], [], []
    rng = np.random.default_rng(seed)
    for d, z in train.items():
        m = contexts(z)
        for k in "ABC":
            X[k].append(z["mlpin"][m[k]]); Y[k].append(np.broadcast_to(z["t"][:, None], m[k].shape)[m[k]])
        xs = z["mlpin"][m["any"]]
        ctx_X.append(xs)
        ctx_Y.append(np.stack([m[k][m["any"]] for k in "ABC"], 1).astype(float))
        rms.append(np.sqrt((z["resid"][m["any"]] ** 2).mean(-1)))
    X = {k: np.concatenate(v) for k, v in X.items()}; Y = {k: np.concatenate(v) for k, v in Y.items()}
    ctx_X = np.concatenate(ctx_X); ctx_Y = np.concatenate(ctx_Y); rms_ref = float(np.concatenate(rms).mean())
    ctx_T = np.concatenate([np.broadcast_to(z["t"][:, None], z["valid"].shape)[z["valid"]] for z in train.values()])
    det = {k: ridge(ctx_X, ctx_Y[:, i], alpha) for i, k in enumerate("ABC")}
    q_all = ridge(ctx_X, np.ones(len(ctx_X)), alpha)
    # Self-gating count readers: c_k(x) = t inside context k and OFF (below every knot) in every other answer
    # context, so that out of context every ReLU of the group is off. (Without this, a reader fitted on its own
    # context only returns large values elsewhere and the group leaks into other steps.)
    readers = {}
    for i, k in enumerate("ABC"):
        inside = ctx_Y[:, i] > 0
        y = np.where(inside, ctx_T, OFF).astype(float)
        if reader_shuffle is not None:
            y[inside] = rng.permutation(y[inside])
        readers[k] = dict(w=ridge(ctx_X, y, alpha), q=q_all)

    # write directions: R[:, v] changes answer logit v by +1 (at the reference rms) and the other 10 by 0
    R = E.T @ np.linalg.inv(E @ E.T) * rms_ref                         # [1024, 11]

    # recycled neurons: lowest mean |hidden| * |down column| over TRAIN answer contexts
    if recycle is None:
        hid = np.concatenate([np.abs(z["mlphid"][z["valid"]].astype(np.float32)) for z in train.values()]).mean(0)
        importance = hid * np.linalg.norm(down, axis=0)
        recycle = np.argsort(importance)
    groups = []
    knotsA, aA = hat_coeffs(table("A"), 20)
    knotsB, aB = hat_coeffs(table("B"), 19)
    for th, col in zip(knotsA, aA.T):
        groups.append(("A", float(th), +1, col))
    for th, col in zip(knotsB, aB.T):
        groups.append(("B", float(th), +1, col))
    colC = np.zeros(11); colC[1] = 1; colC[0] = -1                    # "0" up, <end> down: clamp(c - 11, 0, 1)
    groups += [("C", 11.0, +1, colC), ("C", 12.0, +1, -colC)]
    ids = [int(i) for i in recycle[:len(groups)]]
    new_gate, new_up, new_down_unit, spec = [], [], [], []
    for (k, th, sign, col), j in zip(groups, ids):
        r = readers[k]
        g = s * (r["w"] - th * r["q"]) + S * (det[k] - q_all)
        new_gate.append(g); new_up.append(r["q"] / s); new_down_unit.append(R @ col)
        spec.append(dict(neuron=j, group=k, knot=th))
    return dict(gate=gate, up=up, down=down, ids=ids, new_gate=np.stack(new_gate), new_up=np.stack(new_up),
                new_down_unit=np.stack(new_down_unit, 1), groups=[g[0] for g in groups], spec=spec,
                rms_ref=rms_ref, readers=readers, det=det, q_all=q_all)


def tensors(b, gains):
    """bf16 tensors of the edited layer-27 MLP for gains {group: M}."""
    gate, up, down = b["gate"].copy(), b["up"].copy(), b["down"].copy()
    ids = b["ids"]
    gate[ids] = b["new_gate"]; up[ids] = b["new_up"]
    M = np.array([gains[g] for g in b["groups"]])
    down[:, ids] = b["new_down_unit"] * M[None]
    return {P + "gate_proj.weight": torch.tensor(gate).bfloat16(), P + "up_proj.weight": torch.tensor(up).bfloat16(),
            P + "down_proj.weight": torch.tensor(down).bfloat16()}


class Simulator:
    """Exact offline evaluation of a layer-27 MLP edit on teacher-forced captures (full-vocabulary argmax)."""

    def __init__(self, device="cuda"):
        f = safe_open(str(wsp.MODEL_DIR / "model.safetensors"), "pt")
        self.dev = device
        self.W_U = f.get_tensor("language_model.lm_head.weight").to(device)          # bf16 [V, 1024]
        self.gamma = f.get_tensor("language_model.model.norm.weight").float().to(device)
        self.down0 = f.get_tensor(P + "down_proj.weight").float().to(device)
        self.ans = torch.tensor(wsp.ANSWER_TOKENS, device=device)

    @torch.no_grad()
    def run(self, z, T=None, ids=None, lm_rows=None):
        """Per-step correctness [n, 3] (True on invalid steps) and per-step full-vocab argmax tokens.

        T: edited layer-27 tensors (from tensors()); only the recycled neurons `ids` change, so the residual edit is
        sum_j (new_j - old_j) contributions. lm_rows: optional replacement answer rows of lm_head [11, 1024].
        """
        x = torch.tensor(z["mlpin"], device=self.dev).bfloat16()                     # [n, 3, 1024]
        resid = torch.tensor(z["resid"], device=self.dev)
        if T is not None:
            idx = torch.tensor(ids, device=self.dev)
            g = T[P + "gate_proj.weight"].to(self.dev)[idx]; u = T[P + "up_proj.weight"].to(self.dev)[idx]
            dn = T[P + "down_proj.weight"].to(self.dev)[:, idx].float()
            hid = (torch.nn.functional.silu((x @ g.T).float()) * (x @ u.T).float()).bfloat16().float()
            old = torch.tensor(z["mlphid"][..., ids].astype(np.float32), device=self.dev)
            resid = resid + hid @ dn.T - old @ self.down0[:, idx].T
        h = (resid * torch.rsqrt(resid.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gamma).bfloat16()
        W = self.W_U
        if lm_rows is not None:
            W = W.clone(); W[self.ans] = torch.tensor(lm_rows, device=self.dev).bfloat16()
        logits = (h @ W.T).float()                                                   # [n, 3, V]
        top = logits.argmax(-1)
        tgt = self.ans[torch.tensor(np.maximum(z["target"], 0), device=self.dev)]
        ok = (top == tgt) | ~torch.tensor(z["valid"], device=self.dev)
        return ok.cpu().numpy(), top.cpu().numpy()


def accuracy(sim, data, **kw):
    return {d: float(sim.run(z, **kw)[0].all(1).mean()) for d, z in data.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=10.0)
    args = ap.parse_args()
    train, val = load("train"), load("val")
    sim = Simulator()
    print("unedited (offline)  train", accuracy(sim, train), " val", accuracy(sim, val), flush=True)
    b = build(train, alpha=args.alpha)
    rows, best = [], None
    for MA in [0, 2, 4, 8, 16, 32, 64]:
        for MB in [0, 2, 4, 8, 16, 32, 64]:
            for MC in [0, 8]:
                T = tensors(b, dict(A=MA, B=MB, C=MC))
                acc_tr = accuracy(sim, train, T=T, ids=b["ids"]); acc_va = accuracy(sim, val, T=T, ids=b["ids"])
                row = dict(M_A=MA, M_B=MB, M_C=MC, **{f"train_{k}": v for k, v in acc_tr.items()},
                           **{f"val_{k}": v for k, v in acc_va.items()})
                row["val_mean"] = (acc_va["clean"] + acc_va["load"]) / 2
                rows.append(row)
                if best is None or row["val_mean"] > best["val_mean"]:
                    best = row
        print(f"M_A={MA}: best so far {best}", flush=True)
    wsp.write_csv(wsp.TABLES / "circuit_grid.csv", rows)
    gains = dict(A=best["M_A"], B=best["M_B"], C=best["M_C"])
    T = tensors(b, gains)
    wsp.EDITS.mkdir(exist_ok=True)
    save_file(T, str(wsp.EDITS / "circuit.safetensors"))
    json.dump(dict(gains=gains, alpha=args.alpha, s=8.0, S=60.0, recycled=b["spec"], rms_ref=b["rms_ref"],
                   n_weights_changed=int(len(b["ids"]) * 3 * 1024), selected_on="val mean of clean/load (offline)",
                   val_offline=best), open(wsp.EDITS / "circuit.json", "w"), indent=1)
    print("selected", gains, best)

    # controls, same recycled neurons and gains
    z = {k: np.zeros_like(v) for k, v in [("new_gate", b["new_gate"]), ("new_up", b["new_up"]),
                                          ("new_down_unit", b["new_down_unit"])]}
    save_file(tensors({**b, **z}, gains), str(wsp.EDITS / "recycle_only.safetensors"))
    bs = build(train, alpha=args.alpha, reader_shuffle=True, recycle=None)
    assert bs["ids"] == b["ids"]
    Ts = tensors(bs, gains)
    save_file(Ts, str(wsp.EDITS / "circuit_shuffled_readers.safetensors"))
    ctrl = dict(recycle_only=accuracy(sim, val, T=tensors({**b, **z}, gains), ids=b["ids"]),
                shuffled_readers=accuracy(sim, val, T=Ts, ids=b["ids"]))
    for g in "ABC":   # each group alone, at the selected gain
        ctrl[f"group_{g}_only"] = accuracy(sim, val, T=tensors(b, {k: (gains[k] if k == g else 0) for k in "ABC"}),
                                           ids=b["ids"])
    json.dump(dict(ids=b["ids"], **ctrl), open(wsp.EDITS / "controls.json", "w"), indent=1)
    print("controls (val, offline):", ctrl)
    np.savez(wsp.CACHE / "circuit_readers.npz", **{f"w_{k}": b["readers"][k]["w"] for k in "ABC"},
             **{f"q_{k}": b["readers"][k]["q"] for k in "ABC"}, **{f"d_{k}": b["det"][k] for k in "ABC"},
             q_all=b["q_all"], ids=np.array(b["ids"]))


if __name__ == "__main__":
    main()
