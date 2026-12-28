#!/usr/bin/env python3
"""TEST statistics for every condition from tables/predictions/*_test_*.csv.

Per condition x domain: accuracy [95% bootstrap CI over images], paired difference vs the unedited model on the
same images [paired bootstrap CI], MAE, mean signed error, per-count accuracy, 20 x 20 confusion matrix, and on Load
S_beh = b_k / b_t from answer ~ t + k + colour (the parent study's distractor-shortcut index; 0 = ignores distractors).
Also: weights changed per condition, and a leak check of the circuit (recycled-neuron activity per context on VAL).
Outputs: tables/results_test.json, tables/results_test.csv, tables/circuit_leak_check.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent))
import wsp  # noqa: E402

CONDS = ["raw", "recycle_only", "circuit_shuffled_readers", "circuit", "fitted_readout", "lora_p025"]
DOMS = ["clean", "load", "fixed_total"]
rng = np.random.default_rng(0)
B = 4000


def load(cond, dom):
    p = wsp.TABLES / "predictions" / f"{cond}_test_{dom}.csv"
    return {r["id"]: r for r in csv.DictReader(open(p))} if p.exists() else None


def s_beh(ans, t, k, colour):
    ok = ~np.isnan(ans)
    cols = sorted(set(colour))
    X = np.column_stack([np.ones(ok.sum()), t[ok], k[ok]] + [(colour[ok] == c).astype(float) for c in cols[1:]])
    b = np.linalg.lstsq(X, ans[ok], rcond=None)[0]
    return b[2] / b[1]


f = safe_open(str(wsp.MODEL_DIR / "model.safetensors"), "pt")
n_total = sum(int(np.prod(f.get_slice(k).get_shape())) for k in f.keys())
lora = torch.load(wsp.ROOT / "results/distractor_load_v1/InternVL3_5-1B-HF/lora/p025/seed_42/selected_checkpoint/lora_adapter.pt",
                  map_location="cpu")
n_lora_params = sum(v.numel() for v in lora["state_dict"].values())
dense_lora = 0
for name, v in lora["state_dict"].items():           # dense entries touched by the merged update B @ A
    if name.endswith("lora_a"):
        dense_lora += lora["state_dict"][name[:-1] + "b"].shape[0] * v.shape[1]
circ = json.load(open(wsp.EDITS / "circuit.json"))
N_CHANGED = {"raw": 0, "recycle_only": circ["n_weights_changed"], "circuit_shuffled_readers": circ["n_weights_changed"],
             "circuit": circ["n_weights_changed"], "fitted_readout": 11 * 1024, "lora_p025": dense_lora}

meta = {d: wsp.metadata(d) for d in DOMS}
res, flat = {}, []
base = {d: load("raw", d) for d in DOMS}
for cond in CONDS:
    res[cond] = {}
    for dom in DOMS:
        P = load(cond, dom)
        if P is None:
            continue
        ids = list(base[dom])
        t = np.array([meta[dom][i]["target_count"] for i in ids], float)
        k = np.array([meta[dom][i]["distractor_count"] for i in ids], float)
        colour = np.array([meta[dom][i]["target_color"] for i in ids])
        ans = np.array([float(P[i]["predicted_answer"]) if P[i]["predicted_answer"] not in ("", "None") else np.nan
                        for i in ids])
        c = np.array([int(P[i]["correct"]) for i in ids], float)
        c0 = np.array([int(base[dom][i]["correct"]) for i in ids], float)
        idx = rng.integers(0, len(ids), (B, len(ids)))
        acc_b = c[idx].mean(1); d_b = (c - c0)[idx].mean(1)
        err = ans - t
        conf = np.zeros((20, 20), int)
        for a, tt in zip(ans, t):
            if not np.isnan(a) and 1 <= a <= 20:
                conf[int(tt) - 1, int(a) - 1] += 1
        r = dict(accuracy=c.mean(), acc_lo=np.quantile(acc_b, .025), acc_hi=np.quantile(acc_b, .975),
                 delta_vs_raw=(c - c0).mean(), delta_lo=np.quantile(d_b, .025), delta_hi=np.quantile(d_b, .975),
                 mae=float(np.nanmean(np.abs(err))), signed_error=float(np.nanmean(err)),
                 n_unparsed=int(np.isnan(ans).sum()),
                 per_count=[float(c[t == n].mean()) for n in range(1, 21)], confusion=conf.tolist())
        if dom == "load":
            sb = s_beh(ans, t, k, colour)
            boots = []
            for b in range(1000):
                ii = idx[b]
                boots.append(s_beh(ans[ii], t[ii], k[ii], colour[ii]))
            r.update(S_beh=sb, S_beh_lo=float(np.quantile(boots, .025)), S_beh_hi=float(np.quantile(boots, .975)))
        res[cond][dom] = r
        flat.append(dict(condition=cond, domain=dom, **{k_: (round(v, 4) if isinstance(v, float) else v)
                                                        for k_, v in r.items() if k_ not in ("per_count", "confusion")}))
    res[cond]["n_changed"] = f"{N_CHANGED[cond]:,}" if N_CHANGED[cond] else "0"
res["_meta"] = dict(n_params_total=n_total, n_lora_params=n_lora_params, dense_lora_entries=dense_lora)
json.dump(res, open(wsp.TABLES / "results_test.json", "w"), indent=1, default=float)
wsp.write_csv(wsp.TABLES / "results_test.csv", flat)
for r in flat:
    extra = f"  S_beh {r['S_beh']:.3f} [{r['S_beh_lo']:.3f}, {r['S_beh_hi']:.3f}]" if "S_beh" in r else ""
    print(f"{r['condition']:26s} {r['domain']:12s} acc {r['accuracy']:.3f} [{r['acc_lo']:.3f}, {r['acc_hi']:.3f}]  "
          f"Δ {r['delta_vs_raw']:+.3f} [{r['delta_lo']:+.3f}, {r['delta_hi']:+.3f}]  mae {r['mae']:.2f}  "
          f"signed {r['signed_error']:+.2f}{extra}")
print(f"total params {n_total:,}; circuit changes {N_CHANGED['circuit']:,} ({N_CHANGED['circuit']/n_total:.4%}); "
      f"LoRA {n_lora_params:,} adapter params touching {dense_lora:,} dense entries")

# ---- leak check on VAL: recycled-neuron hidden activity by context (teacher-forced path)
sys.path.insert(0, str(Path(__file__).parent))
from program_circuit import contexts  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
T = load_file(str(wsp.EDITS / "circuit.safetensors"))
P_ = "language_model.model.layers.27.mlp."
ids_ = [r["neuron"] for r in circ["recycled"]]; grp = np.array([r["group"] for r in circ["recycled"]])
g = T[P_ + "gate_proj.weight"][ids_].float().numpy(); u = T[P_ + "up_proj.weight"][ids_].float().numpy()
leak = []
for d in ["clean", "load"]:
    z = np.load(wsp.CACHE / f"tf_{d}_val.npz")
    x = z["mlpin"].astype(np.float32)
    hid = (lambda a: a / (1 + np.exp(-a)))(x @ g.T) * (x @ u.T)          # [n, 3, K]
    m = contexts(z)
    names = dict(A="prompt-final (step 0)", B="after '1' (step 1)", C="after '2' (step 1)")
    other = m["any"] & ~(m["A"] | m["B"] | m["C"])
    for G in "ABC":
        for ctx, mask in [(names[k], m[k]) for k in "ABC"] + [("other answer steps", other)]:
            leak.append(dict(domain=d, group=G, context=ctx,
                             mean_abs_hidden=float(np.abs(hid[mask][:, grp == G]).mean()),
                             max_abs_hidden=float(np.abs(hid[mask][:, grp == G]).max())))
wsp.write_csv(wsp.TABLES / "circuit_leak_check.csv", leak)
for r in leak:
    if r["domain"] == "load":
        print(f"leak check load: group {r['group']} in {r['context']:24s} mean|h| {r['mean_abs_hidden']:.3f} "
              f"max|h| {r['max_abs_hidden']:.2f}")
