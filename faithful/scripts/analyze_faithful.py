#!/usr/bin/env python3
"""Results and figure for the faithful redo.

1. Budget checks (exact, offline on captured passes): each frozen edit in-sample and on later unseen stages.
2. VAL / TEST accuracy (greedy decoding) with 95% bootstrap CIs and paired differences vs the unedited model.
3. Figure: figures/fig_faithful.{png,pdf}
Outputs: tables/budget_checks.csv, tables/results.csv, tables/results.json
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
MAIN = HERE.parent
sys.path.insert(0, str(Path(__file__).parent))
from remap import load, offline, peak_position  # noqa: E402

TAGS = {"E10": ["s1"], "E25": ["s1", "s2"], "E50": ["s1", "s2", "s3"]}
LATER = {"E10": [["s2"], ["s3"]], "E25": [["s3"]], "E50": []}
rng = np.random.default_rng(0)

# ---- 1. budget checks
checks = []
for tag, built in TAGS.items():
    R = load_file(str(HERE / "edits" / f"remap_{tag}.safetensors"))["answer_rows"].float()
    for stages, kind in [(built, "in-sample")] + [(s, "unseen") for s in LATER[tag]]:
        ok0, ok1, _, _ = offline(load(stages), R)
        checks.append(dict(edit=tag, images="+".join(stages), kind=kind, n=len(ok0),
                           unedited=round(float(ok0.mean()), 3), edited=round(float(ok1.mean()), 3),
                           fixed=int((~ok0 & ok1).sum()), broken=int((ok0 & ~ok1).sum())))
        print(checks[-1])
with open(HERE / "tables" / "budget_checks.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(checks[0])); w.writeheader(); w.writerows(checks)


# ---- 2. held-out results
def pred(path):
    return {r["id"]: int(r["correct"]) for r in csv.DictReader(open(path))}


res, flat = {}, []
for split, doms in {"val": ["clean", "load"], "test": ["clean", "load", "fixed_total"]}.items():
    for dom in doms:
        base = pred(MAIN / "tables" / "predictions" / f"raw_{split}_{dom}.csv")
        ids = list(base)
        c0 = np.array([base[i] for i in ids], float)
        conds = [("unedited", None)] + [(t, HERE / "tables" / "predictions" / f"{t}_{split}_{dom}.csv") for t in TAGS]
        conds.append(("fitted circuit (main study)", MAIN / "tables" / "predictions" / f"circuit_{split}_{dom}.csv"))
        for name, path in conds:
            if path is not None and not path.exists():
                continue
            c = c0 if path is None else np.array([pred(path)[i] for i in ids], float)
            idx = rng.integers(0, len(ids), (4000, len(ids)))
            r = dict(condition=name, split=split, domain=dom, n=len(ids), accuracy=round(c.mean(), 3),
                     lo=round(float(np.quantile(c[idx].mean(1), .025)), 3),
                     hi=round(float(np.quantile(c[idx].mean(1), .975)), 3),
                     delta=round(float((c - c0).mean()), 3),
                     d_lo=round(float(np.quantile((c - c0)[idx].mean(1), .025)), 3),
                     d_hi=round(float(np.quantile((c - c0)[idx].mean(1), .975)), 3))
            flat.append(r); res.setdefault(split, {}).setdefault(dom, {})[name] = r
            print(f"{split} {dom:11s} {name:28s} acc {r['accuracy']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]  "
                  f"delta {r['delta']:+.3f} [{r['d_lo']:+.3f}, {r['d_hi']:+.3f}]")
with open(HERE / "tables" / "results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
json.dump(dict(results=res, budget_checks=checks), open(HERE / "tables" / "results.json", "w"), indent=1)

# ---- 3. figure
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
S1, S2, S3, S4, S7 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10,
                     "axes.titlelocation": "left", "legend.frameon": False})
z = load(["s1", "s2", "s3"])
fig = plt.figure(figsize=(13, 7.6))
gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.5)

# (a) step-0 peak position vs count, with each edit's map
ax = fig.add_subplot(gs[0, 0])
for dom, col, mk in [("clean", S1, "o"), ("load", S2, "o")]:
    m = (z["domain"] == dom) & (z["t"] >= 2) & (z["t"] <= 9)
    q = [peak_position(z["logits"][i, 0]) for i in np.where(m)[0]]
    jit = rng.uniform(-.12, .12, m.sum())
    ax.scatter(z["t"][m] + jit, q, s=34, facecolor=col if dom == "clean" else "none", edgecolor=col, lw=1.5,
               label=f"{dom} budget image", zorder=3)
for tag, col in [("E10", S4), ("E25", S3), ("E50", S7)]:
    p = json.load(open(HERE / "edits" / f"remap_{tag}.json"))["p"]
    ax.plot(range(2, 10), [p[str(v)] for v in range(2, 10)], color=col, lw=2, label=f"{tag} map p(v)")
ax.plot([2, 9], [2, 9], color=AXIS, lw=1, ls="--", zorder=1)
ax.text(3.25, 2.7, "no lag", color=MUTED, fontsize=8, ha="left", va="center")
ax.set(xlabel="true count t", ylabel="peak of step-0 digit bump", xticks=range(2, 10), ylim=(1.5, 9.6))
ax.set_title("a  The bump lags, but mostly it is noisy")
ax.legend(fontsize=7.5, loc="upper left")

# (b) step-1 units profiles after '1' (teens): flat, no count information in the readout
ax = fig.add_subplot(gs[0, 1])
m = (z["t"] >= 10) & (z["t"] <= 19)
cmap = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
for i in np.where(m)[0]:
    d = z["logits"][i, 1, 1:]; d = d - d.mean()
    ax.plot(range(10), d, color=cmap((z["t"][i] - 10) / 9), lw=1.4, alpha=.85,
            ls="-" if z["domain"][i] == "clean" else ":")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(10, 19)); sm.set_array([])
cb = fig.colorbar(sm, ax=ax, fraction=.05, pad=.02); cb.set_label("true count t", color=INK2); cb.outline.set_visible(False)
ax.set(xlabel="units digit token", ylabel="centred logit", xticks=range(10))
ax.set_title("b  Step 1 after '1': no units signal")
ax.text(0.02, 0.02, "solid Clean, dotted Load; 24 budget images", transform=ax.transAxes, fontsize=7.5, color=MUTED)

# (c) budget checks
ax = fig.add_subplot(gs[0, 2])
lab = [f"{c['edit']}\n{'built on' if c['kind'] == 'in-sample' else 'unseen'}\n{c['images'].replace('s1+s2+s3', 's1-3')}" for c in checks]
d = [c["edited"] - c["unedited"] for c in checks]
cols = [S1 if c["kind"] == "in-sample" else S2 for c in checks]
ax.bar(range(len(d)), d, color=cols, width=.62)
ax.axhline(0, color=AXIS, lw=1)
for i, v in enumerate(d):
    ax.text(i, v + (.008 if v >= 0 else -.008), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
            fontsize=8, color=INK2)
ax.set_xticks(range(len(d))); ax.set_xticklabels(lab, fontsize=7.5)
ax.set(ylabel="Δ accuracy on budget images", ylim=(-.17, .36))
ax.set_yticks([-.1, 0, .1, .2])
ax.set_title("c  Budget checks: gains do not transfer")
ax.legend(handles=[Patch(color=S1, label="built on (s1 = 10, s2 = 15, s3 = 25 images)"),
                   Patch(color=S2, label="unseen budget images")], fontsize=7.5, loc="upper right")

# (d) held-out accuracy
ax = fig.add_subplot(gs[1, :])
groups = [("val", "clean"), ("val", "load"), ("test", "clean"), ("test", "load"), ("test", "fixed_total")]
names = ["unedited", "E10", "E25", "E50", "fitted circuit (main study)"]
ccol = {"unedited": MUTED, "E10": S4, "E25": S3, "E50": S7, "fitted circuit (main study)": S1}
wd = .16
for gi, (sp, dm) in enumerate(groups):
    for ni, nm in enumerate(names):
        r = res.get(sp, {}).get(dm, {}).get(nm)
        if r is None:
            continue
        x = gi + (ni - 2) * wd
        ax.bar(x, r["accuracy"], width=wd * .92, color=ccol[nm], hatch="//" if "fitted" in nm else None,
               edgecolor=SURF if "fitted" not in nm else "#ffffff", lw=0)
        ax.errorbar(x, r["accuracy"], yerr=[[r["accuracy"] - r["lo"]], [r["hi"] - r["accuracy"]]], color=INK2,
                    lw=1, capsize=2)
hand = [Patch(facecolor=ccol[nm], hatch="//" if "fitted" in nm else None, edgecolor="#ffffff",
              label=nm.replace(")", ", fitted readers: outside the blog's rules)") if "fitted" in nm else nm) for nm in names]
ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"{s.upper()} {d.replace('_', '-').capitalize()}" for s, d in groups])
ax.set(ylabel="exact accuracy (greedy, n = 500)", ylim=(0, .72))
ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
ax.legend(handles=hand, ncol=5, fontsize=8, loc="upper left")
ax.set_title("d  Held-out accuracy: the faithful edits stay within noise of the unedited model (greedy, 95% bootstrap CIs)")
for ext in ("png", "pdf"):
    fig.savefig(HERE / "figures" / f"fig_faithful.{ext}", dpi=200, bbox_inches="tight")
print("saved figure")
