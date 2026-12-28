#!/usr/bin/env python3
"""All figures of the weight-space counting study (figures/*.png + .pdf).

fig1_reading_weights   weight-only reading: digit number line; head write access (weights) vs measured direct effect
fig2_layers_neurons    layer-level write access vs measured effect (MLPs); weight-identified digit neurons
fig3_diagnosis         where the unedited model fails: step-0 and step-1 tuning curves, teacher-forced step accuracy
fig4_circuit           the programmed circuit: hat basis -> decoded answer, count-reader calibration on VAL
fig5_results           TEST accuracy for every condition; per-count accuracy; confusion matrices raw vs circuit
fig6_gain_grid         VAL (offline) accuracy over the three hand-set gains
Usage: plot_figures.py [fig ...]   (default: all whose inputs exist)
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import wsp  # noqa: E402

# reference palette (dataviz skill, light mode)
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
S1, S2, S3, S4, S5, S6, S7, S8 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
                                                "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f3a3a2", "#e34948",
                                                "#a52a2a"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "legend.frameon": False, "pdf.fonttype": 42})
TOK = wsp.ANSWER_LABELS


def save(fig, name):
    wsp.FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(wsp.FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def rows(path):
    return list(csv.DictReader(open(path)))


def panel_label(ax, s):
    ax.set_title(s, loc="left")


# ---------------------------------------------------------------- fig 1
def fig1():
    w = np.load(wsp.CACHE / "weights_read.npz")
    hw = rows(wsp.TABLES / "weights_head_write.csv")
    hm = rows(wsp.TABLES / "measured_heads.csv")
    meas = np.load(wsp.CACHE / "measured.npz")
    ratio = np.array([float(r["ratio"]) for r in hw]).reshape(28, 16)
    dla = np.array([float(r["measured_dla"]) for r in hm]).reshape(28, 16)
    fig = plt.figure(figsize=(12, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1, 1], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    pcs = w["pcs"]
    ax.plot(pcs[:, 0], pcs[:, 1], color=AXIS, lw=1.2, zorder=1)
    ax.scatter(pcs[:, 0], pcs[:, 1], s=70, c=np.arange(10), cmap=SEQ, vmin=-3, vmax=10, edgecolor=SURF, lw=1.5,
               zorder=2)
    for d in range(10):
        ax.annotate(str(d), pcs[d, :2], xytext=(6, 4), textcoords="offset points", color=INK, fontsize=9)
    sv = w["sv"]
    ax.set_xlabel(f"PC1 of digit readout rows ({sv[0]**2/(sv**2).sum():.0%} var.)")
    ax.set_ylabel(f"PC2 ({sv[1]**2/(sv**2).sum():.0%})")
    panel_label(ax, "a  Weights: digit readout rows")
    ax.text(0.02, 0.02, f"|r(PC1, digit)| = {abs(float(w['ordinal'])):.2f}", transform=ax.transAxes, color=INK2)
    for i, (M, title, lab) in enumerate([(ratio, "b  Weights: head write access",
                                          "share in answer subspace\n÷ random-token subspaces"),
                                         (dla, "c  Measured: head direct effect",
                                          "mean |Δ centred answer logits|\n(train, all answer steps)")]):
        ax = fig.add_subplot(gs[i + 1])
        im = ax.imshow(M, aspect="auto", cmap=SEQ, origin="lower", interpolation="nearest",
                       vmin=0, vmax=np.quantile(M, 0.995))
        ax.set_xlabel("head"); ax.set_ylabel("layer")
        ax.set_xticks([0, 5, 10, 15]); ax.set_yticks([0, 9, 18, 27])
        panel_label(ax, title)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.outline.set_visible(False)
        cb.set_label(lab, color=INK2, fontsize=7.5); cb.ax.tick_params(labelsize=7)
        top = np.argsort(-M.ravel())[:5]
        for t in top:
            l, h = divmod(int(t), 16)
            ax.add_patch(plt.Rectangle((h - .5, l - .5), 1, 1, fill=False, ec=S2, lw=1.4))
    fig.text(0.55, -0.04, f"Orange boxes: top-5 heads per panel. Spearman(weight access, measured effect) over 448 "
             f"heads = {float(meas['rho']):.2f}; the weight reading localises the late layers but not the heads.",
             color=INK2, fontsize=8, ha="center")
    save(fig, "fig1_reading_weights")


# ---------------------------------------------------------------- fig 2
def fig2():
    mw = rows(wsp.TABLES / "measured_mlps.csv")
    w = np.load(wsp.CACHE / "weights_read.npz")
    top = rows(wsp.TABLES / "weights_top_neurons.csv")
    nl = {(int(r["layer"]), int(r["neuron"])): r for r in rows(wsp.TABLES / "measured_numberline_neurons.csv")}
    L = np.arange(28)
    fig = plt.figure(figsize=(10.5, 5.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1.25, 1, 1], hspace=0.55, wspace=0.4)
    ax = fig.add_subplot(gs[0, 0])
    ax.bar(L, [float(r["weight_ratio"]) for r in mw], color=S1, width=0.75)
    ax.axhline(1, color=AXIS, lw=0.8, ls="--")
    ax.set_ylabel("write access\n(× random)"); ax.set_xticks([0, 9, 18, 27]); ax.set_xlim(-0.8, 27.8)
    panel_label(ax, "a  MLP down_proj: weights")
    ax = fig.add_subplot(gs[1, 0])
    ax.bar(L, [float(r["measured_dla"]) for r in mw], color=S3, width=0.75)
    ax.set_ylabel("measured direct\neffect (logits)"); ax.set_xlabel("layer"); ax.set_xticks([0, 9, 18, 27])
    ax.set_xlim(-0.8, 27.8)
    panel_label(ax, "b  MLP output: measured (train)")
    ax = fig.add_subplot(gs[:, 1])
    ax.bar(L, w["n_over"], color=S1, width=0.75)
    ax.set_xlabel("layer"); ax.set_ylabel("neurons with digit-selective output weights\n(> 99.9% of random-token null)")
    ax.set_xticks([0, 9, 18, 27])
    panel_label(ax, "c  Digit neurons exist only late")
    ax = fig.add_subplot(gs[0, 2])
    for (key, r), col in zip(nl.items(), [S2, S1, S7]):
        ax.plot(np.arange(1, 21), r["mean_act_by_t"] if isinstance(r["mean_act_by_t"], list)
                else json.loads(r["mean_act_by_t"]), color=col, lw=2,
                label=f"{key[0]}.{key[1]}  weights r={float(r['weight_ordinal_corr']):+.2f}, η²(t)={float(r['eta2_step0']):.2f}")
    ax.set_xlabel("target count t"); ax.set_ylabel("activation at step 0")
    ax.legend(fontsize=6.8, loc="upper left", bbox_to_anchor=(0, 1.02))
    panel_label(ax, "d  'Number-line' neurons in use?")
    ax = fig.add_subplot(gs[1, 2])
    prof = w["profiles_top"][:8, 1:]
    prof = prof - prof.mean(1, keepdims=True)
    v = np.abs(prof).max()
    im = ax.imshow(prof, aspect="auto", cmap=DIV, norm=TwoSlopeNorm(0, -v, v), interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.outline.set_visible(False)
    cb.set_label("logit change per unit\n(red = pushes digit up)", fontsize=6.5, color=INK2); cb.ax.tick_params(labelsize=6)
    ax.set_yticks(range(8)); ax.set_yticklabels([f"{r['layer']}.{r['neuron']}" for r in top[:8]], fontsize=7)
    ax.set_xticks(range(10)); ax.set_xlabel("digit token")
    panel_label(ax, "e  Top weight-read digit neurons")
    save(fig, "fig2_layers_neurons")


# ---------------------------------------------------------------- fig 3
def fig3():
    z = np.load(wsp.CACHE / "tf_clean_train.npz")
    zl = np.load(wsp.CACHE / "tf_load_train.npz")
    t = z["t"]
    fig = plt.figure(figsize=(10.5, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.85, 0.9], wspace=0.6)
    for i, (step, sel, title) in enumerate([(0, np.arange(1, 21), "a  Step 0 (first token): logits by true count"),
                                            (1, np.arange(10, 20), "b  Step 1 after '1': units digit")]):
        lg = z["logits"][:, step]; lg = lg - lg.mean(1, keepdims=True)
        M = np.stack([lg[t == k].mean(0) for k in sel])
        cols = list(range(11)) if step == 0 else list(range(1, 11))
        M = M[:, cols]
        ax = fig.add_subplot(gs[i])
        v = np.abs(M).max() if step == 1 else 15
        im = ax.imshow(M, aspect="auto", cmap=DIV, norm=TwoSlopeNorm(0, -v, v), origin="lower", interpolation="nearest")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([TOK[c] for c in cols], fontsize=7.5)
        ax.set_yticks(range(len(sel))[::2 if step == 0 else 1]); ax.set_yticklabels(sel[::2 if step == 0 else 1])
        ax.set_xlabel("answer token"); ax.set_ylabel("true count t")
        # mark the correct token per row
        for r, k in enumerate(sel):
            correct = (1 + k if k <= 9 else (2 if k <= 19 else 3)) if step == 0 else 1 + k - 10
            ax.scatter(cols.index(correct), r, s=14, marker="o", facecolor="none", edgecolor=INK, lw=0.9)
            ax.scatter(int(np.argmax(M[r])), r, s=9, marker="x", color=S4, lw=1.1)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.outline.set_visible(False)
        cb.set_label("centred logit", fontsize=7, color=INK2)
        panel_label(ax, title)
    ax = fig.add_subplot(gs[2])
    groups = [("t = 1", lambda t: t == 1), ("2–9", lambda t: (t >= 2) & (t <= 9)),
              ("10–19", lambda t: (t >= 10) & (t <= 19)), ("20", lambda t: t == 20)]
    x = np.arange(len(groups)); wbar = 0.36
    for j, (step, col, lab) in enumerate([(0, S1, "step 0: first token"), (1, S2, "step 1: units / end")]):
        acc = []
        for _, f in groups:
            ok = []
            for zz in (z, zl):
                m = f(zz["t"]); ok.append((zz["logits"][m, step].argmax(-1) == zz["target"][m, step]))
            acc.append(np.concatenate(ok).mean())
        ax.bar(x + (j - 0.5) * (wbar + 0.02), acc, wbar, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups]); ax.set_xlabel("true count")
    ax.set_ylabel("teacher-forced accuracy\n(train, Clean + Load)"); ax.set_ylim(0, 1.3); ax.set_yticks([0, .25, .5, .75, 1])
    ax.legend(fontsize=7.2, loc="upper center", ncol=1)
    panel_label(ax, "c  Which decision fails")
    fig.text(0.36, -0.04, "○ correct token   × model's argmax (row mean). Clean train images; Load looks the same.",
             color=INK2, fontsize=8, ha="center")
    save(fig, "fig3_diagnosis")


# ---------------------------------------------------------------- fig 4
def fig4():
    sys.path.insert(0, str(Path(__file__).parent))
    from program_circuit import hat_coeffs, table
    rd = np.load(wsp.CACHE / "circuit_readers.npz")
    fig = plt.figure(figsize=(10.5, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    c = np.linspace(0, 21, 2101)
    knots, a = hat_coeffs(table("A"), 20)
    relu = np.maximum(c[:, None] - knots[None], 0)
    F = relu @ a.T                                                   # [c, 11]
    for n in range(1, 21):                                           # basis functions phi_n
        phi = np.clip(1 - np.abs(c - n), 0, None) if n < 20 else np.clip(c - 19, 0, 1)
        if n == 1:
            phi = np.where(c <= 1, c, np.clip(2 - c, 0, None))
        ax.plot(c, phi, color=AXIS, lw=0.8)
    win = F.argmax(1)
    for v, col in [(2, S1), (10, S2), (3, S3)]:
        ax.plot(c, F[:, v], color=col, lw=2, label=f"f('{TOK[v]}')")
    ax.set_xlabel("decoded count c (step 0)"); ax.set_ylabel("vote (× gain M_A)")
    ax.set_ylim(-0.05, 1.35)
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    ax.set_xticks([1, 5, 10, 15, 20])
    panel_label(ax, "a  Step-0 logic (grey: hat basis)")
    ax2 = ax.inset_axes([0.58, 0.42, 0.4, 0.33])
    ax2.step(c, [int(TOK[v]) if TOK[v] != "<end>" else -1 for v in win], where="post", color=INK, lw=1.2)
    ax2.set_yticks([1, 5, 9]); ax2.set_xticks([1, 10, 20]); ax2.tick_params(labelsize=6)
    ax2.set_title("winning first token", fontsize=6.5, loc="center", fontweight="normal", color=INK2)
    for i, d in enumerate(["clean", "load"]):
        zz = np.load(wsp.CACHE / f"tf_{d}_val.npz")
        cA = zz["mlpin"][:, 0].astype(np.float64) @ rd["w_A"]
        ax = fig.add_subplot(gs[i + 1])
        t = zz["t"]
        ax.plot([0.5, 20.5], [0.5, 20.5], color=AXIS, lw=0.8, ls="--")
        parts = ax.violinplot([cA[t == k] for k in range(1, 21)], positions=range(1, 21), widths=0.8,
                              showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(S1 if d == "clean" else S2); b.set_alpha(0.55); b.set_edgecolor("none")
        ax.scatter(range(1, 21), [np.median(cA[t == k]) for k in range(1, 21)], s=8, color=INK, zorder=3)
        acc = (np.round(cA) == t).mean(); mae = np.abs(cA - t).mean()
        ax.set_xlabel("true count t"); ax.set_ylabel("count reader c_A (step 0)")
        ax.set_xticks([1, 5, 10, 15, 20]); ax.set_yticks([1, 5, 10, 15, 20])
        panel_label(ax, f"{'bc'[i]}  Reader on VAL {d.capitalize()}")
        ax.text(0.03, 0.9, f"round(c) = t: {acc:.2f}\nMAE {mae:.2f}", transform=ax.transAxes, color=INK2, va="top")
    save(fig, "fig4_circuit")


# ---------------------------------------------------------------- fig 5
NAMES = {"raw": "unedited", "recycle_only": "recycle only\n(control)",
         "circuit_shuffled_readers": "shuffled\nreaders (ctrl)", "circuit": "programmed\ncircuit",
         "fitted_readout": "fitted\nreadout", "lora_p025": "LoRA 25%\n(gradient)"}
SHORT = {"raw": "unedited", "circuit": "programmed circuit", "fitted_readout": "fitted readout",
         "lora_p025": "LoRA 25% (gradient)"}


def human(n):
    n = int(str(n).replace(",", ""))
    return "0" if n == 0 else (f"{n/1e6:.0f}M" if n >= 1e6 else f"{n/1e3:.0f}k")


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return np.quantile(m, [0.025, 0.975])


def fig5():
    res = json.load(open(wsp.TABLES / "results_test.json"))
    conds = [c for c in NAMES if c in res]
    doms = ["clean", "load", "fixed_total"]
    fig = plt.figure(figsize=(10.5, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.55, wspace=0.35)
    ax = fig.add_subplot(gs[0, :2])
    x = np.arange(len(conds)); wbar = 0.26
    for j, (d, col) in enumerate(zip(doms, [S1, S2, S7])):
        acc = [res[c][d]["accuracy"] for c in conds]
        lo = [res[c][d]["accuracy"] - res[c][d]["acc_lo"] for c in conds]
        hi = [res[c][d]["acc_hi"] - res[c][d]["accuracy"] for c in conds]
        ax.bar(x + (j - 1) * (wbar + 0.02), acc, wbar, color=col, label=d.replace("_", "-").capitalize())
        ax.errorbar(x + (j - 1) * (wbar + 0.02), acc, yerr=[lo, hi], fmt="none", ecolor=INK2, lw=0.8, capsize=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{NAMES[c]}\n{human(res[c]['n_changed'])} wts" for c in conds], fontsize=7.4)
    ax.set_ylabel("exact accuracy (TEST, n = 500 each)"); ax.set_ylim(0, 1)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="upper left", fontsize=7.5)
    panel_label(ax, "a  Greedy answers through the edited network (95% bootstrap CI)")
    ax = fig.add_subplot(gs[0, 2])
    for c, col in [("raw", MUTED), ("circuit", S1), ("fitted_readout", S3), ("lora_p025", S2)]:
        if c not in res:
            continue
        for d, ls in [("clean", "-"), ("load", "--")]:
            pc = res[c][d]["per_count"]
            ax.plot(range(1, 21), pc, color=col, lw=1.6 if d == "clean" else 1.2, ls=ls,
                    label=SHORT[c] if d == "clean" else None)
    ax.set_xlabel("true count t"); ax.set_ylabel("accuracy (TEST)"); ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(0, 1.03); ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    panel_label(ax, "b  Per count (solid Clean, dashed Load)")
    for i, (c, d) in enumerate([("raw", "clean"), ("circuit", "clean"), ("circuit", "load")]):
        ax = fig.add_subplot(gs[1, i])
        M = np.array(res[c][d]["confusion"])
        ax.imshow(M / M.sum(1, keepdims=True), cmap=SEQ, origin="lower", vmin=0, vmax=1, interpolation="nearest",
                  extent=[0.5, 20.5, 0.5, 20.5])
        ax.plot([0.5, 20.5], [0.5, 20.5], color=S2, lw=0.6, alpha=0.6)
        ax.set_xlabel("answer"); ax.set_ylabel("true count"); ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_yticks([1, 5, 10, 15, 20])
        panel_label(ax, f"{'cde'[i]}  {SHORT[c]}, {d.capitalize()}")
        ax.text(0.04, 0.93, f"acc {res[c][d]['accuracy']:.2f}\nMAE {res[c][d]['mae']:.2f}", transform=ax.transAxes,
                va="top", color=INK2, fontsize=8)
    save(fig, "fig5_results")


# ---------------------------------------------------------------- fig 6
def fig6():
    g = rows(wsp.TABLES / "circuit_grid.csv")
    sel = json.load(open(wsp.EDITS / "circuit.json"))["gains"]
    MA = sorted({float(r["M_A"]) for r in g}); MB = sorted({float(r["M_B"]) for r in g})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for ax, d in zip(axes, ["clean", "load"]):
        M = np.zeros((len(MA), len(MB)))
        for r in g:
            if float(r["M_C"]) == sel["C"]:
                M[MA.index(float(r["M_A"])), MB.index(float(r["M_B"]))] = float(r[f"val_{d}"])
        im = ax.imshow(M, cmap=SEQ, origin="lower", vmin=0, vmax=0.7, aspect="auto")
        for i in range(len(MA)):
            for j in range(len(MB)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.3,
                        color="#ffffff" if M[i, j] > 0.4 else INK)
        ax.add_patch(plt.Rectangle((MB.index(sel["B"]) - .5, MA.index(sel["A"]) - .5), 1, 1, fill=False, ec=S2, lw=1.8))
        ax.set_xticks(range(len(MB))); ax.set_xticklabels([f"{m:g}" for m in MB])
        ax.set_yticks(range(len(MA))); ax.set_yticklabels([f"{m:g}" for m in MA])
        ax.set_xlabel("gain M_B (units digit)"); ax.set_ylabel("gain M_A (first token)")
        panel_label(ax, f"VAL {d.capitalize()} (offline, M_C = {sel['C']:g})")
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02).outline.set_visible(False)
    save(fig, "fig6_gain_grid")


FIGS = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, fig5=fig5, fig6=fig6)
if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        try:
            FIGS[name]()
        except FileNotFoundError as e:
            print("skip", name, e)
