#!/usr/bin/env python3
"""Figures for the hand-written counters (PDF for the paper, PNG for the blog). Everything is drawn from saved results or
from the networks' own states.   source ../encoder_handwritten_counter/env.sh; python3.11 plot.py [1 2 3 4 5]"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

HERE = Path(__file__).resolve().parent
ENC, LOOP = HERE.parent / "encoder_handwritten_counter", HERE.parent / "handwritten_vit_looped"
STUDY = HERE.parent / "inputs" / "results/distractor_load_v2_coco_lr4e-4/seed_42"
# same palette as the first post (dataviz reference palette, light mode)
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
                                                "#0d366b"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def read(path):
    return list(csv.DictReader(open(path)))


GREEN, VIOLET = "#1baf7a", "#4a3aa7"
STYLE = {"qwen8b": (GREEN, "o", "-"), "qwen4b": (GREEN, "s", "--"), "qwen2b": (GREEN, "^", ":"),      # colour = family,
         "internvl8b": (VIOLET, "o", "-"), "internvl4b": (VIOLET, "s", "--"), "internvl1b": (VIOLET, "^", ":")}  # marker = size


def vlm_lines(ax, x, y):
    for k, v in y.items():
        c, mark, line = STYLE[k]
        ax.plot(x, v, color=c, marker=mark, ls=line, lw=1.1, ms=3.6, mec="white", mew=.4, zorder=2, clip_on=False)


def legend(fig, first, y, names):
    """`first`: (label, colour) of our own curves; then the six VLMs, one column per family."""
    line = lambda c, m, ls, lw, ms: plt.Line2D([], [], color=c, marker=m, ls=ls, lw=lw, ms=ms, mec="white", mew=.5)
    own = lambda c: line(c, "o", "-", 2, 5.5) if c else plt.Line2D([], [], **{k: v for k, v in LOOPED.items() if k != "elinewidth"})
    h = [(own(c), n) for n, c in first] + [(line(*STYLE[k], 1.1, 4), names[k][0]) for k in STYLE]
    h[len(first):len(first)] = [(plt.Line2D([], [], ls=""), "")] * (3 - len(first))
    fig.legend(*zip(*h), loc="upper center", bbox_to_anchor=(.5, y), ncol=3, frameon=False, fontsize=7.5, labelcolor=INK2,
               handlelength=2.6, columnspacing=2.5)


ENCL = HERE.parent / "encoder_looped_counter"                       # the looped version of the encoder's counter
LOOPED = dict(color=BLUE, lw=1.6, ls=(0, (4, 1.6)), elinewidth=1, marker="D", ms=4.6, mfc="white", mec=BLUE, mew=1.2)


def fig1():
    """The looped network's own mask while it counts four objects."""
    sys.path.insert(0, str(LOOP))
    from model import LoopedViT
    from write_weights import COUNT, tokenize
    net = LoopedViT().double()
    net.load_state_dict(torch.load(LOOP / "weights.pt"))
    im = Image.new("RGB", (56, 40), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((3, 4, 30, 31), outline="blue", width=3)             # ring, with a square inside
    d.rectangle((13, 14, 19, 20), fill="blue")
    d.polygon([(36, 20), (52, 20), (44, 4)], fill="blue")
    d.line([(35, 27), (52, 27), (52, 36), (38, 36)], fill="blue", width=2)
    x = torch.tensor(np.asarray(im) / 255.).permute(2, 0, 1)[None]
    words = torch.tensor([tokenize("How many blue objects are in this image?")])
    states = []

    def grab(module, args, out):
        states.append((out[0, words.shape[1]:, 192:256].unflatten(0, (5, 7)).unflatten(-1, (8, 8)).transpose(1, 2)
                       .reshape(40, 56).numpy().round(), int(out[0, :, COUNT].sum().round())))
    net.setup[1].register_forward_hook(grab)
    net.loop.register_forward_hook(grab)
    with torch.inference_mode():
        answer = int(net(x, words).argmax())
    counts = [c for _, c in states]
    last = counts.index(answer)                                    # loop in which the last object is counted
    assert answer == 4 and counts[-1] == 4, (answer, counts)
    print("count after each loop:", counts)
    show = [0, 6, 16, 28, last]
    fig, axes = plt.subplots(1, len(show), figsize=(7, 1.45), gridspec_kw=dict(wspace=.08))
    for ax, k in zip(axes, show):
        ax.imshow(states[k][0], cmap=LinearSegmentedColormap.from_list("m", ["white", BLUE]), vmin=0, vmax=1)
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set(visible=True, color=AXIS, lw=.8)
        ax.set_title("start" if k == 0 else f"after {k} loops", fontweight="normal", fontsize=8, color=INK2)
        ax.set_xlabel(f"counted: {states[k][1]}", color=INK, fontsize=8)
    save(fig, "fig1_shrinking")
    sys.path.pop(0)
    for m in ("model", "write_weights"):
        sys.modules.pop(m)


def fig2():
    """Photo -> the encoder's match scores -> what the counter keeps. One success, one failure."""
    sys.path.insert(0, str(ENC))
    from choose_settings import tent_keep
    from write_weights import FLOOR, MARGIN, WIDTH
    d = torch.load("/tmp/coco_train_dev/owlv2_test.pt")
    rows = {x["id"]: x for x in map(json.loads, open(STUDY / "pairs.jsonl"))}
    pred = {x["id"]: int(x["predicted"]) for x in read(ENC / "predictions_test.csv")}
    fig, axes = plt.subplots(2, 3, figsize=(7, 3.75), gridspec_kw=dict(wspace=.04, hspace=.2))
    for line, (key, noun) in zip(axes, (("229997_16", "birds"), ("32610_73", "laptops"))):
        i, r = d["id"].index(key), rows[key]
        im = Image.open("/tmp/dlv2_coco_42/val2017/" + r["filename"]).convert("RGB")
        (w, h), m = im.size, max(im.size)
        s, box = d["logit"][i], d["box"][i] * m
        top, j = s.topk(300)
        keep = tent_keep(top[None], d["box"][i][j][None], WIDTH, 0)[0] & (top > FLOOR) & (top > top[0] - MARGIN)
        assert int(keep.sum()) == pred[key]
        for ax in line:
            ax.set(xticks=[], yticks=[])
            for sp in ax.spines.values():
                sp.set_visible(False)
        line[0].imshow(im)
        line[0].set_ylabel(f"“How many {noun}?”", color=INK, fontsize=8)
        line[1].imshow(s.view(60, 60), cmap=SEQ, extent=(0, m, m, 0), vmin=float(s.max()) - 4, vmax=float(s.max()))
        line[1].set(xlim=(0, w), ylim=(h, 0))
        line[2].imshow(np.asarray(im) // 2 + 127)                  # faded, so that the boxes stand out
        for cx, cy, bw, bh in box[j][keep].tolist():
            line[2].add_patch(Rectangle((cx - bw / 2, cy - bh / 2), bw, bh, fill=False, ec=BLUE, lw=1.6))
        line[2].set_xlabel(f"answer: {pred[key]}   true: {r['t']}", color=INK, fontsize=8)
    for ax, title in zip(axes[0], ("Photo", "Encoder: match score", "Counter: kept boxes")):
        ax.set_title(title, fontsize=8.5)
    save(fig, "fig2_pipeline")


def scores():
    """The scoring code next to the encoder: macro-F1 over the true counts, whole photos resampled for the intervals."""
    if str(ENC) not in sys.path:
        sys.path.insert(0, str(ENC))
    import f1
    return f1


def fig3():
    m = scores()
    r = json.loads((ENC / "results_f1.json").read_text())
    q = json.loads((ENCL / "results_test.json").read_text())
    r["COCO test"]["enc_looped"], r["synthetic v2, pooled"]["enc_looped"] = q["COCO"]["looped"], q["synthetic v2"]["looped"]
    ours = ("counter", "enc_looped")
    rows = [*((name, key) for key, (name, _) in m.VLMS.items()), None, ("Encoder + standard NMS", "nms"),
            ("Encoder + hand-written counter", "counter"),
            ("Encoder + hand-written counter, looped", "enc_looped"), None, ("Hand-written ViT, looped, no encoder", "looped")]
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.95), sharey=True, gridspec_kw=dict(wspace=.12))
    for ax, title, part in zip(axes, ("a  Real photos (COCO)", "b  Synthetic squares"), ("COCO test", "synthetic v2, pooled")):
        y, ticks = 0., []
        for row in rows:
            if row is None:
                y += .6
                continue
            name, key = row
            c = BLUE if key in ours else MUTED
            v, (lo, hi) = 100 * r[part][key]["macro_f1"], (100 * q for q in r[part][key]["ci"])
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot(v, y, "o", color=c, ms=5, mec="white", mew=.8, clip_on=False, zorder=3)
            left = v > 80
            ax.text(lo - 3 if left else max(hi, v) + 3, y, f"{v:.1f}", va="center", ha="right" if left else "left", fontsize=7.5,
                    color=INK if key in ours else INK2, fontweight="bold" if key in ours else "normal")
            ticks.append((y, name))
            y += 1
        ax.set(xlim=(0, 100), xlabel="macro-F1 (%)", ylim=(y - .4, -.6))
        ax.set_title(title)
        ax.set_yticks([q for q, _ in ticks], [n for _, n in ticks])
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    for lab, x in zip(axes[0].get_yticklabels(), (x for x in rows if x)):
        if x[1] in ours:
            lab.set(color=INK, fontweight="bold")
    save(fig, "fig3_results")


def fig4():
    m = scores()
    p, t, photo = m.coco()
    r = m.read(ENC / "predictions_true_boxes.csv")
    pb, tb = (np.array([int(x[k]) for x in r]) for k in ("predicted", "true"))
    bins = [[1], [2], [3], [4], [5, 6], [7, 8, 9]]

    def curve(pred, true, group):
        """mean F1 of the counts in each bin, with 95% interval"""
        f = 100 * m.f1(pred, true, group, np.arange(1, 10))
        f = np.stack([f[:, np.array(b) - 1].mean(1) for b in bins])
        return np.column_stack([f[:, 0], *np.percentile(f[:, 1:], [2.5, 97.5], axis=1)])

    ours, true = curve(p["counter"], t, photo), curve(pb, tb, [x["id"].split("_")[0] for x in r])
    vlm = {k: curve(p[k], t, photo)[:, 0] for k in STYLE}
    e = m.read(ENCL / "predictions_test.csv")
    assert [int(x["true"]) for x in e] == t.tolist() and [x["id"].split("_")[0] for x in e] == photo.tolist()
    loop = curve([int(x["looped"]) for x in e], t, photo)
    print("looped", loop.round(1).tolist())
    print("n test", [int(np.isin(t, b).sum()) for b in bins], "n train", [int(np.isin(tb, b).sum()) for b in bins])
    print("ours", ours.round(1).tolist(), "\ntrue boxes", true.round(1).tolist(), "\nvlm", {k: v.round(1).tolist() for k, v in vlm.items()})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 2.7), gridspec_kw=dict(wspace=.5, width_ratios=[1.6, 1]))
    x = np.arange(len(bins))
    vlm_lines(ax, x, vlm)
    for v, c in ((true, ORANGE), (ours, BLUE)):
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, lw=2, elinewidth=1, marker="o", ms=5.5,
                    mec="white", mew=.8)
    ax.errorbar(x, loop[:, 0], **LOOPED, zorder=4)
    ax.set(ylim=(0, 102), xlim=(-.2, 5.15), xlabel="true count", ylabel="F1 (%)")
    ax.set_xticks(x, [str(b[0]) if len(b) == 1 else f"{b[0]}–{b[-1]}" for b in bins])
    ax.set_title("a  Where the errors come from")
    ax.grid(axis="y")
    res = json.loads((ENC / "results_f1.json").read_text())["COCO test"]
    names = [("counter", "Full counter"), ("no_duplicate_removal", "No duplicate\nremoval"), ("no_margin", "No score\nmargin")]
    for k, (key, name) in enumerate(names):
        v, (lo, hi) = 100 * res[key]["macro_f1"], (100 * q for q in res[key]["ci"])
        bx.barh(k, v, height=.5, color=BLUE if k == 0 else MUTED)
        bx.plot([lo, hi], [k, k], color=INK2, lw=1)
        bx.text(hi + 1.5, k, f"{v:.1f}", va="center", fontsize=7.5, color=INK2)
    bx.set_yticks(range(3), [n for _, n in names])
    bx.set(xlim=(0, 50), ylim=(2.6, -.6), xlabel="macro-F1 (%)")
    bx.set_title("b  What each part adds")
    bx.grid(axis="x")
    for q in (ax, bx):
        q.tick_params(length=0)
    legend(fig, [("Encoder + counter", BLUE), ("Encoder + looped counter", None), ("Counter on true boxes", ORANGE)], -.03, m.VLMS)
    save(fig, "fig4_errors_ablation")


def fig5():
    """Synthetic squares: what distractors do to the encoder + counter."""
    m = scores()
    r = json.loads((ENC / "results_f1.json").read_text())
    p, t, scene, dom = m.synthetic()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 2.7), gridspec_kw=dict(wspace=.28, width_ratios=[1, 1.5]))
    sets, x = ("d0", "d1", "d2"), np.arange(3)
    f = lambda k: 100 * np.array([[r[f"synthetic v2, {d}"][k]["macro_f1"], *r[f"synthetic v2, {d}"][k]["ci"]] for d in sets])
    vlm_lines(ax, x, {k: f(k)[:, 0] for k in STYLE})
    v = f("counter")
    ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=BLUE, lw=2, elinewidth=1, marker="o", ms=5.5,
                mec="white", mew=.8)
    q = json.loads((ENCL / "results_test.json").read_text())
    ax.errorbar(x, [100 * q[f"synthetic {d}"]["looped"]["macro_f1"] for d in sets], **LOOPED, zorder=4)
    ax.set(ylim=(0, 104), xlim=(-.15, 2.15), ylabel="macro-F1 (%)", xlabel="colours of other squares")
    ax.set_xticks(x, ["none", "one", "two"])
    ax.set_title("a  Effect of distractors")
    use = np.isin(dom, ("d1", "d2"))
    by = {k: 100 * m.f1(p[k][use], t[use], scene[use], np.arange(10)) for k in ("counter", *STYLE)}
    print("F1 by count", {k: v[0].round(1).tolist() for k, v in by.items()})
    vlm_lines(bx, np.arange(10), {k: by[k][0] for k in STYLE})
    q = by["counter"]
    lo, hi = np.percentile(q[1:], [2.5, 97.5], axis=0)
    bx.errorbar(np.arange(10), q[0], yerr=[q[0] - lo, hi - q[0]], color=BLUE, lw=2, elinewidth=1, marker="o", ms=5.5, mec="white",
                mew=.8, zorder=3, clip_on=False)
    e = m.read(ENCL / "predictions_synthetic.csv")
    assert [(y["set"], y["id"], int(y["true"])) for y in e] == list(zip(dom.tolist(), scene.tolist(), t.tolist()))
    loop = 100 * m.f1(np.array([int(y["looped"]) for y in e])[use], t[use], scene[use], np.arange(10))[0]
    print("looped", loop.round(1).tolist())
    bx.errorbar(np.arange(10), loop, **LOOPED, zorder=4, clip_on=False)
    bx.set(ylim=(0, 104), xlim=(-.4, 9.4), xlabel="true count", ylabel="F1 (%)")
    bx.set_yticks(range(0, 101, 20))
    bx.set_xticks(range(10))
    bx.set_title("b  With distractors, by count")
    for q in (ax, bx):
        q.grid(axis="y")
        q.tick_params(length=0)
    legend(fig, [("Encoder + counter", BLUE), ("Encoder + looped counter", None)], -.05, m.VLMS)
    save(fig, "fig5_synthetic")


if __name__ == "__main__":
    for n in sys.argv[1:] or "12345":
        globals()[f"fig{n}"]()
