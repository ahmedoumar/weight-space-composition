# Faithful redo: fixing counting within the blog's rules

The main study (`../README.md`) wrote a counting circuit into InternVL3.5-1B's last MLP. Its logic and write
directions were hand-written, but its count readers were **fitted** by ridge regression on activations from
2,160 train images, and its gains were picked on 1,000 val images. *Sparks of Weight-Space Programming*
(Takehi et al.) does not allow that: edits are "written by reasoning", forward passes are capped (Exp. 8: 10, 25
or 50), and "no training or data fitting" is allowed.

This folder redoes the fix under those rules (`RULES.md`, written before any budget image was opened).

**Bottom line.**
- **No faithful edit helps.** Three edits, built after 10, 25 and 50 forward passes, all land within noise of the
  unedited model on val and test. Every test difference lies within ±.03, and every test CI includes 0.
- **The +.34 of the main study came from the fitted readers.** The count is linearly decodable from the last layer,
  but only along directions found by regression. It is not visible in the model's own readout or in any direction
  I could build from the weights.

![faithful](figures/fig_faithful.png)

## Rules (summary of `RULES.md`)

| | |
|---|---|
| Inputs | The weights (read in Python), the task, and B = 10 → 25 → 50 train images run through the network (one image teacher-forced with its true answer = one forward pass; any internal activation may be captured). |
| No fitting | No gradients, regression, probes or optimiser. Every written vector is built from existing weights. |
| Observed scalars | Values read off budget passes may be used as reasoning, and every one is listed in the edit's JSON. |
| Sequential reveal | Images 1–10 → freeze E10 → open 11–25 → freeze E25 → open 26–50 → freeze E50. Each frozen edit was scored on the later, unseen budget images before the next one was built. |
| Held-out data | Val and test were decoded once, after all three edits were frozen. Val was not used for any choice. |
| Disclosure | I am not a blank slate. From the fitted study I already knew which answer steps fail and that layer 27 writes most of the answer. |

## What the 50 forward passes showed (`scripts/lens.py`, `scripts/remap.py`)

1. **The mid-layer logit lens carries no count.** From layer 14 to 22 it reads about `3`–`4` at step 0 and `6` at
   step 1 for every count. Count enters digit space only in layers 22–27.
2. **A count-independent prior bump.** Before layer 22 the residual already holds a digit bump at `3`–`4`, the same
   for every count, written a little by each of MLPs 12–21. The count writers (mostly MLPs 22, 23, 25) add their
   bump on top, and MLP 23's own bump is compressed: it peaks at `5` for both t = 5 and t = 8. So there is no single
   "prior direction" to remove, unlike the blog's Exp. 8.
3. **The readout's number line is bunched.** In the weights, the readout rows for `7`, `8` and `9` (and `1`, `2`) almost
   coincide along the first principal component (main study, Fig. 1a).
4. **Step 0 is noisy more than lagged.** The peak of the step-0 digit bump scatters by about ±1 within a count
   (Clean t = 8: 5.0 and 5.7; t = 7: 6.8). With 10 images it looked like a clean compression (3 → 3.4, 5 → 4.4,
   8 → 5.7); with 50 it doesn't (panel a).
5. **Step 1 has no units signal in the readout.** After `1`, the units-digit profile is nearly the same for t = 15–19
   (peak `5`–`6`) and flat on Load (panel b). Nothing built from the readout can recover the units digit.
6. **Gating.** No dimension of the layer-27 input is constant enough to act as a bias (the best varies by 9%). The
   `assistant` embedding direction separates step 0 from other answer positions only by a thin margin. A gated
   circuit like the main study's therefore cannot be built without fitting.

## The edit tried: re-spacing the digit readout (lm_head rows only)

Each digit row `v` of lm_head is replaced by the model's own readout row interpolated at position `p(v)` on its
number line: `e'_v = (1−λ)·e_⌊p⌋ + λ·e_⌈p⌉`. So digit `v` wins where the original bump peaks at `p(v)`.
- **Unchanged:** `<end>`, `0`, `1` and `2`.
- **Safe by construction:** interpolated logits never exceed the largest original digit logit, so decisions where
  `<end>` wins cannot change.
- **The only observed values:** the anchors of `p`, which are the mean step-0 peak positions of Clean budget images
  per count. A Load-pooled version was tried on the stage-1 images and fixed nothing there, which is why the anchors
  use Clean images only.
- **Size:** 7 rows × 1,024 weights changed.

| edit | passes | anchors (t → peak) | p(3…9) |
|---|---:|---|---|
| E10 | 10 | 3→3.36, 5→4.39, 8→5.67 | 3.36 3.87 4.39 4.81 5.24 5.67 6.67 |
| E25 | 25 | 2→2.30, 3→3.51, 4→4.80, 5→4.80\*, 7→6.79, 8→6.79\* | 3.51 4.80 4.80 5.79 6.79 6.79 7.79 |
| E50 | 50 | as E25 plus 5→5.10, 6→5.40, 8→7.09 (min. rise 0.3 per count) | 3.51 4.80 5.10 5.40 6.79 7.09 8.09 |

\* **A defect in the frozen procedure.** Forcing the anchors to be non-decreasing (a running max) creates plateaus,
so in E25 rows `5` and `8` are copies of `4` and `7` and can never win. E25 was left as frozen. E50 adds a minimum
rise of 0.3 per count, and since no unseen budget images remained, that change was checked in-sample only.

## Results

**Budget checks** (exact, computed from the captured passes; `tables/budget_checks.csv`, panel c):

| edit | built on | in-sample | unseen budget images |
|---|---|---|---|
| E10 | s1 (10) | .20 → .40 | s2 (15): .33 → .20; s3 (25): .12 → .16 |
| E25 | s1+s2 (25) | .28 → .36 | s3 (25): .12 → .08 |
| E50 | all 50 | .20 → .24 | none left |

Every in-sample gain disappeared on unseen images.

**Held-out** (greedy decoding through the edited network, n = 500 each; Δ is paired against the unedited model on
the same images, with a 95% bootstrap CI; `tables/results.csv`):

| | val Clean | val Load | test Clean | test Load | test Fixed-total |
|---|---:|---:|---:|---:|---:|
| unedited | .248 | .258 | .238 | .230 | .260 |
| E10 | .246 (−.002) | .248 (−.010) | .262 (+.024 [−.014, +.064]) | .246 (+.016) | .232 (−.028 [−.060, +.004]) |
| E25 | .286 (+.038 [+.002, +.074]) | .252 (−.006) | .246 (+.008) | .242 (+.012) | .258 (−.002) |
| E50 | .270 (+.022) | .268 (+.010) | .228 (−.010) | .226 (−.004) | .264 (+.004) |
| *fitted circuit (main study, breaks the rules)* | *.534* | *.420* | *.582* | *.406* | *.422* |

One of the 15 differences (E25, val Clean) has a CI just above 0; the same edit gives +.008 on test Clean. With 15
comparisons this is what chance alone predicts, so I read the table as a null result for all three edits.

## What this means

- **Within the blog's rules, I could not fix this failure.** The model's counting failure is not a
  removable bias (as in Exp. 8) or a broken component (as in the car fix). It is a weak, noisy count signal in the
  readout's own coordinates.
- **The fitted study's gain came from its fitted part.** The count *is* linearly present at the last layer (ridge
  readers: 55% / 38% exact on val), but along directions that only regression found. The blog's own Gemma
  experiment ended similarly: the editor could not raise MATH-500 within its budget.
- **What might still work within the rules:** reading count from the layers where it is formed (about 20–23)
  through components identified in the weights. That needs edits upstream of the last layer, which cannot be
  checked on captured passes without spending more of the budget. Not tried.

## Files

| path | content |
|---|---|
| `RULES.md` | the rules, written before any budget image was opened |
| `scripts/capture_budget.py` | the 50 budget forward passes (seed 20261105), stored as three sealed stage files |
| `scripts/lens.py` | logit lens by layer, per-component writes, per-head writes |
| `scripts/remap.py` | builds E10/E25/E50 from the budget stages, and `check` scores a frozen edit on unseen stages |
| `scripts/evaluate_faithful.py` | one greedy decode of each edit on val and test |
| `scripts/analyze_faithful.py` | budget checks, bootstrap statistics, `figures/fig_faithful.{png,pdf}` |
| `edits/remap_E*.safetensors`, `.json` | the 11 edited answer rows, plus anchors, p(v) and every observed scalar |
| `tables/` | `budget_checks.csv`, `results.csv` / `.json`, `greedy_summary.csv`, per-image `predictions/` |

```bash
cd /workspace/Ahmed/generation_loss
export PYTHONPATH=$PWD/.venv/lib/python3.11/site-packages:$PWD/src HF_HOME=$PWD/.hf_cache HF_HUB_OFFLINE=1
F=weight_space_counting/faithful/scripts
python3.11 $F/capture_budget.py
python3.11 $F/remap.py E10 s1 && python3.11 $F/remap.py check E10 s2
python3.11 $F/remap.py E25 s1 s2 && python3.11 $F/remap.py check E25 s3
python3.11 $F/remap.py E50 s1 s2 s3
python3.11 $F/evaluate_faithful.py E10 E25 E50
python3.11 $F/analyze_faithful.py
```
