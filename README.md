# Counting with networks whose weights are written by hand

[MIT + No Capture License (MITNC-1.1)](LICENSE)

Small vision transformers that count objects. Their weights are set by hand, with no gradient descent.

| folder | network | macro-F1 on COCO (%) | macro-F1 on synthetic images (%) |
|---|---|---:|---:|
| [`handwritten_vit_looped/`](handwritten_vit_looped/README.md) | looped ViT, no encoder | 2.3 | 100 |
| [`encoder_handwritten_counter/`](encoder_handwritten_counter/README.md) | frozen OWLv2 encoder + hand-written counter, not looped | 35.0 | 86.0 |
| [`encoder_looped_counter/`](encoder_looped_counter/README.md) | frozen OWLv2 encoder + hand-written counter, looped | 35.0 | 80.9 |

For comparison, six vision-language models (1B to 8B) score 33.4 to 40.9 on the same COCO questions and 41.2 to 76.9 on the
same 4,000 synthetic images.

- [`handwritten_vit/`](handwritten_vit/README.md): the first version, not looped.
- [`coco_tuned/`](coco_tuned/README.md): the same networks with settings chosen on COCO train photos.
- [`figures_handwritten/`](figures_handwritten/README.md): figures and captions. [`blog_handwritten_vit/`](blog_handwritten_vit/): the blog post.
- **[`REPRODUCE.md`](REPRODUCE.md): how to rebuild every number and figure.**

## Acknowledgments

We thank the authors of two works that shaped the design of these counters.

1. Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab (MIT CSAIL).
   [*Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights*](https://rikiyat.github.io/blog/weight-space-programming/) (2026).
   Their blog inspired us to express the counting rules directly in transformer weights.
2. Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, and Salman Khan.
   [*Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning*](https://arxiv.org/abs/2612.41432) (2026).
   Their approach inspired our use of a shared transformer block to repeatedly shrink connected regions and resolve duplicate detections.

[Download the BibTeX references](blog_handwritten_vit/references.bib) · [Looped WSP project](https://mbzuai-oryx.github.io/LoopedWSP/)

## Cite this work

**Ahmed Oumar El-Shangiti** (2026). [*Counting with Vision Transformers Whose Weights Are Written by Hand*](blog_handwritten_vit/index.html).

[Blog citation (BibTeX)](blog_handwritten_vit/citation.bib) · [Software citation (CFF)](CITATION.cff)

```bibtex
@misc{elshangiti2026handwritten,
  title        = {{Counting with Vision Transformers Whose Weights Are Written by Hand}},
  author       = {Ahmed Oumar El-Shangiti},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://github.com/ahmedoumar/weight-space-composition/blob/main/blog_handwritten_vit/index.html}},
  note         = {Blog post}
}
```

## From Weight Editing to Weight-Space Programming

We began by editing the weights of InternVL3.5-1B to improve counting. We then designed transformers
whose weights implement the counting algorithm directly.

The InternVL experiments below require the parent project. See [REPRODUCE.md](REPRODUCE.md).

---

# Fixing counting in InternVL3.5-1B by editing its weights

This study follows *Sparks of Weight-Space Programming* (Takehi et al., [blog](https://rikiyat.github.io/blog/weight-space-programming/)):
read a network's weights, find why it fails, and write new weight values by hand, with **no gradient descent**.
The model is a byte-identical copy of the parent study's 1B model (InternVL3.5-1B-HF, rev `9191dbc`). The task is the
parent study's grid counting ("How many {colour} squares…", t = 1–20; Clean and Load test sets,
`data/distractor_load_v1`).

**Bottom line.**
- **The failure is in the readout.** The unedited model already encodes the count linearly, but its digit readout
  gives the wrong answer.
- **The fix.** A hand-programmed counting circuit, written into 43 unused neurons of the last MLP (132,096 weights,
  0.0125% of the model), raises test accuracy from .238 to **.582** on Clean and from .230 to **.406** on Load. It
  also cuts Clean MAE from 2.16 to 0.59.
- **It beats a fitted readout.** Refitting lm_head's 11 answer-token rows as a linear probe gets only .406 / .336.
- **It is well short of gradient descent.** The parent study's LoRA fine-tune (25% Load data) reaches .816 / .568.
  The edit only unblocks count information already present in the last layer, which caps it; LoRA changes the
  representation itself.

> **Read this with `faithful/README.md`.** This study's count readers are fitted by regression, which the blog
> does not allow. Redone under the blog's rules (no fitting, at most 50 forward passes, edits written by
> reasoning), no edit beat the unedited model on val or test. The gain below depends on the fitted readers.

![results](figures/fig5_results.png)

## Rules and data discipline

| | |
|---|---|
| No gradient descent | No backprop through the network anywhere. The only data-fitted pieces are closed-form ridge regressions on cached activations: 7 vectors of 1024 for the circuit, an 11 × 1024 logistic probe for the reference edit. |
| Train / val / test | Edits are designed from **train** images only (1,080 Clean + 1,080 Load). Every free choice (reader ridge α, 3 circuit gains, probe C and scale) was made on **val** (500 + 500). **Test** (500 Clean, Load, Fixed-total) was decoded once, at the end. |
| Same harness | Every condition, including the LoRA reference, is re-decoded here with the parent's prompt, chat template, greedy decoding (batch 8) and parser. |
| Baseline drift | The copy is byte-identical (sha256 `11effd1d…`) and gives answers identical to the original hub snapshot (128/128). Both match only 93% (Clean) and 90% (Load) of the parent's *cached* answers, because answers near decision boundaries flip under kernel or library changes. All comparisons here therefore use the re-measured baseline (test .238 / .230, against .248 / .238 in the parent tables). |

## Stage 1 — reading the weights (no forward passes)

`scripts/read_weights.py`; Figs 1–2. Activations pass through the final RMSNorm, so the readout rows analysed are
`w_v ⊙ γ` for the 11 answer tokens (`<|im_end|>`, `0`–`9`). The tokenizer is digit-level, so "15" is the two
decisions `1` then `5`. lm_head is **not tied** to the input embedding, so editing its rows would not touch the
inputs.

- **A number line in lm_head.** The first principal component of the 10 digit rows orders the digits
  (|r| = .96 with digit value; 24% of the variance).
- **Only late layers can write the answer.**
  - MLP write access into the answer subspace (relative to subspaces of random tokens) is at chance (0.9–1.1×)
    through layer 20 and 1.2–1.5× in layers 21–25.
  - Digit-selective MLP neurons (above the 99.9th percentile of a random-token null) do not exist before layer 18;
    there are 18–38 per layer in layers 21–27.
- **Specific predictions from the weights.**
  - Heads 25.9 and 24.12 send 8× the random share of their output into the answer subspace.
  - Neuron 27.628 has a near-perfect number-line output profile (r = −.99: it pushes small digits up and large
    digits down).

![reading](figures/fig1_reading_weights.png)

**Checked against forward passes** (`scripts/measure_components.py`: direct effect of each head and MLP on the
centred answer logits, train images):
- **Depth is right.**
  - The strongest head per layer from the weights tracks the measured strongest head per layer
    (Spearman .84 across 28 layers).
  - For MLPs the rank match is .47.
  - Measured answer writing is concentrated in layers ≥ 18, with layer 27's MLP dominant (8.1 logits against
    ≤ 3.5 for any other layer).
- **Individual heads are wrong.**
  - Weight-read access does not predict measured head effects: Spearman −.12 over 448 heads, .02 within layers
    ≥ 22, and 3 of the top 10 heads in common.
  - The most important measured head, 26.10, looks ordinary in its weights (0.71×).
  - Head 25.9, the top weight-read head (8.4×), ranks about 10th when measured.
- **Neurons: partially right.**
  - 27.628 is count-tuned, but as a *bump* peaking at t ≈ 9–10 (η² = .34, linear r = −.09). Its output pushes
    small digits, i.e. it fires at the decade boundary where `1` (as in "10") must beat `9`.
  - 27.205 rises with t and also pushes small digits (η² = .62).
  - Both look like parts of the model's own "say `1` for teens" logic. That is a reading from weights plus
    activations, not a causal test.

This is the same limit the blog reports in its Exp. 7. Weights show what a unit *can* write, not what it *does*
write, which depends on its inputs.

![layers and neurons](figures/fig2_layers_neurons.png)

## Stage 2 — diagnosis on train images (`scripts/collect.py`; Fig 3)

The true answer was teacher-forced and the states, logits and per-head and per-MLP writes captured at each answer
step. Input plus all head writes plus all MLP writes reconstructs the residual to 0.6%, which is bf16 noise.

| teacher-forced accuracy (train, Clean + Load) | step 0: first token | step 1: units / end |
|---|---:|---:|
| t = 1 | .99 | 1.00 |
| t = 2–9 | **.34** | 1.00 |
| t = 10–19 | .82 | **.15** |
| t = 20 | .17 | .99 |

- **Step 0 is a compressed tuning curve.** The digit logits form a bump that lags and widens as t grows
  (t = 7 → `6`, t = 8 → `7`).
- **Step 1 for teens is the main bottleneck.** After `1`, the units-digit bump is so flat that its peak moves only
  from `0` to about `6` across t = 10–19. `0` and `5` act as attractors, which is why the model says "10" and
  "15" so often (Fig 5c).
- **The information is present.** A no-bias ridge reader of the layer-27 MLP input decodes t on val with
  MAE .57 (Clean) and .88 (Load); round(c) = t on .55 / .38 of images (Fig 4b–c).

![diagnosis](figures/fig3_diagnosis.png)

## Stage 3 — writing the weights

**Tried first, and negative: removing a prior direction** (the analogue of the blog's Exp. 8). Subtracting each
answer token's mean logit along the mean-state direction leaves val accuracy unchanged (.248 / .252 against
.246 / .266, offline). The failure is not a constant bias.

**Programmed counting circuit** (`scripts/program_circuit.py`; Fig 4). It is written into the 43 layer-27 MLP
neurons least used on train answer positions. Zeroing them alone changes nothing (control below). Layer 27 is the
last block, so its MLP changes only the logits at its own position. Each SwiGLU neuron computes
`silu(g·x) · (u·x)` and writes `down[:, j]`.

- **Readers (fitted, ridge, train only).**
  - One count reader per answer context: `w_A` (prompt-final token), `w_B` (current token `1` at step 1), `w_C`
    (current token `2` at step 1).
  - A constant direction `q` (`q·x ≈ 1`, sd .002) and three context detectors.
  - Readers are **self-gating**: fitted to output t inside their context and −3 (below every knot) in all other
    answer contexts.
  - A first version without self-gating leaked. Group B fired at step 0 and cut teen step-0 accuracy on Load from
    .80 to .18. Fixed and re-checked: outside their own context every group's activity is exactly 0
    (`tables/circuit_leak_check.csv`).
- **Logic (programmed by hand).**
  - Piecewise-linear "hat" functions on integer knots, written exactly as sums of ReLUs, one neuron per knot.
    `argmax_v f_v(c)` then equals the token that round(c) needs at that step:
    - Group A (step 0): `n` for n ≤ 9, `1` for 10–19, `2` for 20; 21 neurons.
    - Group B (after `1`): `<end>` for n = 1, the units digit for 10–19; 20 neurons.
    - Group C (after `2`): `0` vs `<end>`; 2 neurons.
  - Gate = `s·(w_k − θ·q) + S·(d_k − q)`, up = `q/s`, with s = 8 and S = 60.
  - Down columns use the pseudo-inverse of the 11 answer rows. Each one moves one answer logit by one unit and
    leaves the other 10 unchanged.
- **Chosen on val:** three gains, M_A = 16, M_B = 16, M_C = 8. The val surface is flat near the optimum (Fig 6).

![circuit](figures/fig4_circuit.png)

Every lm_head or last-MLP edit can be scored **exactly offline** from the teacher-forced captures: a greedy answer
is right iff every step's full-vocabulary argmax is the target. All selection used this. Real decoding agreed to
within 3–4 points (val: circuit .534 / .420 decoded against .57 / .40 offline; fitted readout identical).

**References and controls** (`scripts/fit_readout.py`, `scripts/evaluate.py`):
- *Fitted readout:* the 11 answer rows of lm_head become `mean(original rows) + β · logistic probe`, with C = 0.1
  and β = 3 chosen on val.
- *LoRA 25%:* the parent's adapter (r = 16, every attention and MLP matrix, trained by gradient descent).
- *Recycle only:* the same 43 neurons zeroed, nothing written.
- *Shuffled readers:* the same circuit and gains, with readers fitted on permuted counts.

## Results (test, n = 500 per set, greedy decoding; 95% bootstrap CIs; Δ is paired against the unedited model on the same images)

| condition | weights changed | Clean acc | Δ Clean | Load acc | Δ Load | Fixed-total acc | MAE Clean / Load | S_beh (Load) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unedited | 0 | .238 [.20, .28] | | .230 [.19, .27] | | .260 | 2.16 / 2.04 | .130 [.11, .15] |
| recycle only (control) | 132k | .238 | +.000 | .228 | −.002 | .264 | 2.17 / 2.05 | .131 |
| shuffled readers (control) | 132k | .122 | −.116 | .114 | −.116 | .108 | 3.68 / 4.18 | .171 |
| **programmed circuit** | **132k (0.0125%)** | **.582 [.54, .63]** | **+.344 [+.29, +.39]** | **.406 [.36, .45]** | **+.176 [+.12, +.23]** | **.422** | **0.59 / 0.85** | **.005 [−.01, .02]** |
| fitted readout (probe in lm_head) | 11k | .406 [.36, .45] | +.168 | .336 [.29, .38] | +.106 | .334 | 0.82 / 1.10 | .004 |
| LoRA 25% Load (gradient descent) | 10.1M adapter params; 440M dense entries | .816 [.78, .85] | +.578 | .568 [.52, .61] | +.338 | .546 | 0.19 / 0.51 | .008 |

Full table: `tables/results_test.csv` / `.json`. S_beh is the parent's distractor-shortcut index (answer slope per
distractor ÷ per target). 0 means the answers ignore distractors.

What the results support:
1. **The fix works where the deficit is in the readout.** Accuracy more than doubles on Clean and rises by 18
   points on Load and 16 on Fixed-total. Fixed-total is a distribution the readers never saw (t + k = 25 or 35).
   The two controls show the gain needs the count information and is not a side effect of recycling neurons.
2. **Structure beats fitting for this readout.** With the same train activations, decoding one scalar and rounding
   it symbolically beats a generic 11-way linear readout by 18 (Clean) and 7 (Load) points. The probe overfits
   (train .68 / .62 against val .43 / .36). The circuit sits at the ceiling of linearly decoding the count from
   the last layer, and does not go past it.
3. **The edit unblocks; it does not add.** LoRA's advantage (+23 Clean, +16 Load over the circuit) matches the
   parent's finding that the adapter changes early and middle layers, where the count representation is formed.
   A last-layer edit cannot use information the last layer does not hold. This is the blog's own Gemma conclusion:
   editing can unblock an ability but not create one.
4. **Distractor robustness comes for free.** The readers were fitted on Clean and Load images with the target
   count as label, so the edited model ignores distractors (S_beh .13 → .005). This is a property of how the
   readers were fitted, not a discovery about the model.

![gains](figures/fig6_gain_grid.png)

## Layout and reproduction

| path | content |
|---|---|
| `model/` | byte-identical copy of the pinned InternVL3.5-1B-HF snapshot (not versioned) |
| `model_fixed/` | the circuit-edited checkpoint; loads with `AutoModelForImageTextToText.from_pretrained`. Differs from `model/` only in layer 27's gate, up and down projections (132,091 entries; 5 of the 132,096 programmed values coincide with the originals). It reproduces the circuit's test answers (96/96 checked). |
| `edits/` | the edits as tensors (`circuit`, `circuit_shuffled_readers`, `recycle_only`, `fitted_readout`) plus JSON specs (neuron ids, knots, gains, val scores) |
| `scripts/` | `wsp.py` (harness), `check_copy.py`, `read_weights.py`, `collect.py`, `measure_components.py`, `program_circuit.py`, `fit_readout.py`, `evaluate.py`, `analyze_results.py`, `plot_figures.py`, `reproduce.sh` |
| `tables/` | every number above; `predictions/` holds per-image greedy answers for each condition, split and set |
| `figures/` | fig1–fig6 as PNG and PDF |
| `cache/` | teacher-forced captures (~1.8 GB, regenerable, not versioned) |

```bash
cd /workspace/Ahmed/generation_loss
export PYTHONPATH=$PWD/.venv/lib/python3.11/site-packages:$PWD/src HF_HOME=$PWD/.hf_cache HF_HUB_OFFLINE=1
weight_space_counting/scripts/reproduce.sh      # ~35 min on one H100
```
