# One-token counts (t = 1–9): is there room for a faithful fix?

This follows up `../faithful/`. Restricting to t = 1–9 removes the units-digit decision after `1`, which carried no
signal. The answer is then one decision, the digit at step 0, followed by `<end>`.

Before running a larger budget experiment, this step measures the **ceiling** of each edit type: the best accuracy
it could reach with unlimited calibration. The ceilings use the main study's teacher-forced train captures (972
images with t ≤ 9). They are diagnostics, not edits, and no val or test data was used.

**Bottom line: the routes the blog's rules allow have essentially no headroom on 1–9, so I did not run the
larger-budget experiment.**

## Ceilings (train, t = 1–9; split-half where anything is estimated)

| route | values set from data | exact accuracy |
|---|---:|---:|
| unedited model | 0 | .395 (.405 for the step-0 digit alone) |
| re-spacing the readout, anchors from all Clean / all train images | 8 | .392 / .407 |
| model's own readout after layer 24 / 26 / 27 (no edit) | 0 | .402 / .402 / .406 |
| best single reader from a weight-identified neuron (27.437 gate pre-activation, η² = .87) | 9 | .406 |
| re-weighting MLPs 22–27, gains **optimised** (direct-effect approximation) | 6 | .455 |
| re-weighting all 21 late components, gains optimised | 21 | .488 |
| best of 10 *reasoned* re-weightings (remove MLP 24 + 26 digit writes) | 0 | .432 (in-sample, best of 10) |
| fitted ridge over the 80 weight-identified neuron pre-activations | 81 | .583 |
| fitted ridge over the full layer-27 MLP input | 1,025 | .690 |

Files: `tables/ceiling.csv`, `tables/ceiling2.csv`, `tables/ceiling_readers.csv` (all 120 neuron signals),
`tables/ceiling_reasoned.csv`.

## What this shows

1. **Re-spacing and single-neuron readers are capped at the baseline.** A neuron can track the count well on
   average (η² = .87 for 27.437) and still be no better than the model at naming it. Within a count, its value
   spreads by about ±1 count, the same noise as the model's readout. More passes only sharpen the calibration;
   they cannot remove that per-image noise.
2. **The information is there, but only in combination.** Weight-identified neurons point to the right subspace:
   combining 80 of their pre-activations reaches .58. But the combination needs 81 fitted coefficients. The full
   fitted reader reaches .69.
3. **Re-weighting the model's own components is the only route with headroom, and it is small.**
   - With 6 optimised gains the ceiling is +5 points, and with 21 it is +8. Both are optimistic, since they ignore
     how later layers react.
   - The optimal gains are not ones reasoning would produce (MLP24 at −0.77, i.e. its write reversed).
   - The best gain choice I could justify by reasoning, removing the roughly constant pulls of MLPs 24 and 26, gives
     about +2.7 points. That is in-sample, best of 10 candidates, and before downstream effects.
4. **Why the larger budget experiment was not run.** Its best case is about +2–3 points. Detecting that needs about
   1,000 fresh test images. The one candidate worth testing was also found with 2,160 diagnostic images, far beyond
   any budget, so a positive result would not count as faithful anyway.

## Conclusion

Restricting to one-token counts removes the units-digit problem, but not the main one. The model's counting
signal, in every coordinate system its weights offer (readout rows, number-line neurons, component writes), is
about as noisy as its own answers. Fixing it needs many coordinates combined with fitted weights, which is
learning rather than weight-space programming. So the negative result in `../faithful/` holds on the easiest
version of the task.
