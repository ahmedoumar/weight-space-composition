# Two programmed experts and a programmed router

One network that answers two kinds of question about an image. A router reads the question and runs one of two experts:
counting ("How many red squares ...?") or comparison ("Are there more red squares than blue squares?"). The OWLv2
encoder is pretrained and frozen. The router and the comparison expert have weights set by formula, with no gradients and
no fitting. The counting expert is [`../encoder_handwritten_counter`](../encoder_handwritten_counter/README.md),
loaded unchanged.

```
question tokens ──► router ──► which expert (top-1), which colour goes in slot 1 and slot 2
                                      │
image ──► frozen OWLv2 ──► match scores of 3 nouns, boxes ──► slots ──► counting expert    0-100
                                                                   └──► comparison expert  no / yes
```

## Results

Each of 4,000 synthetic images has one counting question and one strict comparison question.
The four conditions in `distractor_load_v2` share 1,000 underlying scenes. Intervals are the
2.5th and 97.5th percentiles from 2,000 bootstrap resamples of whole scenes.

| Evaluation | Counting macro-F1 (%) | Comparison macro-F1 (%) |
|---|---:|---:|
| Each expert alone | 86.02 [84.94–87.04] | 98.85 [98.52–99.15] |
| Top-1 routing | 86.02 | 98.85 |
| Counting-only ablation | 86.02 | — |
| Idealized boxes and scores | 100 | 100 |
| Apply the counting rule separately to each colour, then compare | — | 81.63 [80.60–82.71] |

- **Task accuracy.** Counting was correct on 3,396/4,000 images (84.90%) and comparison on
  3,954/4,000 (98.85%). Macro-F1 averages the F1 scores of the true classes equally.
- **Routing.** The router selected the intended expert for 8,000/8,000 questions using the two
  standard templates. Each routed prediction matched the corresponding standalone expert.
- **Preservation.** All 4,000 counts matched the [published counter predictions](../encoder_handwritten_counter/predictions_synthetic_repo.csv).
  The counting-only ablation keeps the first router row and removes the comparison expert.
  This measures interference on the tested inputs. The router was designed with both tasks in mind.
- **Execution.** Each expert matched its separately implemented rule on 4,000/4,000 examples.
  The idealized control uses grid centres and synthetic scores for each colour. It removes detection
  uncertainty and tests the computations on unambiguous inputs.

The direct comparison expert and the independent counting baseline differ on 673 images.
The direct expert was correct on all 673. All 46 remaining comparison errors occurred
in the two-distractor condition (`d2`). When exactly one requested colour was absent
(1,200 images), accuracy was 98.00% versus 45.75%. The comparison expert assigns each patch
to one colour and suppresses duplicates jointly. The baseline uses the counting rule twice
in ordinary code. The comparison expert does not call the counting checkpoint twice.

[Per-image predictions](predictions_test.csv) · [Metrics and confidence intervals](results_test.json)

## Does routing survive different wording?

A template passes only if the router selects the right expert and binds the required colours
in the right order for all six ordered pairs of distinct colours. A single-colour question
may repeat across pairs. These are tests of the wording, independent of the image.

| Template source | Right expert | Right expert and arguments |
|---|---:|---:|
| Design templates | 7/7 | 7/7 |
| Additional author-written templates | 29/30 | 27/30 |
| Qwen3-4B-generated templates, original labels | 133/135 | 132/135 |

The author-written templates were available during router design. Qwen received a task description
without the router implementation. The router can select the correct task but bind the wrong object.
For example, “Ignoring the blue squares, how many red squares are there?” selects counting
and passes blue as the target. The [language report](results_language.json) lists every failure.

With the [original generated prompts](templates_other_author.json), the separate image evaluation
scores 78.30% macro-F1 on counting, 97.01% on “more” and 95.35% on “fewer”.
These counting questions can target distractor colours with different count ranges.
They are not directly comparable with the standard 0–9 counting evaluation.

**Label audit.** Qwen placed “Do the {a} squares outnumber the {b} squares?” under “fewer”.
It asks whether A is more numerous. We retain the original files and report a separate
post-hoc check using identical prompts and predictions. This one correction raises the
template score from 132/135 to 133/135. It has no effect on the main 8,000 questions.

The generated wording run used this prompt 46 times. Reclassifying it as “more” changes
42 Boolean labels because the other four cases are ties. The router selected the intended
expert on 3,945/4,000 alternate questions in both evaluations.

| Wording | Original n | Original macro-F1 | Corrected n | Corrected macro-F1 |
|---|---:|---:|---:|---:|
| Count | 1,334 | 78.30% | 1,334 | 78.30% |
| More | 1,333 | 97.01% | 1,379 | 97.11% |
| Fewer | 1,333 | 95.35% | 1,287 | 98.50% |

A wrong expert is scored as an invalid answer even if its numeric output happens to match.
Each test image receives only one alternate prompt. The scores reflect differences in
both the phrasing and the assigned examples.

[Original wording metrics](results_wordings.json) · [Individual answers](predictions_wordings.csv) · [Label audit](results_wordings_audit.json)

## How it works

**Router** (4 blocks, 6.2 M parameters, 42,409 nonzero).
1. *Recognise words.* One linear unit per known word on the encoder's frozen token vectors. For token t, with vocabulary
   mean m and covariance C, its weight is C⁻¹(E_t − m), scaled to answer 1 for t. No other of the 49,408 tokens
   exceeds 0.8, so a threshold at 0.9 recognises exactly that token.
2. *Average* the count words and comparison words over the question. A comparison cue takes priority on the tested questions. These are the router logits.
3. *Fill the slots.* Slot 1 attends to the first colour named, slot 2 to the last. With a "smaller" word they swap, because
   "fewer A than B" means "more B than A".
4. *Select.* Each slot attends to the noun of its colour and copies that noun's match scores.

**Comparison expert** (4 blocks, 113,148 parameters, 3,343 nonzero). Each patch belongs to the colour that scores higher.
Duplicates are removed by the counter's rule, with its settings. Kept patches vote +1 for slot 1 and −1 for slot 2.
The answer is yes if the sum is above 1/2, so a tie is "no".

The frozen detector supplies the score channels for both tasks. The new weights use the frozen
vocabulary and the existing counter’s settings, originally calibrated on 800 COCO training photos.
We used no gradient updates or additional threshold search for the router or comparison expert.

## Limits

- The router recognizes 12 colour words and 29 cue tokens. It does not understand synonyms outside the list, negation or grammar.
- The encoder scores three fixed nouns (red, blue and black squares). The router chooses among them.
- Tested on synthetic squares only. The comparison receives only the two requested score channels.
- The code runs the expert with the highest router logit, as in any top-1 mixture of experts. The dispatch runs in Python. The weights compute the choice and the arguments.
- Preservation is expected by design: the experts share no weights. What the experiment tests is that the larger router still sends
  every counting question to the counter.

## Reproduce

From this directory, run `python verify.py` for a read-only check using the Python standard library.
It recounts the grid labels, checks IDs, compares predictions, recomputes the main metrics, and
checks checkpoint hashes. This quick check does not run inference.

For the full experiment, follow the [environment setup](../REPRODUCE.md) and start here.
The image evaluation uses an NVIDIA GPU. The pinned OWLv2 model is downloaded on first use.
The evaluation scripts overwrite their respective result files.

```bash
source ../encoder_handwritten_counter/env.sh
python3.11 verify.py --weights
python3.11 detections.py val
python3.11 detections.py test
python3.11 check.py
python3.11 evaluate.py language
python3.11 evaluate.py
python3.11 evaluate.py wordings
python3.11 wording_audit.py > results_wordings_audit.json
```

`verify.py --weights` reconstructs all 161 tensors in memory. Use the pinned environment and
eight CPU threads for exact equality. Floating-point reductions in the vocabulary covariance
can change the last digits with other thread counts. To replace the router and comparer
checkpoint deliberately, use `python3.11 write_weights.py`. The counter is loaded separately.

[other_author.py](other_author.py) generated the saved wording set. Reuse the saved templates
for reproduction. Generating a new set requires Qwen and changes the evaluation inputs.
