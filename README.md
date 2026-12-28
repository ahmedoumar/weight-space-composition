# Weight-Space Composition

🚧 *Work in progress*

**Can a pretrained model support several tasks when we write the algorithms directly into neural network weights?**

Weight-Space Composition studies how to connect learned representations to explicitly programmed
neural computations. Our first application is visual reasoning. We use one frozen detector and
a programmed router to answer two kinds of questions about the same image.

- **Counting** — How many red squares are there?
- **Comparison** — Are there more red squares than blue squares?

We evaluate each decision separately. Did the router choose the right expert and colours?
Did the expert execute its specified rule? Did the resulting answer agree with the image annotations?

[Demo](#demo) · [MoE experiments](#programmed-experts) · [Visual counting](#visual-counting) · [Reproduction](#reproduce-the-experiments) · [Citation](#cite-this-work) · [License](LICENSE)

## Demo

<p align="center">
  <img src="programmed_experts/demo.gif" width="800" alt="The router selects the counting expert to count blue squares, then selects the comparison expert to decide whether blue squares outnumber red squares in the same image.">
</p>

The [mixture of experts (MoE)](programmed_experts/model.py) routes one **question** at a time.
The image and question follow separate paths. The frozen OWLv2 detector produces boxes and
colour scores. The router reads frozen token embeddings to choose an expert and bind the
requested colours to its inputs.

Each programmed component is a four-block transformer. The [weight construction code](programmed_experts/write_weights.py)
sets its attention and feed-forward parameters by formula. The detector stays frozen throughout.
The experts reuse thresholds calibrated on 800 COCO training photographs. No joint gradient training
is used.

| Component | Parameters | Computation |
|---|---:|---|
| Router | 6,184,621 | Selects one expert and orders the colour arguments. “Fewer red than blue” becomes “more blue than red.” |
| Counting expert | 102,825 | Reuses the original counter unchanged. It suppresses duplicate detections and counts the survivors. |
| Comparison expert | 113,148 | Assigns each proposal to one of two colours, removes duplicates jointly, and sums positive and negative votes. A tie returns “no.” |

## Programmed experts

### Comparison with pretrained models

**The programmed experts beat all six pretrained vision-language models (VLMs) on both tasks.**
OWLv2 with non-maximum suppression (NMS) scored higher on counting. Both systems scored
98.9% on comparison at the precision shown.

We evaluated every system on the same 4,000 synthetic images from `distractor_load_v2`, with
one counting question and one comparison question per image. The four conditions share 1,000
underlying scenes. No model was fine-tuned. We report macro-F1 (%) over 4,000 answers per task,
giving each answer class equal weight.

| Model | Counting, macro-F1 | Comparison, macro-F1 |
|---|---:|---:|
| **Programmed router + experts** | **86.0** | **98.9** |
| OWLv2 + NMS | 87.3 | 98.9 |
| InternVL3.5-8B | 77.3 | 97.7 |
| InternVL3.5-4B | 63.1 | 96.3 |
| InternVL3.5-1B | 44.9 | 65.9 |
| Qwen3-VL-8B | 56.5 | 96.1 |
| Qwen3-VL-4B | 41.2 | 91.7 |
| Qwen3-VL-2B | 42.7 | 86.8 |

The programmed router extracts the task and colours from the question. The NMS baseline receives
them directly. For comparison, it assigns each box to the higher-scoring of the two colours.

### Isolating perception and routing errors

We repeated both tasks with ground-truth inputs to measure how often the programmed experts
answer correctly when given one box and the correct colour for each square.

| Task | Visual input | Method | Correct | Accuracy | Macro-F1 |
|---|---|---|---:|---:|---:|
| Counting | OWLv2 detections | Routed counter | 3,396 | 84.90% | 86.02% |
| Counting | Ground-truth grid | Routed counter | 4,000 | 100% | 100% |
| Comparison | OWLv2 detections | Routed comparison expert | 3,954 | 98.85% | 98.85% |
| Comparison | Ground-truth grid | Routed comparison expert | 4,000 | 100% | 100% |
| Comparison | OWLv2 detections | Two independent counts using the reference rule | 3,281 | 82.03% | 81.63% |

**What changes when we control for perception?** We replaced the detector outputs with
[one box per annotated square and idealized colour scores](programmed_experts/evaluate.py#L151-L165).
The router, expert weights and questions stayed fixed. All 604 counting errors and 46 comparison
errors disappeared. This shows that both computations succeed on clean inputs in this test set.
The control changes localization, classification and duplicate proposals together, so it cannot
attribute individual errors to the detector or to how the expert handles uncertain evidence.

**Does routing preserve the original capability?** On the two standard templates, the router
chose the intended expert for all 8,000 questions. Every routed answer matched the corresponding
standalone expert, and all 4,000 counts matched the previously published counter predictions.

**Why compare jointly?** When exactly one requested colour was absent, the comparison expert
answered 98.00% of 1,200 questions correctly. Applying the counting rule independently to each
colour achieved 45.75%. Independent counts can credit the same detection to both colours.

**How sensitive is the router to wording?** It selected the correct expert and ordered arguments
for 27 of 30 additional author-written templates and 132 of 135 generated templates. Correcting
one mislabeled generated template raised the latter result to 133 of 135.

[Experiment details](programmed_experts/README.md) · [Metrics and confidence intervals](programmed_experts/results_test.json) · [Predictions](programmed_experts/predictions_test.csv) · [Wording audit](programmed_experts/results_wordings_audit.json)

## Visual counting

The counting experiments study a single operation in detail. Several detections
can describe the same object, and two nearby objects can look like duplicates. This makes counting a
useful test of what the pretrained model must supply and what a programmed algorithm can resolve.

![Two COCO examples showing the image, OWLv2 match scores, and boxes retained by the programmed counter](figures_handwritten/fig2_pipeline.png)

*The frozen detector supplies candidate boxes. The transformer decides which ones to count.
The second example misses two of six laptops.*

The [frozen OWLv2 detector](encoder_handwritten_counter/detector.py) produces 3,600 proposals per
image for the requested category. Each proposal carries a match score, a box centre, a width, and a
height. In the [one-pass transformer](encoder_handwritten_counter/write_weights.py), eight attention
heads compare nearby proposals at different spatial scales. A ninth finds the highest score in the
image. The remaining layers reject weak or duplicate proposals and count the survivors.

The [looped transformer](encoder_looped_counter/README.md) revisits undecided proposals.
Suppose A suppresses B, and B would suppress C, but A and C are far apart. The one-pass rule can
discard both B and C. The loop keeps A and C because only a retained proposal can eliminate another.

### Results

**On 2,776 COCO questions, the one-pass transformer matched its reference algorithm 2,775 times
and matched the human answer 2,048 times.** The first comparison measures whether the weights
implement the rule. The second measures how well the detector and rule solve the task together.

| Method | COCO macro-F1 (%) | Synthetic macro-F1 (%) |
|---|---:|---:|
| [Programmed looped ViT operating on pixels](handwritten_vit_looped/README.md) | 2.3 | 100.0 |
| [OWLv2 + programmed one-pass counter](encoder_handwritten_counter/README.md) | 35.0 | 86.0 |
| [OWLv2 + programmed looped counter](encoder_looped_counter/README.md) | 35.0 | 80.9 |
| OWLv2 + greedy non-maximum suppression | 36.2 | 87.3 |
| Qwen3-VL-8B-Instruct | 39.8 | 56.5 |
| Qwen3-VL-4B-Instruct | 39.0 | 41.2 |
| Qwen3-VL-2B-Instruct | 37.0 | 42.7 |
| InternVL3_5-8B-HF | 39.6 | 76.9 |
| InternVL3_5-4B-HF | 40.9 | 63.1 |
| InternVL3_5-1B-HF | 33.4 | 44.9 |

Macro-F1 gives each true count equal weight. The COCO evaluation covers 1,388 photographs with
two questions each and counts from 1 to 9. The synthetic evaluation covers 4,000 coloured-square
images from the `distractor_load_v2` test split with counts from 0 to 9.

- **What does perception contribute?** The pixel-based transformer counts connected regions of a
  specified colour. It solves the synthetic task but cannot identify categories such as laptops.
  OWLv2 supplies category-specific evidence on photographs.
- **What does looping contribute?** The one-pass counter and greedy baseline use settings selected
  on 800 COCO training photos. The looped counter uses settings selected on 5,000. With
  [matched settings](encoder_looped_counter/results_test.json), the looped network differs from the
  one-pass reference rule on five COCO questions and none of the 4,000 synthetic images.
  The synthetic gap in the table comes from calibration.

[Scores and confidence intervals](encoder_handwritten_counter/results_f1.json) · [Calibration experiments](coco_tuned/README.md) · [Figures and captions](figures_handwritten/README.md)

## From Weight Editing to Weight-Space Programming

We began by asking whether editing InternVL3.5-1B could recover counts already encoded in its
activations. The gains depended on fitting a readout. We then asked whether we could specify the
algorithm in advance and construct a transformer that executes it.

The [first ViT](handwritten_vit/README.md) counted shapes on a grid. The [looped ViT](handwritten_vit_looped/README.md)
extended this approach to connected regions with holes and nested objects. For photographs, we
paired a pretrained detector with a separate transformer that operates on box proposals.

[InternVL study and results](INTERNVL.md) · [Experiments without fitted readers](faithful/README.md) · [Related work and error analysis](NOVELTY_REVIEW.md)

## Open research questions

- **Sequential composition.** Can a router reuse the same frozen counting expert twice and pass
  the two counts to a separate comparator? The current model selects one complete expert per question.

- **Portability.** Can the same programmed network work with a different pretrained model?
  A direct test would hold the weights fixed, then measure how much performance changes when
  only the input scores are recalibrated.
- **Precision.** When do small numerical errors change a discrete decision?
  In [one COCO example](NOVELTY_REVIEW.md#a-single-photograph-separates-two-errors), replacing the
  approximation of squared coordinates with exact arithmetic restored agreement with the rule.
  The rule still overcounted the plants.
- **Generality.** Can the same interface support other operations, such as ranking objects by size
  or determining which objects lie inside a region? These tasks would test whether a single
  perception model can support several independently programmed algorithms.

## Reproduce the experiments

From the repository root, check the stored MoE predictions, grid labels, scores, wording audit,
and checkpoint hashes using Python’s standard library. This read-only check requires no GPU.

```bash
python programmed_experts/verify.py
```

The [reproduction guide](REPRODUCE.md) covers installation, datasets, and the counting studies.
For a full MoE rerun, follow the [expert verification instructions](programmed_experts/README.md#reproduce)
to reconstruct the weights, regenerate detections and run inference. The InternVL experiments
require the parent project and its checkpoints.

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

For the software, cite [Weight-Space Composition](CITATION.cff). For the visual counting study, use the following reference.

**Ahmed Oumar El-Shangiti** (2026). [*Weight-Space Composition*](blog_handwritten_vit/index.html).

[Blog citation (BibTeX)](blog_handwritten_vit/citation.bib) · [Software citation (CFF)](CITATION.cff)

```bibtex
@misc{elshangiti2026handwritten,
  title        = {{Weight-Space Composition}},
  author       = {Ahmed Oumar El-Shangiti},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://github.com/ahmedoumar/weight-space-composition/blob/main/blog_handwritten_vit/index.html}},
  note         = {Blog post}
}
```

## License

[MIT + No Capture License (MITNC-1.1)](LICENSE)
