# Weight-Space Composition

🚧 *Work in progress*

**Can a pretrained model and a neural network programmed by hand solve a task together?**

Weight-Space Composition investigates how to combine capabilities learned from data with algorithms
specified directly in neural network weights. We study where to connect the two components, how
faithfully the programmed network executes its algorithm, and how errors in either component affect
the final answer.

[Visual counting](#visual-counting) · [Results](#results) · [Programmed experts](#programmed-experts) · [Reproduction](REPRODUCE.md) · [Citation](#cite-this-work) · [License](LICENSE)

## Research approach

1. **Define the interface.** Choose what evidence the pretrained model passes to the programmed network.
   Make that evidence explicit so the same inputs can be replayed across experiments.
2. **Write the algorithm into weights.** Express the operations as attention projections, feed-forward
   layers, and a readout. Keep the pretrained model frozen and document any settings selected from data.
3. **Test the two components separately.** Compare the network with a reference implementation on
   identical inputs. Then compare the system's answers with ground truth. Substituting annotated inputs
   for model predictions helps identify which errors persist when perception improves.

## Visual counting

Our first application asks how many objects of a given category appear in an image. Several detections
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

## Results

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
  [matched settings](encoder_looped_counter/results_test.json), looping changes only five COCO
  answers and none of the 4,000 synthetic answers. The synthetic gap in the table comes from calibration.

[Scores and confidence intervals](encoder_handwritten_counter/results_f1.json) · [Calibration experiments](coco_tuned/README.md) · [Figures and captions](figures_handwritten/README.md)

## Programmed experts

Can one frozen detector support two tasks without changing an existing counting circuit?
A [question-level mixture of experts](programmed_experts/README.md) uses a programmed router
to select a counting or comparison expert and pass it the requested colour scores.
Only the selected expert runs. Both use the same OWLv2 detections.

| Task on 4,000 synthetic images | Correct | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Count squares of one colour | 3,396 | 84.90% | 86.02% |
| Decide whether one colour outnumbers another | 3,954 | 98.85% | 98.85% |
| Baseline for comparison using two independent counts from the reference rule | 3,281 | 82.03% | 81.63% |

**Routing preserved every standalone answer.** With two standard question templates, the router
selected the intended expert for all 8,000 questions. All 4,000 counts matched the original
counter. The comparison expert assigns each detection to a single colour before counting.
Its largest gain over independent counting came when one requested colour was absent.

Different wording can change which colour the router selects. It chose the right expert
and ordered arguments for 27 of 30 additional author-written templates and 132 of 135
generated templates under their original labels. The [wording audit](programmed_experts/README.md#does-routing-survive-different-wording)
documents an incorrect generated label.

[Implementation](programmed_experts/model.py) · [Weight construction](programmed_experts/write_weights.py) · [Results](programmed_experts/results_test.json) · [Verification](programmed_experts/README.md#reproduce)

## From Weight Editing to Weight-Space Programming

We began by asking whether editing InternVL3.5-1B could recover counts already encoded in its
activations. The gains depended on fitting a readout. We then asked whether we could specify the
algorithm in advance and construct a transformer that executes it.

The [first ViT](handwritten_vit/README.md) counted shapes on a grid. The [looped ViT](handwritten_vit_looped/README.md)
extended this approach to connected regions with holes and nested objects. For photographs, we
paired a pretrained detector with a separate transformer that operates on box proposals.

[InternVL study and results](INTERNVL.md) · [Experiments without fitted readers](faithful/README.md) · [Related work and error analysis](NOVELTY_REVIEW.md)

## Open research questions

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

The [reproduction guide](REPRODUCE.md) covers installation, weight construction, datasets, and evaluation.
To recompute the original comparison from saved predictions using Python and NumPy, run the
following command from the repository root. It requires no GPU or COCO download and rewrites
`encoder_handwritten_counter/results_f1.json`.

```bash
python encoder_handwritten_counter/f1.py
```

The [matched comparison](encoder_looped_counter/README.md) has a separate evaluation script.
The InternVL experiments require the parent project and its checkpoints.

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
