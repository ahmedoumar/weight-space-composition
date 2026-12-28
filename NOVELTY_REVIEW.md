# The Arithmetic of Vision
## What is new about programming a counter for a frozen detector?

Research note for the blog • 28 December 2026

**Recommended claim.** We wrote the weights of a transformer that turns a frozen open-vocabulary detector's proposals into a count. Its attention heads compare competing boxes at eight spatial scales. We can check the network against a separately implemented algorithm, then ask how often that algorithm gives the right answer about the photograph.

The distinction between **executing the rule** and **answering the question** is the most useful result. It makes a failure interpretable even when the end-to-end answer is wrong. A detector can miss an instance, the rule can suppress a real neighbour, or the network can depart from the rule. Each failure requires a different intervention.

### Scope and terminology

This is a targeted review of public papers, preprints, project pages and software, using web and arXiv full-text search. Search families included weight-space programming with frozen encoders, detector heads, merging, grafting and composition, compiled transformer injection, visual connected components, counting from proposals, neural and parallel suppression, and prompts with absent targets. Several of the closest WSP results are recent preprints. I found no exact precedent for the combined detector-to-count construction below. The search cannot establish universal priority.

In [detector.py](encoder_handwritten_counter/detector.py), the pretrained [OWLv2](https://arxiv.org/abs/2306.09683) vision, text, classification and box prediction machinery produces detections. The question's target noun is supplied by the dataset. The counter consumes one match logit and four box coordinates per proposal. The detector's separate objectness score is cached but unused by this counter. There is no learned connector or joint parameter update.

**Model composition** describes this system precisely. [Deep Model Fusion](https://arxiv.org/abs/2309.15698) covers fusion of parameters or predictions. [Evolutionary Optimization of Model Merging Recipes](https://arxiv.org/abs/2403.13187) also covers combinations in data-flow space, so merging has broader meanings than weight averaging. [Model stitching](https://arxiv.org/abs/2106.07682) typically connects internal layers through a learned transformation. Here a complete detector feeds a new algorithmic head through ordinary outputs. Serializing both in one checkpoint would leave that scientific claim unchanged.

### Closest work and the remaining distinction

| Precedent | What it establishes | What remains distinctive here |
|---|---|---|
| [NS-VQA](https://arxiv.org/abs/1810.02338) and [ViperGPT](https://arxiv.org/abs/2303.08128) | Learned perception can supply structured evidence to explicit reasoning or Python programs. | The downstream rule runs as attention, ReLU layers and an integer readout. |
| [Zhang, Hare and Prügel-Bennett, ICLR 2018](https://arxiv.org/pdf/1802.05766) | The closest functional predecessor. A neural module takes boxes and attention scores, handles overlapping proposals and predicts a count. Its piecewise-linear functions are learned. | A specified score-and-distance rule determines the transformer weights analytically. The program provides a reference output for each question. |
| [Hu et al., Relation Networks for Object Detection](https://arxiv.org/abs/1711.11575) | Object relations and geometry already support learned duplicate removal through attention-like operations. | Eight explicitly constructed query-key comparisons implement spatial competition at different box sizes. |
| [YOLACT's Fast NMS](https://arxiv.org/abs/1904.02689) and [Cluster-NMS](https://arxiv.org/abs/2005.03572) | Parallel suppression, over-suppression and iterative correction have precedents. NMS means non-maximum suppression. | A directed, score-dependent centre-distance test replaces the usual overlap test. Both one-pass and recurrent decisions are written into transformer weights. The distinction lies in the comparison rule and its implementation. |
| [Training-Free Object Counting With Prompts](https://arxiv.org/abs/2307.00038) and [CountGD](https://arxiv.org/abs/2407.04619) | SAM-based counting without task training and adapting open-vocabulary detection to counting both predate this work. | The contribution is the inspectable construction of the decision process. These papers use different benchmarks and are not direct numerical baselines. |
| [Tracr](https://arxiv.org/abs/2301.05062) and [Tracr-Injection](https://arxiv.org/html/2505.10719v1) | Algorithms can be compiled to transformer weights and distilled into a pretrained language model, including character counting. | Here a separate analytically specified transformer operates on real-valued proposals without distillation. |
| [Sparks of WSP](https://rikiyat.github.io/blog/weight-space-programming/) and [Looped WSP](https://arxiv.org/abs/2612.41432) | Writing weights and repeating a programmed transformer block are established ideas. | The visual algorithms and their evaluation against explicit references are the contribution. Distinguish authorship of the algorithm, code and weights when reporting any LLM involvement. |
| [Gradient-Free Few-Shot Adaptation of Vision Models](https://arxiv.org/abs/2611.28105) and [Closed-Form, LLM-Written Classifiers on a Frozen Encoder](https://arxiv.org/abs/2611.33972) | The former writes new class weights for a frozen COCO detector. The latter fits classification heads on frozen RoBERTa. | This head computes relations across a set of detections using a prescribed geometric rule. |
| [WeightCode](https://arxiv.org/html/2611.25476v1) and [Don't Train It, Write It](https://arxiv.org/abs/2611.28483) | Programs can install computations inside pretrained networks. Preserving original parameters while adding programmed components also has precedents. | The current detector is untouched. A future internal installation would need to demonstrate what it adds beyond an external head. |
| [Mind the Prompt](https://arxiv.org/abs/2409.15953) and [Does It Really Count?](https://arxiv.org/abs/2605.02752) | Counting metrics can conceal weak grounding of a text query in a scene. | The existing paired questions permit a stronger diagnostic. Absent-category controls are still needed. |

### How the construction works

For candidate i, the target rule keeps it if it passes the absolute and relative confidence thresholds and no rival j wins the following comparison.

```
score[j] − score[i] > squared_distance(centre[j], centre[i]) / (width × scale[i])²
```

For a fixed scale, expanding the square leaves a dot product, a rival-specific term and a term constant across rivals. The constant can be dropped when ranking rivals. That is why an ordinary attention head can implement the search. Eight heads handle box sizes rounded up to powers of two. A ninth reads the image-wide maximum score. The MLPs test the conditions, and a uniform attention layer aggregates the survivors. The integer readout has classes 0 through 100. See [weight construction](encoder_handwritten_counter/write_weights.py) and [network](encoder_handwritten_counter/model.py).

A finite softmax, approximate squaring, thresholds and numerical precision matter. The original head runs in float64. Agreement on observed answers measures output fidelity. It cannot establish correctness for every input or every retained box. The reference also uses a small comparison tolerance. A count can agree even if the retained sets differ.

The [looped version](encoder_looped_counter/write_weights.py) distinguishes undecided, retained and discarded proposals. A discarded rival cannot suppress another proposal. In a three-box chain A beats B and B beats C, while A does not beat C. One pass can return only A. The loop can recover A and C. This is the clearest illustration for the blog. [The experiment](encoder_looped_counter/README.md) reports only five changed COCO answers at matched settings, zero fixes and one regression. The theoretical failure mode was real but rarely decisive in these data.

### What the evidence supports

| Condition | COCO accuracy | Macro-F1 on a 0–100 scale |
|---|---:|---:|
| Original programmed head | 73.8% | 35.0 |
| Original greedy NMS baseline | 76.0% | 36.2 |
| Retuned one-pass head | 74.0% | 35.2 |
| Retuned greedy NMS baseline | 74.9% | 37.0 |
| Looped head at the retuned settings | 73.9% | 35.0 |

Sources include the [original results](encoder_handwritten_counter/README.md), [retuning study](coco_tuned/README.md) and [matched loop comparison](encoder_looped_counter/results_test.json). The original three settings came from 800 COCO training photos. The later settings used 5,000. The detector was pretrained. Describe this as **no gradient training of the counter**, with dataset calibration disclosed. All 2,776 questions ask about present categories. Always answering one achieves 69% accuracy. The reported 97.2% with ground-truth boxes uses different training photos, so subtracting the two accuracies cannot identify the detector's causal error contribution.

**Additional diagnostic from saved predictions.** Group the two rows per image by the prefix of the question ID. Restrict to images whose two true answers differ and require both answers to be exact. This gives 596 photographs out of 1,388. The [original head](encoder_handwritten_counter/predictions_test.csv) gets 201/596 (33.7%). The [retuned head and greedy NMS](coco_tuned/predictions_with_encoder.csv) get 207/596 (34.7%) and 218/596 (36.6%). The [looped head](encoder_looped_counter/predictions_test.csv) gets 207/596. A method giving the same answer for both nouns cannot pass any pair. This exploratory metric is stricter than per-question accuracy and does not by itself eliminate noun priors.

### What to do next

1. **Audit the same images at three levels.** Compare transformer versus reference on retained proposal IDs, reference versus human counts with detector boxes, then reference versus human counts with annotated boxes. Specify how scores are assigned to annotated boxes. Report misses, spurious detections and over-suppression separately. Use a new held-out split for confirmatory claims.
2. **Test portability.** Freeze the weights, including thresholds, before applying them to a second detector exposing comparable scores and boxes. Report unchanged transfer separately from score recalibration. Compare with greedy NMS, the plain rule and a learned head using the same proposals and development budget. Include absent targets, crowded scenes and changed nouns. Bootstrap by photograph.
3. **If pursuing model merging**, install the circuit into a compatible shared network, specify the parameter transformation and show preservation of detection outputs alongside counting fidelity. Compare with the external head on precision, memory and latency. A new file format or an attached module alone provides little evidence of a new merging method.

### Suggested blog opening

*Can you teach a detector to count by writing the weights yourself? We gave a frozen detector a transformer whose attention heads compare competing boxes. Across 2,776 questions the transformer disagreed with our counting program once. It disagreed with the human answer 728 times. Understanding that gap tells us where a counting system can fail even when it runs the intended algorithm.*


### A single photograph separates two errors

Using the cached OWLv2 logits and boxes, I independently sorted proposals, applied each head's thresholds and evaluated the squared-distance inequality in float64 with the repository's 1e-6 tolerance. For the looped rule I visited proposals in descending score order and allowed only survivors to suppress weaker boxes. Each reference differed from its respective saved network predictions on the same single question, `482100_64`, asking for potted plants.

| Head | Original network | Reference | Network with exact squared norms | Annotated |
|---|---:|---:|---:|---:|
| Original one-pass | 11 | 10 | 10 | 5 |
| Looped | 8 | 7 | 7 | 5 |

The first MLP approximates squaring with 512 linear segments per coordinate. On this image a rival's advantage over the eighth-ranked candidate is approximately 0.0000983 under exact geometry. The approximation changes the winning proposal. In a diagnostic intervention on the top 300 proposals, I replaced only residual coordinate 4 after the first block with the sum of the squares of coordinates 1 and 2. Both networks then returned their respective reference answers. No weights or predictions were saved by the intervention. This tests the cause of the discrepancy on this example. It leaves substantial error relative to the annotation. The two rows use different calibration settings and cannot isolate the benefit of looping.

To reproduce the intervention, run this from each of `encoder_handwritten_counter` and `encoder_looped_counter` with the test cache produced by [the reproduction instructions](REPRODUCE.md).

```python
import torch
import model

d = torch.load("/tmp/coco_train_dev/owlv2_test.pt", weights_only=True)
i = d["id"].index("482100_64")
scores, ids = d["logit"][i].topk(300)
x = torch.cat([scores[:, None], d["box"][i, ids]], dim=-1)[None]
m = model.Counter() if hasattr(model, "Counter") else model.LoopedCounter()
m.load_state_dict(torch.load("weights.pt", weights_only=True))

def exact_norm(module, inputs, out):
    out[..., 4] = out[..., 1:3].square().sum(-1)
    return out

with torch.inference_mode():
    print(m(x).argmax().item())
    block = m.blocks[0] if hasattr(m, "blocks") else m.setup[0]
    hook = block.register_forward_hook(exact_norm)
    print(m(x).argmax().item())
    hook.remove()
```

The recurrent suppression procedure also has a useful theoretical comparison in [Accelerating Non-Maximum Suppression](https://arxiv.org/html/2409.20520v1). Every winning edge goes from a higher to a lower score, so the directed graph has no cycle. The interesting implementation question is how a finite-precision transformer realizes the decisions in that graph.


**Verification scope.** I reran both PyTorch heads on the cached OWLv2 test outputs. The original used all 3,600 proposals and the looped evaluator used its top 300 with the cutoff check. Each reproduced all 2,776 saved predictions and agreed with its own reference on 2,775. The one-pass head was correct on 2,048, the looped head on 2,052 and the original greedy NMS on 2,110. The detector was not rerun from raw photographs. For the original settings, at most 46 proposals passed the score filters on any test question.
