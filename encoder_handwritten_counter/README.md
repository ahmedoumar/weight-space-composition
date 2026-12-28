# Pretrained encoder + a small transformer whose counting weights are written by hand

Follow-up to [`../handwritten_vit_looped`](../handwritten_vit_looped/README.md), which got 1.5% on COCO photos because
it cannot recognise objects. Here a frozen pretrained encoder does the seeing, and a 4-block transformer with weights
set by formula does the counting. Nothing is trained: no gradients, no fitting. Three settings of the counter (score
floor, score margin, grouping width) were picked by grid search on 800 COCO *train* photos.

## Results

Macro-F1 is the F1 score of each true count, averaged over the counts, as in `scripts/coco_transfer/report_f1.py`. The VLMs
are not fine-tuned. Brackets are 95% intervals. Everything is in `results_f1.json` (`f1.py`).

| macro-F1 | COCO photos (2,776 questions) | synthetic squares (`distractor_load_v2` test, 4,000 images) |
|---|---:|---:|
| **OWLv2 Base + hand-written counter** | **35.0** [31.9-38.0] | **86.0** [84.9-87.0] |
| OWLv2 Base + ordinary greedy NMS | 36.2 [32.4-39.9] | 87.3 [86.3-88.1] |
| Qwen3-VL-8B / 4B / 2B | 39.8 / 39.0 / 37.0 | 56.5 / 41.2 / 42.7 |
| InternVL3.5-8B / 4B / 1B | 39.6 / 40.9 / 33.4 | 76.9 / 63.1 / 44.9 |
| hand-written network without an encoder | 2.3 [0.9-3.8] | 100 |

### COCO (frozen val2017 test, 1,388 photos, run once)

- Plain accuracy is 73.8%, NMS 76.0%, the VLMs 74.9-80.4%.
- In macro-F1 the counter is clearly below InternVL3.5-4B and Qwen3-VL-8B only; the intervals of the other four
  differences, and of the difference to NMS, include 0.
- **Most errors come from the encoder, not the counter.** Given COCO's true boxes on the 1,000 train photos, the counter's
  macro-F1 is 87.2. It is not perfect in crowds: accuracy is 100% at count 1 but 75% at 7-9, because it merges true objects
  that sit almost on top of each other.
- **What each condition adds** (`ablation.py`): without the score margin 5.8, without duplicate removal 33.8, full rule
  35.0. The gain from duplicate removal is not distinguishable from zero in macro-F1 (+1.2 [-1.7 to 4.1]).

### Synthetic images (`synthetic.py`; same prompt template, weights and settings, nothing re-tuned)

| macro-F1, test split | counter | NMS |
|---|---:|---:|
| distractor_load_v1 / confirm, clean | 99.6 / 97.0 | 88.8 / 84.9 |
| distractor_load_v1 / confirm, load | 89.8 / 90.2 | 88.5 / 88.4 |
| distractor_load_v1 / confirm, fixed_total | 91.3 / 90.7 | 90.2 / 90.8 |
| distractor_load_v2 / confirm, d0 (one colour) | 98.8 / 98.7 | 91.7 / 90.8 |
| distractor_load_v2 / confirm, d1 | 80.1 / 79.7 | 83.7 / 83.3 |
| distractor_load_v2 / confirm, d2 | 76.3 / 74.7 | 83.0 / 83.6 |
| distractor_load_v2 / confirm, fixed_total | 83.0 / 81.6 | 84.7 / 85.2 |

- **It cannot answer 0 when other squares are present**: 0 of 300 such v2 questions are right, for the counter and for NMS.
  It counts squares of the other colours instead. The VLMs get 59-100% of these. When the true count is at least 1, the
  counter gets 91.6% right.
- On the 13 random-scene tests of `../handwritten_vit_looped` (many colours, shapes, sizes, noise) it does poorly: at most
  42.7 macro-F1, where the network without an encoder gets 96-100 on all but strong noise (64.8).

## Why not SigLIP 2

SigLIP 2 Base (512 px) was tried first and failed the 200-photo check (`check_features.py`, `debug_features.py`):

| | result | 0.5 = guessing, 1 = perfect |
|---|---:|---|
| name the photo's objects (whole image) | 92% | share of true categories in the top 5 of 80, so the model is healthy |
| recognise which patches show the object | 0.85 | AUC, best of 14 ways to read the patches |
| tell neighbouring objects of one kind apart | 0.71 | AUC for touching patches, best of all layers and attention features |

Counting regions of its best patch map gives 48.0% accuracy on those photos (`siglip_count.py`); OWLv2 + counter gives 78.8%.

## The counter (`model.py`, `write_weights.py`; 102,825 parameters, 3,507 nonzero)

Input: one token for each of the encoder's 3,600 patches, holding a match score for the asked name and a box. Many
patches describe the same object, so a patch is counted only if

1. its score is above −4 and within 0.75 of the best score in the photo, and
2. no patch j has score_j − score > (distance between box centres)² / (0.4 × box size)².

| part | what its weights do |
|---|---|
| block 1 MLP | x² + y² of the box centre (piecewise linear) and the size octave of the box |
| block 2 attention | heads 1-8, one per size octave, find each patch's strongest nearby rival; head 9 finds the photo's best score |
| block 2 + 3 MLP | keep = 1 if no rival wins and both score conditions hold |
| block 4 attention + head | average over tokens, then the nearest whole number |

The network agrees with the same rule in plain code on 2,000 / 2,000 train and 2,775 / 2,776 test questions.

## Caveats

- OWLv2 is a detector: learning to separate objects was part of its training. Only the duplicate removal and counting
  are hand-written.
- Some OWLv2 versions were fine-tuned on LVIS, whose photos come from COCO. This was not checked for this checkpoint.
  It would mostly concern train2017 photos, but it means "zero-shot" should be read with care.
- Every question asks about an object that is present. The "within 0.75 of the best" condition profits from this: it
  almost always counts at least one (the answer was 0 only 3 times in 2,776). Without it, the rule reached 62% instead of
  74% on the tuning photos. It is not suited to "is there any ...?" questions, as the
  synthetic images show.

## Reproduce

```bash
source env.sh
python3.11 prepare_dev.py                                    # 1,000 COCO train photos -> /tmp/coco_train_dev
python3.11 check_features.py; python3.11 debug_features.py; python3.11 siglip_count.py      # SigLIP 2 check
python3.11 detector.py dev; python3.11 choose_settings.py    # encoder outputs, settings
python3.11 write_weights.py                                  # weights.pt
python3.11 evaluate.py dev; python3.11 true_boxes.py
python3.11 detector.py test; python3.11 evaluate.py test; python3.11 analyze.py; python3.11 ablation.py
python3.11 synthetic.py repo; python3.11 synthetic.py stress     # synthetic images, about 40 minutes together
python3.11 f1.py                                             # macro-F1 of everything
```

Run the encoders in full precision: half precision shifted some OWLv2 scores by more than 1.
