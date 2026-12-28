# A looped vision transformer that counts, with every weight written by hand

The follow-up to [`../handwritten_vit`](../handwritten_vit/README.md), built to remove its limits. All weights are set
by the formulas in `write_weights.py`: no training data, no loss, no gradients, no fitting. The loop is borrowed from
[LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP).

| | first version | this version |
|---|---|---|
| smallest object / gap | 4 px / 4 px | 1 px / 1 px |
| shapes | no holes | any, including rings and objects inside rings |
| colours | red, blue, black on white | 11 named colours on any of the 11 as background |
| image size | 320 × 320 | any height and width up to 512 |
| largest answer | 40 | 1,000 |
| question | colour id | the question's words |
| parameters (nonzero) | 277,585 (3,082) | 4,333,417 (28,083) |

```bash
python write_weights.py                                    # writes weights.pt
python evaluate.py --split test --only distractor_load_v2  # one dataset; leave out --only for all four
python evaluate.py --stress                                # random scenes
```

On an A40, a 320 × 320 image takes about 0.02-0.04 s in batches of 50.

## Algorithm

[Levialdi's shrinking rule](https://doi.org/10.1145/361237.361240) (1972). With r, d, g the pixels to the right, below
and diagonally below-right of pixel a, every loop sets

> a ← 1 if (a and (r or d or g)) or (r and d), else 0

Each object, whatever its shape, shrinks to one isolated pixel and then vanishes, without merging or splitting. The
network counts isolated pixels over all loops.

| part | what its weights do |
|---|---|
| word embedding | a colour word carries its RGB value; all other words are ignored |
| patch embedding | copies the 8 × 8 pixels of the patch |
| setup block 1 | attention copies the asked RGB to every patch; the MLP computes each pixel's colour distance |
| setup block 2 | MLP turns distance into a 0/1 mask (its attention is zero) |
| loop block | 8 heads fetch the touching pixels of the 8 neighbour patches; the MLP applies the rule and adds isolated pixels to the count |
| readout block + head | uniform attention gives count/T and 1/T for T tokens; logit(n) = 2n·count/T − n²/T peaks at n = count for any image size |

The loop stops when the state no longer changes. The number of loops grows with the largest object (width + height).
`model.py` reuses the loop's attention pattern while queries and keys are unchanged. This is for speed only: in a check
on 10 images the logits were identical with and without it.

## Results

Test split of the repo datasets, using their own question strings:

| test set | correct |
|---|---:|
| distractor_load_v1/clean | 500 / 500 |
| distractor_load_v1/fixed_total | 500 / 500 |
| distractor_load_v1/load | 500 / 500 |
| distractor_load_v1_confirm/clean | 500 / 500 |
| distractor_load_v1_confirm/fixed_total | 500 / 500 |
| distractor_load_v1_confirm/load | 500 / 500 |
| distractor_load_v2/d0 | 1,000 / 1,000 |
| distractor_load_v2/d1 | 1,000 / 1,000 |
| distractor_load_v2/d2 | 1,000 / 1,000 |
| distractor_load_v2/fixed_total | 1,000 / 1,000 |
| distractor_load_v2_confirm/d0 | 1,000 / 1,000 |
| distractor_load_v2_confirm/d1 | 1,000 / 1,000 |
| distractor_load_v2_confirm/d2 | 1,000 / 1,000 |
| distractor_load_v2_confirm/fixed_total | 1,000 / 1,000 |

Random scenes, 200 each. Unless the name says otherwise: rectangles of 12-60 px at free positions, gaps down to 1 px,
random colours from all 11 on a random background colour.

| scene | accuracy | MAE | largest count |
|---|---:|---:|---:|
| 11 colours, any background, gaps down to 1 px | 100.0% | 0.00 | 7 |
| objects 1-3 px wide, gaps down to 1 px | 100.0% | 0.00 | 17 |
| rings | 100.0% | 0.00 | 6 |
| rings with an object inside | 100.0% | 0.00 | 12 |
| up to 2,500 small objects in all (counts to ~300) | 100.0% | 0.00 | 263 |
| image 512 x 512 | 100.0% | 0.00 | 8 |
| image 201 x 333 | 100.0% | 0.00 | 6 |
| random tangled blobs, truth from flood fill | 100.0% | 0.00 | 930 |
| photo-like colour gradients, truth from flood fill | 100.0% | 0.00 | 597 |
| pixel noise, sigma 10/255 | 100.0% | 0.00 | 7 |
| pixel noise, sigma 20/255 | 75.0% | 1.83 | 6 |
| JPEG 90, red/blue/black on white, gap >= 4 | 100.0% | 0.00 | 15 |
| JPEG 90, 11 colours, any background, gap >= 4 | 97.5% | 0.18 | 6 |

## Zero-shot on real photos (COCO): it fails

`evaluate_coco.py` asks the repo's frozen COCO val2017 questions (`scripts/coco_transfer`: 1,388 photos, 2,776 questions
such as "How many people are in this image?", true counts 1-9) with the weights unchanged. The VLM rows are the repo's
stored seed-42 predictions of the models before fine-tuning.

| | macro-F1 | accuracy | MAE |
|---|---:|---:|---:|
| this network, photos at 320 px | 2.3% | 1.5% | 110.8 |
| this network, best of 11 colours × 3 sizes, picked on this test ("white", 32 px) | 6.7% | 15.5% | 1.8 |
| 6 VLMs, not fine-tuned (range) | 33.4-40.9% | 74.9-80.4% | 0.36-0.47 |

Macro-F1 averages the F1 score of each true count, so every count weighs the same.

The questions contain no colour word. The network then reads the asked colour as (0, 0, 0), so it counts black regions
and gives the same answer whatever object is named (checked at 32, 64 and 128 px: identical to asking for "black").
Its correlation with the true count is at most 0.11 in every setting run on all photos. A larger image makes it worse,
because it shows more specks.

The counting steps are not what breaks. On samples of 50-100 photos (black at 320 px; black, white, gray and
orange at 128 px) the network agreed with a plain flood-fill count of the matching regions in all 450 comparisons.
(This check first exposed a bug: the colour cutoff was too soft, so borderline pixels got values between 0 and 1. The
cutoff was made steeper and every result here was rerun with the final weights.)
What is missing is recognition: nothing in the weights knows what a person or a car looks like. All settings are in
`results_coco.json`.

## Limits that remain

- **Touching objects of one colour count as one**, also when they touch only at a corner.
- **The noun is ignored.** "How many red squares" counts red objects of any shape.
- **Flat colours only.** A pixel must be within 0.25 (summed over RGB, 0-1 scale) of the named colour. Strong noise
  creates stray pixels that count as objects. This is the price of counting 1 px objects. Shading, texture and
  natural photos are out of reach.
- Questions must name exactly one of the 11 colours. Images go up to 512 px a side and answers up to 1,000.
- As before, the rules of the task were written in, so this is not a fair comparison with trained VLMs.
