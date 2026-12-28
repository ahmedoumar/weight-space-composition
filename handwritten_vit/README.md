# A vision transformer that counts, with every weight written by hand

A 3-layer ViT answers "How many {red, blue, black} squares are in this image?" on this repo's 320 × 320 grid images.
Its weights are set by the formulas in `write_weights.py`: no training data, no loss, no gradients, no fitting.
Inspired by [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) and
[LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP). This is a standalone network, unlike the parent folder's study,
which edits InternVL3.5-1B.

```bash
python write_weights.py               # writes weights.pt (under a second of maths)
python evaluate.py --split test       # repo datasets -> results_test.json
python evaluate.py --stress           # new random scenes -> results_stress.json
```

## Network (`model.py`)

One question token (the asked colour) + 400 patches of 16 px; width 88, 4 heads, 3 blocks, ReLU MLPs of 144 units,
softmax attention, learned-style position table, linear head over the answers 0-40. 277,585 parameters, 3,082 nonzero.
It departs from a standard ViT in having no LayerNorm, and the question is a colour id rather than text.

## Algorithm

Two squares can be 4 px apart, which is less than a patch, so "one patch = one object" does not work. The network
samples each colour's mask every 4 px and uses the Euler characteristic:

> objects = points on − left-right pairs on − up-down pairs on + full 2 × 2 blocks

This holds for separate objects without holes, whatever their size, position or shape.

| part | what its weights do |
|---|---|
| patch embedding | 16 sampled pixels × 3 colour masks (red = R−G, blue = B−G, black = 1−R+G−B) |
| block 0 MLP | snaps each value to 0 or 1, so pixel noise does not add up (this block's attention is zero) |
| block 1 attention | three heads look exactly one patch left, up and up-left, and copy the touching samples; at the image edge they look at the question token, which reads as white |
| block 1 MLP | one AND neuron per pair and per 2 × 2 block; writes −pairs + blocks |
| block 2 attention | uniform attention sums everything into the question token |
| block 2 MLP | keeps only the asked colour's count |
| head | logit(n) = 2nx − n², whose argmax is the integer nearest to x |

## Results

The weights use no data, so all splits are unseen by them. Train and val images were used only to check the code. The
snapping block was added after the first stress run failed under noise. Test was run once, at the end.

| test set | correct | without neighbour heads |
|---|---:|---:|
| distractor_load_v1/clean | 500 / 500 | 0.0% |
| distractor_load_v1/load | 500 / 500 | 0.0% |
| distractor_load_v1/fixed_total | 500 / 500 | 0.0% |
| distractor_load_v1_confirm/clean | 500 / 500 | 0.0% |
| distractor_load_v1_confirm/load | 500 / 500 | 0.0% |
| distractor_load_v1_confirm/fixed_total | 500 / 500 | 0.0% |
| distractor_load_v2/d0 | 1000 / 1000 | 10.0% |
| distractor_load_v2/d1 | 1000 / 1000 | 10.0% |
| distractor_load_v2/d2 | 1000 / 1000 | 10.0% |
| distractor_load_v2/fixed_total | 1000 / 1000 | 10.0% |
| distractor_load_v2_confirm/d0 | 1000 / 1000 | 10.0% |
| distractor_load_v2_confirm/d1 | 1000 / 1000 | 10.0% |
| distractor_load_v2_confirm/d2 | 1000 / 1000 | 10.0% |
| distractor_load_v2_confirm/fixed_total | 1000 / 1000 | 10.0% |

"Without neighbour heads" zeroes the output of block 1 attention.

Stress scenes (1,000 each: up to 30 objects of random size at free pixel positions):

| scene | accuracy | MAE |
|---|---:|---:|
| rectangles 4-60 px, free positions, gap >= 4 | 100.0% | 0.00 |
| rectangles + discs + triangles, 12-60 px | 100.0% | 0.00 |
| expected to fail: rectangles with gaps down to 1 px | 91.6% | 0.10 |
| expected to fail: rectangles 2-3 px | 18.0% | 3.02 |
| expected to fail: rings (holes) | 10.7% | 4.69 |
| pixel noise, sigma 2/255 | 100.0% | 0.00 |
| pixel noise, sigma 10/255 | 100.0% | 0.00 |
| JPEG quality 90 | 90.7% | 0.12 |

## Limits

Most of these are removed in [`../handwritten_vit_looped`](../handwritten_vit_looped/README.md).

- Only pure red, blue and black on white. The colour masks are not valid for other colours.
- Objects must be at least 4 px wide, at least 4 px apart and without holes.
- Fixed 320 × 320 input; answers up to 40.
- The perfect score reflects that the rendering rules are known and were written into the weights. It is not a fair
  comparison with VLMs or LoRA fine-tunes, which have to learn the task from examples or handle general images.
