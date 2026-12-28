# Both hand-written networks with weights fixed for COCO

Question: how far can the weights alone be pushed on COCO, without gradients and without using the test set?
**Answer: hardly at all with the encoder, and without an encoder only by guessing from the noun.**

| frozen COCO val2017 test (2,776 questions) | macro-F1 before | macro-F1 now | accuracy now |
|---|---:|---:|---:|
| encoder + hand-written counter | 35.0 | 35.2 [32.1-38.4] | 74.0% |
| encoder + standard NMS, tuned the same way | 36.2 | 37.0 [33.5-40.4] | 74.9% |
| hand-written, no encoder | 2.3 | 12.9 [12.0-13.8] | 54.6% |
| the same network, shown a blank image | | 11.3 [10.5-12.2] | 66.2% |
| 6 VLMs, not fine-tuned | | 33.4-40.9 | 74.9-80.4% |

- **With encoder:** the change is +0.2 points [-2.5 to 3.1], so no measurable gain. On the tuning photos it was +2.8.
- **Without encoder:** +10.5 points, but nearly all of it comes from the word in the question. The weights store how often each
  count occurs for each noun in COCO ("sheep" usually means many, "bed" one). The photo adds 1.6 points [0.9 to 2.3] over a
  blank image. This is a guess from language statistics, not counting.

## What was changed

- `with_encoder.pt`: same network as `../encoder_handwritten_counter`. The score cutoff is now 0.8 × best score − 0.9 (was
  best − 0.75) and the floor −2.5 (was −4). The width stays 0.4.
- `no_encoder.pt`: same looped network as `../handwritten_vit_looped`, with 80 noun words, a wider residual stream and a new
  readout: log P(count | noun) + log P(gray-region bin | count) + one bias per count. It no longer answers colour questions.

The original weights in the other two folders are untouched, so the synthetic results still belong to them.

## Rules followed

- Every number was set on COCO train2017 photos (5,000 for the encoder counter; for the other network 4,000, plus noun
  frequencies from the train annotations). Grid and coordinate search and counting tables, no gradients.
- Both weight files were frozen before the test, and each was run on it once. The same test had been used once before, for the
  previous weights.
- 1,000 train photos were held out. They were looked at while comparing designs, so they are not a clean second test. On them the
  encoder counter went from 36.3 to 36.4, and the other network scored 12.9 (a noun-only table: 12.6).

## Tried and dropped (on train photos)

Objectness, scores of competing object names, box shape in the duplicate rule, a smooth size scale: no consistent gain. Richer
read-outs (several cutoffs combined, noun statistics on top of the encoder's count) reached 45 on the photos they were set on
but 34-40 on others. With COCO's true boxes the counter reaches 87, so better counting on photos needs a better encoder.

## Reproduce

```bash
source ../encoder_handwritten_counter/env.sh        # needs its /tmp caches (detector.py dev, test)
python3.11 prepare_train.py; python3.11 cache.py train; python3.11 search.py
python3.11 with_encoder.py build; python3.11 no_encoder.py build
python3.11 with_encoder.py test;  python3.11 no_encoder.py test;  python3.11 report.py
```
