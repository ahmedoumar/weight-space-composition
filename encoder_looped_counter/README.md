# Encoder + looped hand-written counter

The counter of `../encoder_handwritten_counter` drops a patch if *any* stronger patch nearby beats it, even one that is itself
dropped as a duplicate. This version loops instead: patches that nobody beats are kept, patches beaten by a *kept* patch are
dropped, and one shared block repeats this until nothing changes. All weights are set by formula (`write_weights.py`; 107,771
parameters, 3,859 nonzero), no gradients.

**Result: the loop works, but these images do not need it.** Same settings for both counters:

| macro-F1 | looped | one pass | answers changed |
|---|---:|---:|---:|
| COCO val2017 test (2,776 questions) | 35.0 [31.9-38.2] | 35.2 [32.1-38.4] | 5 (0 fixed, 1 broken) |
| synthetic `distractor_load_v2` test (4,000 images) | 80.9 [79.2-82.3] | 80.9 | 0 |
| synthetic, earlier settings (rule in plain code) | 86.0 | 86.0 | 0 |

- **The loop does its job** (`test_loop.py`): on artificial chains of 3, 5, 8 and 12 overlapping patches it counts 2, 3, 4 and 6,
  where the one-pass counter says 1 each time. In 400 random crowds the two rules differ on 185.
- On real encoder outputs such chains hardly occur, so 3-5 loops are enough.
- Settings (width 0.4, cutoff 0.8 x best score - 0.9, floor -2.5) come from 5,000 COCO train photos (`search.py`). The one-pass
  counter's search picked the same ones. They suit the synthetic images less than the earlier settings (80.9 against 86.0).
- The network matches the looped rule on 2,000/2,000 train, 4,000/4,000 synthetic, 2,775/2,776 COCO test questions and 398/400
  random crowds.
- When only other colours are present, it answers 0 correctly in 53 of 300 images (earlier settings: 0 of 300). This comes from the
  higher floor, not from the loop: the one-pass counter with the same settings gets the same 53.

```bash
source ../encoder_handwritten_counter/env.sh        # needs the /tmp caches of the two sibling folders
python3.11 search.py; python3.11 write_weights.py; python3.11 evaluate.py check; python3.11 test_loop.py
python3.11 synthetic.py cache; python3.11 synthetic.py test; python3.11 evaluate.py test; python3.11 report.py
```
