# Reproducing the hand-written counters

Every number and figure of the hand-written networks can be rebuilt from this repository. The test images, the COCO
questions and the VLMs' stored answers are in `inputs/`. COCO photos and the two pretrained encoders are downloaded.

**You need** Linux, Python 3.11, `curl`, `unzip`, and about 5 GB of disk space. The two networks without an encoder also run on
a CPU. The encoder needs an NVIDIA GPU (we used one A40).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
source encoder_handwritten_counter/env.sh
```

Each block below starts from the top folder. The scripts overwrite the stored result files, so `git diff` shows what
changed.

## 1. Without an encoder

```bash
cd handwritten_vit_looped
python3.11 write_weights.py                                    # the weights, a few seconds
python3.11 evaluate.py --split test --only distractor_load_v2  # 4,000 images
python3.11 evaluate.py --stress                                # random scenes
```

`handwritten_vit/` has the first, non-looped version, with the same commands (without `--only`).

## 2. COCO photos and encoder outputs

```bash
./get_coco.sh                                                  # 1.1 GB, checksums verified
cd encoder_handwritten_counter
python3.11 prepare_dev.py                                      # 1,000 COCO train photos
python3.11 detector.py dev; python3.11 detector.py test        # encoder outputs, about 10 minutes
cd ../handwritten_vit_looped
python3.11 evaluate_coco.py --side 320                         # the network without an encoder on COCO
```

Photos and encoder outputs go to `/tmp/dlv2_coco_42` and `/tmp/coco_train_dev`. The scripts expect them there.

## 3. Encoder and hand-written counter

```bash
cd encoder_handwritten_counter
python3.11 choose_settings.py; python3.11 write_weights.py     # settings from train photos only
python3.11 evaluate.py dev; python3.11 true_boxes.py
python3.11 evaluate.py test; python3.11 analyze.py; python3.11 ablation.py
python3.11 synthetic.py repo; python3.11 synthetic.py stress   # about 40 minutes together
python3.11 check_features.py; python3.11 debug_features.py; python3.11 siglip_count.py   # optional: the first try with SigLIP 2
```

## 4. Settings tuned on COCO, and the looped counter

```bash
cd coco_tuned
python3.11 prepare_train.py; python3.11 cache.py train; python3.11 search.py    # 5,000 more train photos
python3.11 with_encoder.py build; python3.11 no_encoder.py build
python3.11 with_encoder.py test;  python3.11 no_encoder.py test;  python3.11 report.py

cd ../encoder_looped_counter
python3.11 search.py; python3.11 write_weights.py; python3.11 evaluate.py check; python3.11 test_loop.py
python3.11 synthetic.py cache; python3.11 synthetic.py test; python3.11 evaluate.py test; python3.11 report.py
```

## 5. Scores and figures

```bash
cd encoder_handwritten_counter && python3.11 f1.py             # macro-F1 of everything, from the stored answers
cd ../figures_handwritten && python3.11 plot.py                # all figures; Figure 2 needs step 2
```

`f1.py` also works straight after cloning, without a GPU or COCO.

## 6. Two experts and a router

Run `python programmed_experts/verify.py` from the repository root to check the saved predictions,
labels, metrics and checkpoint hashes with the standard library. The [full verification steps](programmed_experts/README.md#reproduce)
also rebuild the weights, rerun OWLv2 on the synthetic images and evaluate both tasks and wording sets.
They require no COCO download.

## What is not covered

- **The VLMs' answers.** `inputs/results` has the stored answers of the six VLMs, not the code that produced them.
- **The earlier InternVL3.5-1B study** (`scripts/`, `faithful/`, `faithful19/`). Its tables, figures and per-image answers
  are here, but its scripts only run inside the parent project `generation_loss`, with the InternVL3.5-1B-HF model and a
  LoRA checkpoint. The edited weights and caches are too large for git and are left out.

## `inputs/`

| path | content |
|---|---|
| `data/` | the synthetic images and labels of the parent project |
| `results/distractor_load_v2_coco_lr4e-4/seed_42/` | the 2,776 COCO val2017 questions, and the six VLMs' answers and macro-F1 |
| `results/distractor_load_v2_lr4e-4/` | the six VLMs' answers on the synthetic images |
| `scripts/coco_transfer/` | the code that chose the COCO questions, and the macro-F1 code |
