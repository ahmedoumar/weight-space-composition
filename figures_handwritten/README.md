# Figures for the hand-written counters

PDF (vector) for the paper, PNG (300 dpi) for the blog; they are 6 to 7.5 inches wide, for a full text width. Redraw with
`source ../encoder_handwritten_counter/env.sh; python3.11 plot.py`. Needs the cached encoder outputs and the COCO photos in
`/tmp` (see the README of `../encoder_handwritten_counter`).

## Captions

**Figure 1. Counting by shrinking** (`fig1_shrinking`). Internal state of the hand-written looped transformer on a
56 × 40 image with four blue objects. In every loop, each object shrinks by a local rule. It ends as a single pixel, is
counted, and vanishes. Holes and nested objects do not disturb the count. No weight was trained.

**Figure 2. A pretrained encoder sees, hand-written weights count** (`fig2_pipeline`). Left: photo and question. Middle:
match score that the frozen encoder (OWLv2 Base) gives each patch for the asked word (dark = high; scale spans the top 4
logits of each photo). Right: the boxes kept by the hand-written transformer; the answer is their number. Top: a correct
answer that ignores the bear. Bottom: a failure, with two of six laptops missed. The examples were chosen for
illustration.

**Figure 3. Real photos and synthetic images need different things** (`fig3_results`). Macro-F1 on (a) 2,776 questions
about 1,388 COCO val2017 photos, true counts 1-9, and (b) 4,000 synthetic images of coloured squares, true counts 0-9
(`distractor_load_v2`, test split). Macro-F1 is the F1 score of each true count, averaged over the counts, so a frequent
count weighs no more than a rare one. Bars are 95% bootstrap intervals over photos or scenes. The VLMs are not fine-tuned.
"Encoder" is a frozen OWLv2 Base. "Looped" networks apply one block again and again until nothing changes. The settings of the
hand-written counter and of NMS were chosen on 800 COCO train2017 photos, those of the looped counter on 5,000; all were used
unchanged in (b). The gap between the two counters in (b) comes from these settings: with equal settings, both give the same
answer on all 4,000 images.

**Figure 4. On photos, the encoder limits the count** (`fig4_errors_ablation`). (a) F1 by true count for the hand-written
counter on the encoder's boxes (blue; test photos, n = 1,916, 380, 167, 110, 126, 77) and on COCO's true boxes (orange;
1,000 train2017 photos, n = 1,374, 326, 110, 72, 63, 55). For 5-6 and 7-9, the F1 scores of the single counts are averaged.
The looped counter (diamonds) and the six VLMs answer the same test photos. (b) Macro-F1 on the test photos when one condition of the counting rule is
removed: suppressing patches that describe the same object, or requiring a score close to the best one in the photo. Bars
are 95% bootstrap intervals over photos; the VLM and looped lines have none, to keep the plot readable.

**Figure 5. The counter holds up at high counts but is poor at answering 0** (`fig5_synthetic`). (a) Macro-F1 on synthetic
images with squares of no, one or two other colours (1,000 images each), for the encoder + counter, its looped version and six
VLMs that are not fine-tuned. The two counters differ here only because of their settings (see Figure 3), not because of the
loop. (b) F1 by true count on the 2,000 images with other colours. The VLMs get worse as the count grows; the counter stays
level from 1 to 9. When the true count is 0, it counts squares of the other colours instead and is never right, because it only
compares scores with the best one in the image. The looped version, with its stricter score floor, gets some of these right and
loses accuracy elsewhere. Bars are 95% bootstrap intervals over scenes, shown for the original counter only.

## Photo credits (Figure 2)

Both photos are from COCO val2017 and licensed [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). They were
resized, and the right-hand copies faded and annotated. The licence asks for the photographer's name, which COCO does not
record, so look it up on Flickr before publishing.

- Birds and bear: COCO 229997, http://farm3.staticflickr.com/2771/4517379000_2189421767_z.jpg (Flickr photo 4517379000)
- Laptops: COCO 32610, http://farm3.staticflickr.com/2493/3841088943_16b4a4eb76_z.jpg (Flickr photo 3841088943)
