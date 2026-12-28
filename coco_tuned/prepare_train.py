"""5,000 more COCO *train2017* photos under the rules of the frozen val2017 test (two categories, no crowds, 1-9 of each),
none of them in ../encoder_handwritten_counter/dev.jsonl. Writes train.jsonl (split: tune = 4,000 photos, held = 1,000) and
noun_counts.json (how often each count occurs for each noun in all eligible train photos outside `held`)."""
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "inputs" / "scripts/coco_transfer"))
from prepare import PLURALS  # noqa: E402

TMP = Path("/tmp/coco_train_dev")

if __name__ == "__main__":
    with zipfile.ZipFile("/tmp/dlv2_coco_42/annotations.zip") as z:
        a = json.loads(z.read("annotations/instances_train2017.json"))
    names, count, crowd = {c["id"]: c["name"] for c in a["categories"]}, defaultdict(Counter), set()
    for x in a["annotations"]:
        count[x["image_id"]][x["category_id"]] += 1
        if x["iscrowd"]:
            crowd.add(x["image_id"])
    good = sorted(i for i, n in count.items() if len(n) == 2 and max(n.values()) <= 9 and i not in crowd)
    old = {json.loads(line)["image"] for line in open(HERE.parent / "encoder_handwritten_counter/dev.jsonl")}
    picked = random.Random(1).sample([i for i in good if i not in old], 5000)
    held = set(picked[4000:])
    table = defaultdict(lambda: [0] * 9)
    for i in good:
        if i not in held:
            for c, n in count[i].items():
                table[names[c]][n - 1] += 1
    (HERE / "noun_counts.json").write_text(json.dumps(dict(sorted(table.items())), indent=0) + "\n")
    with open(HERE / "train.jsonl", "w") as f:
        for i in picked:
            for c in sorted(count[i]):
                noun = PLURALS.get(names[c], names[c] + "s")
                f.write(json.dumps(dict(id=f"{i}_{c}", image=i, filename=f"{i:012d}.jpg", split="held" if i in held else "tune",
                                        target=names[c], t=count[i][c], question=f"How many {noun} are in this image?")) + "\n")

    def fetch(i):
        path = TMP / "images" / f"{i:012d}.jpg"
        for attempt in range(4):
            if path.exists():
                return
            try:
                part = path.with_suffix(".part")
                urlretrieve(f"https://s3.amazonaws.com/images.cocodataset.org/train2017/{path.name}", part)
                part.rename(path)
            except OSError:
                if attempt == 3:
                    raise

    with ThreadPoolExecutor(32) as pool:
        list(pool.map(fetch, picked))
    print(len(good), "eligible,", len(picked), "picked")
