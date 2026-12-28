"""Development photos: 1,000 random COCO *train2017* photos that meet the frozen val2017 test's rules
(exactly two categories, no crowds, 1-9 instances of each; see scripts/coco_transfer/prepare.py).
Writes dev.jsonl (questions; photos 0-199 = check, 200-999 = settings) and /tmp/coco_train_dev/{images,anns.json}."""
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
    names = {c["id"]: c["name"] for c in a["categories"]}
    anns = defaultdict(list)
    for x in a["annotations"]:
        anns[x["image_id"]].append(x)
    good = []
    for i, xs in anns.items():
        n = Counter(x["category_id"] for x in xs)
        if len(n) == 2 and max(n.values()) <= 9 and not any(x["iscrowd"] for x in xs):
            good.append(i)
    picked = random.Random(0).sample(sorted(good), 1000)
    print(len(good), "eligible train photos")
    size = {x["id"]: (x["width"], x["height"]) for x in a["images"]}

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
    with open(HERE / "dev.jsonl", "w") as f:
        for i in picked:
            n = Counter(x["category_id"] for x in anns[i])
            for c in sorted(n):
                noun = PLURALS.get(names[c], names[c] + "s")
                f.write(json.dumps(dict(id=f"{i}_{c}", image=i, filename=f"{i:012d}.jpg", target=names[c], t=n[c],
                                        question=f"How many {noun} are in this image?")) + "\n")
    keep = {str(i): dict(size=size[i], anns=[dict(cat=names[x["category_id"]], seg=x["segmentation"], bbox=x["bbox"],
                                                  area=x["area"]) for x in anns[i]]) for i in picked}
    (TMP / "anns.json").write_text(json.dumps(keep))
