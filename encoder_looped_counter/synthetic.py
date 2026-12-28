"""The 4,000 distractor_load_v2 test images: python3.11 synthetic.py cache (encoder outputs, about 10 minutes) | test"""
import csv
import json
import sys

from evaluate import HERE, SET, load, one_pass_keep, rule, run
import torch

TOP, FILE = 1200, "/tmp/coco_train_dev/synthetic_v2.pt"
ROOT = HERE.parent / "inputs"

if __name__ == "__main__":
    rows = [(d, r) for d in ("d0", "d1", "d2", "fixed_total")
            for r in map(json.loads, open(ROOT / f"data/distractor_load_v2/{d}/metadata.jsonl")) if r["split"] == "test"]
    if sys.argv[1] == "cache":
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        from detector import Encoder, pad
        nouns, out = ["red square", "blue square", "black square"], []
        e, read = Encoder(nouns), lambda x: pad(Image.open(ROOT / x[1]["image_path"]).convert("RGB"))
        with ThreadPoolExecutor(8) as pool:
            for k in range(0, len(rows), 16):
                logit, _, box = e(list(pool.map(read, rows[k:k + 16])))
                for (_, r), l, b in zip(rows[k:k + 16], logit, box):
                    v, i = l[:, nouns.index(r["target_color"] + " square")].topk(TOP)
                    out.append((v.cpu(), b[i].cpu()))
        torch.save([torch.stack(x) for x in zip(*out)], FILE)
    else:
        s, b = (x.cuda() for x in torch.load(FILE))
        p, loops = run(load(), s, b, 16)
        n = int(((s > (SET["SLOPE"] * s[:, :1] + SET["SHIFT"]).clamp(min=SET["FLOOR"])).sum(1)).max())
        old = dict(WIDTH=.4, SLOPE=1., SHIFT=-.75, FLOOR=-4.)
        from evaluate import looped_keep
        f = lambda keep, q: torch.cat([rule(keep, x[:, :600], y[:, :600], **q) for x, y in zip(s.split(50), b.split(50))]).tolist()
        assert not (s[:, 599] > (old["SLOPE"] * s[:, 0] + old["SHIFT"]).clamp(min=old["FLOOR"])).any() and n <= 600
        cols = {"looped": p.tolist(), "looped_rule": f(looped_keep, SET), "one_pass": f(one_pass_keep, SET),
                "looped_old_settings": f(looped_keep, old), "one_pass_old_settings": f(one_pass_keep, old)}
        print("network = rule on", sum(x == y for x, y in zip(cols["looped"], cols["looped_rule"])), "| most candidates", n,
              "| loops", min(loops), "-", max(loops))
        with open(HERE / "predictions_synthetic.csv", "w", newline="") as g:
            csv.writer(g).writerows([("set", "id", "true", *cols), *((d, r["id"], r["count"], *c) for (d, r), *c in zip(rows, *cols.values()))])
