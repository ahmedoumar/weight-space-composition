"""Control: the same counter fed with COCO's true boxes of the asked object (train photos) instead of the encoder's.
Every true box gets a random score within MARGIN of the others, as only relative scores matter."""
import json

import torch

from choose_settings import metrics
from evaluate import HERE, load
from write_weights import MARGIN

if __name__ == "__main__":
    anns = json.loads(open("/tmp/coco_train_dev/anns.json").read())
    rows = [json.loads(line) for line in open(HERE / "dev.jsonl")]
    g, model, x = torch.Generator().manual_seed(0), load(), torch.zeros(len(rows), 9, 5)
    x[..., 0] = -1000                                                    # empty slots
    for n, r in enumerate(rows):
        a = anns[str(r["image"])]
        for k, o in enumerate(o for o in a["anns"] if o["cat"] == r["target"]):
            bx, by, w, h = (v / max(a["size"]) for v in o["bbox"])
            x[n, k] = torch.tensor([torch.rand(1, generator=g).item() * MARGIN * .99, bx + w / 2, by + h / 2, w, h])
    with torch.inference_mode():
        p = model(x.cuda()).argmax(-1).cpu()
    with open(HERE / "predictions_true_boxes.csv", "w") as f:
        f.write("id,true,predicted\n" + "".join(f"{r['id']},{r['t']},{v}\n" for r, v in zip(rows, p.tolist())))
    out = metrics(p, torch.tensor([r["t"] for r in rows]))
    (HERE / "results_true_boxes.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)
