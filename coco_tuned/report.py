"""Test results of both COCO-fixed networks, with the previous versions and the VLMs -> results_test.json"""
import json
import sys

import numpy as np

from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "encoder_handwritten_counter"))
import f1 as m  # noqa: E402

p, t, photo = m.coco()
a, b = m.read(HERE / "predictions_with_encoder.csv"), m.read(HERE / "predictions_no_encoder.csv")
assert [int(x["true"]) for x in a] == t.tolist() == [int(x["true"]) for x in b]
get = lambda r, k: np.array([int(x[k]) for x in r])
q = {"with encoder, COCO weights": get(a, "predicted"), "with encoder, previous weights": p["counter"],
     "encoder + NMS, tuned the same way": get(a, "nms"), "encoder + NMS, previous settings": p["nms"],
     "no encoder, COCO weights": get(b, "predicted"), "no encoder, COCO weights, blank image": get(b, "blank_image"),
     "no encoder, previous weights": p["looped"], **{m.VLMS[k][0]: p[k] for k in m.VLMS}}
out = {k: m.summary(v, t, photo) for k, v in q.items()}
f = {k: m.f1(v, t, photo).mean(1) for k, v in q.items()}
diff = lambda x, y: [float(v) for v in (f[x][0] - f[y][0], *np.percentile(f[x][1:] - f[y][1:], [2.5, 97.5]))]
w, n = "with encoder, COCO weights", "no encoder, COCO weights"
out["differences, 95% CI"] = {f"{w} - {k}": diff(w, k) for k in q if k != w and "no enc" not in k} | {
    f"{n} - {k}": diff(n, k) for k in (n + ", blank image", "no encoder, previous weights")}
(HERE / "results_test.json").write_text(json.dumps(out, indent=1) + "\n")
for k, v in out.items():
    print(k, {i: np.round(j, 3).tolist() for i, j in v.items()})
