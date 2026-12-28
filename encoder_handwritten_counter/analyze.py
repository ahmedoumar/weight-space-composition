"""Uncertainty (photos resampled 10,000 times) and error types of the test answers. Uses predictions_test.csv only."""
import csv
import json

import numpy as np

from evaluate import HERE, STUDY

r = list(csv.DictReader(open(HERE / "predictions_test.csv")))
t, p = (np.array([int(x[k]) for x in r]) for k in ("true", "predicted"))
photo = np.unique([x["id"].split("_")[0] for x in r], return_inverse=True)[1]
draws = np.random.default_rng(0).multinomial(photo.max() + 1, np.full(photo.max() + 1, 1 / (photo.max() + 1)), 10000)


def ci(value, use):
    a, b = (np.bincount(photo, w, photo.max() + 1) for w in (value * use, use * 1.))
    return [round(float(x), 3) for x in ((value * use).sum() / use.sum(), *np.percentile(draws @ a / (draws @ b), [2.5, 97.5]))]


ok, every, many = (p == t) * 1., np.ones(len(t)), (t > 1) * 1.
out = {"accuracy [95% CI]": ci(ok, every), "accuracy on 2-9": ci(ok, many), "accuracy minus always 1": ci(ok - (t == 1), every)}
for path in sorted(STUDY.glob("*/raw.csv")):
    v = {x["id"]: x["predicted_answer"].strip() for x in csv.DictReader(open(path))}
    vo = np.array([v[x["id"]] == x["true"] for x in r]) * 1.
    out[f"minus {path.parent.name}: all, 2-9"] = [ci(ok - vo, every), ci(ok - vo, many)]
out["by true count: n, correct, too low, too high"] = {
    int(n): [int((t == n).sum()), *(round(float(f[t == n].mean()), 3) for f in (p == t, p < t, p > t))] for n in np.unique(t)}
out["answers of 0"] = int((p == 0).sum())
(HERE / "results_test_analysis.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
