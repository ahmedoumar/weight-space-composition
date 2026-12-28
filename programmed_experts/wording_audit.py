"""Post-hoc label check. Preserve the prompts, their raw predictions and the original evaluation."""
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MISLABELED = "Do the {a} squares outnumber the {b} squares?"


def scores(rows, corrected):
    result = {}
    for kind in ("count", "more", "fewer"):
        targets, predictions, errors = [], [], 0
        for row in rows:
            label = row["kind"]
            if corrected and label == "fewer" and row["template"] == MISLABELED:
                label = "more"
            if label != kind:
                continue
            a, b = int(row["n_1"]), int(row["n_2"])
            targets.append({"count": a, "more": int(a > b), "fewer": int(a < b)}[kind])
            valid = int(row["expert"]) == int(kind != "count")
            errors += int(not valid)
            predictions.append(int(row["answer"]) if valid else -1)
        hits = Counter(t for t, p in zip(targets, predictions, strict=True) if t == p)
        truth, pred = Counter(targets), Counter(predictions)
        f1 = sum(2 * hits[c] / (truth[c] + pred[c]) for c in truth) / len(truth)
        result[kind] = dict(n=len(targets), wrong_expert=errors, correct=sum(hits.values()),
                            accuracy=round(sum(hits.values()) / len(targets), 4), macro_f1=round(f1, 4))
    return result


def audit():
    with (HERE / "predictions_wordings.csv").open() as f:
        rows = list(csv.DictReader(f))
    raw = scores(rows, False)
    saved = json.loads((HERE / "results_wordings.json").read_text())
    for kind, metrics in raw.items():
        for key in ("n", "accuracy", "macro_f1"):
            if saved[kind][key] != metrics[key]:
                raise ValueError(f"Original {kind} {key} failed to reproduce")
    affected = [r for r in rows if r["kind"] == "fewer" and r["template"] == MISLABELED]
    return {"template": MISLABELED, "reclassified_as": "more", "affected": len(affected),
            "changed_labels": sum(r["n_1"] != r["n_2"] for r in affected),
            "original": raw, "corrected": scores(rows, True)}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
