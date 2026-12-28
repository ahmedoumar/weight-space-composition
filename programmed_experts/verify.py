"""Read-only audit. The default check uses only Python's standard library."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "encoder_handwritten_counter"
DATA = HERE.parent / "inputs/data/distractor_load_v2"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(y, p):
    truth, pred = Counter(y), Counter(p)
    hits = Counter(a for a, b in zip(y, p, strict=True) if a == b)
    f1 = sum(2 * hits[c] / (truth[c] + pred[c]) for c in truth) / len(truth)
    return sum(hits.values()), f1


def verify_results():
    results = json.loads((HERE / "results_test.json").read_text())
    for label, path in [("counter weights.pt", BASE / "weights.pt"), ("weights.pt", HERE / "weights.pt")]:
        check(hashlib.sha256(path.read_bytes()).hexdigest() == results["sha256"][label], label)

    with (BASE / "predictions_synthetic_repo.csv").open() as f:
        original = {(r["set"], r["id"]): int(r["counter"]) for r in csv.DictReader(f)}
    with (HERE / "predictions_test.csv").open() as f:
        records = list(csv.DictReader(f))
    indexed = {(r["set"], r["id"]): r for r in records}
    check(len(indexed) == len(records) == 4000, "missing or duplicate image IDs")
    seen = set()
    for split in ("d0", "d1", "d2", "fixed_total"):
        with (DATA / split / "metadata.jsonl").open() as f:
            for scene in map(json.loads, f):
                if scene["split"] != "test":
                    continue
                key = split, scene["id"]
                r = indexed[key]
                seen.add(key)
                # Recount the color-coded grid without using the CSV's counts.
                def count(color):
                    return scene["color_cell_labels"].count(scene["color_label_map"][color])
                a, b = r["colour_1"], r["colour_2"]
                target = scene["target_color"]
                check(r["count_colour"] == target and a != b and target in (a, b), key)
                expected = [count(target), count(a), count(b), int(count(a) > count(b))]
                check(expected == [int(r[c]) for c in ("true_count", "n_1", "n_2", "true_more")], key)
                check(int(r["count_routed"]) == original["distractor_load_v2/" + split, scene["id"]], key)
                for col in ("count_before", "count_alone", "count_rule"):
                    check(r[col] == r["count_routed"], (key, col))
                for col in ("compare_alone", "compare_rule"):
                    check(r[col] == r["compare_routed"], (key, col))
                check(r["count_true_boxes"] == r["true_count"] and r["compare_true_boxes"] == r["true_more"], key)
    check(seen == set(indexed), "test membership mismatch")
    for col in records[0]:
        if col not in results:
            continue
        target = "true_count" if col.startswith("count") else "true_more"
        hits, score = metrics([r[target] for r in records], [r[col] for r in records])
        result = results[col]
        check(result["n"] == len(records) and abs(result["macro_f1"] - score) <= 0.00005001
              and abs(result["accuracy"] - hits / len(records)) <= 0.00005001, col)
        print(f"{col:22s} {hits}/{len(records)} correct, macro-F1 {100*score:.4f}%")
    from wording_audit import audit
    with (HERE / "predictions_wordings.csv").open() as f:
        wordings = list(csv.DictReader(f))
    for r, w in zip(records, wordings, strict=True):
        for col in ("set", "id", "n_1", "n_2"):
            check(r[col] == w[col], (col, w["id"]))
        question = w["template"].format(a=r["colour_1"], b=r["colour_2"])
        check(question == w["question"], question)
    check(audit() == json.loads((HERE / "results_wordings_audit.json").read_text()), "wording audit")
    print("Verified image IDs, grid labels, paired outputs, metrics, wording audit and checkpoint hashes.")


def verify_weights():
    import torch
    from language import frozen_tokens
    from write_weights import C, build

    with torch.inference_mode():
        _, embeddings, vocab = frozen_tokens()
        full = build(embeddings, vocab).state_dict()
        old = build(embeddings, vocab, experts=1).state_dict()
        counter = C.write(C.Counter()).state_dict()
        stored = torch.load(HERE / "weights.pt", map_location="cpu", weights_only=True)
        frozen = torch.load(BASE / "weights.pt", map_location="cpu", weights_only=True)
        check(set(counter) == set(frozen), "counter keys")
        for k, v in frozen.items():
            check(torch.equal(v, counter[k]), k)
            stored["experts.0." + k] = v
        check(set(stored) == set(full), "composite keys")
        for k, ref in stored.items():
            torch.testing.assert_close(full[k], ref, rtol=0, atol=0, msg=k)
        for k, v in old.items():
            kept = full[k][:1] if k.startswith("router.head.") else full[k]
            check(torch.equal(v, kept), "extension changed " + k)
        print(f"All {len(full)} tensors reproduced exactly with {torch.get_num_threads()} CPU threads.")
        print("The one-expert build matches the corresponding two-expert parameters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="also regenerate tensors from the pinned OWLv2 vocabulary")
    args = parser.parse_args()
    if args.weights:
        verify_weights()
    verify_results()
