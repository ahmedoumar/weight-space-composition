"""Check that the local model copy reproduces the parent study's cached raw-model answers (test, batch 8)."""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import wsp

model, processor = wsp.load_model()
print("lm_head tied to embed_tokens:", model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr())
report = {}
for domain in ["clean", "load"]:
    exs = wsp.examples(domain, "test")
    recs, summ = wsp.greedy_eval(model, processor, exs, batch_size=8)
    cached = {r["id"]: r for r in csv.DictReader(open(wsp.ROOT / f"results/distractor_load_v1/InternVL3_5-1B-HF/states/raw/{domain}_predictions.csv"))}
    same = sum(r["model_response"] == cached[r["id"]]["model_response"] for r in recs)
    report[domain] = {"accuracy": summ["accuracy"], "cached_accuracy": sum(int(c["correct"]) for c in cached.values()) / len(cached),
                      "identical_responses": same, "n": len(recs)}
    print(domain, report[domain], flush=True)
json.dump(report, open(wsp.TABLES / "copy_check.json", "w"), indent=1)
