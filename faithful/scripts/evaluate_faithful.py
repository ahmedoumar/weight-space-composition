#!/usr/bin/env python3
"""Decode each frozen edit once on VAL and TEST through the real edited network (RULES.md R6).

Same harness as the main study (prompt, chat template, greedy decoding with batch 8, parser). Only lm_head's
<end> + digit rows are replaced; everything else is the unedited copy. The unedited baseline is the main study's
raw condition (tables/predictions/raw_*), decoded by the same code on the same model.
Writes tables/predictions/<tag>_<split>_<domain>.csv and tables/greedy_summary.csv.
"""
import csv
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import wsp  # noqa: E402

TAGS = sys.argv[1:] or ["E10", "E25", "E50"]
SPLITS = {"val": ["clean", "load"], "test": ["clean", "load", "fixed_total"]}
model, processor = wsp.load_model()
head = wsp.lm_head(model)
original = head.weight[wsp.ANSWER_TOKENS].detach().clone()
summary = HERE / "tables" / "greedy_summary.csv"
rows = list(csv.DictReader(open(summary))) if summary.exists() else []
(HERE / "tables" / "predictions").mkdir(exist_ok=True)
for tag in TAGS:
    new = load_file(str(HERE / "edits" / f"remap_{tag}.safetensors"))["answer_rows"].to(head.weight)
    with torch.no_grad():
        head.weight[wsp.ANSWER_TOKENS] = new
    assert torch.equal(head.weight[wsp.ANSWER_TOKENS[:3]], original[:3])     # <end>, 0, 1 untouched
    for split, doms in SPLITS.items():
        for dom in doms:
            recs, summ = wsp.greedy_eval(model, processor, wsp.examples(dom, split), batch_size=8)
            wsp.write_csv(HERE / "tables" / "predictions" / f"{tag}_{split}_{dom}.csv", recs)
            rows = [r for r in rows if not (r["condition"] == tag and r["split"] == split and r["domain"] == dom)]
            rows.append(dict(condition=tag, split=split, domain=dom, **summ))
            wsp.write_csv(summary, rows)
            print(f"{tag} {split:4s} {dom:11s} acc {summ['accuracy']:.3f}  mae {summ['mae']:.2f}  "
                  f"unparsed {summ['n_unparsed']}", flush=True)
    with torch.no_grad():
        head.weight[wsp.ANSWER_TOKENS] = original
