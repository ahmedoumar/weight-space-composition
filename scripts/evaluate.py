#!/usr/bin/env python3
"""Greedy decoding of every condition through the real (edited) network, batch 8, canonical parser.

Conditions
  raw                       the unedited copy
  recycle_only              the 43 recycled layer-27 neurons zeroed, nothing written (control)
  circuit_shuffled_readers  the programmed circuit with count readers fitted on permuted counts (control)
  circuit                   the programmed counting circuit (edits/circuit.safetensors)
  fitted_readout            11 answer rows of lm_head refitted as a logistic probe (reference: fitted, not programmed)
  lora_p025                 the parent study's LoRA adapter trained by gradient descent on 25% Load data (reference)
Writes tables/predictions/<cond>_<split>_<domain>.csv and tables/greedy_summary.csv.
Usage: evaluate.py --split val|test [--conditions ...] [--save_fixed]
"""
import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).parent))
import wsp  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402

CONDS = ["raw", "recycle_only", "circuit_shuffled_readers", "circuit", "fitted_readout", "lora_p025"]
LORA = wsp.ROOT / "results/distractor_load_v1/InternVL3_5-1B-HF/lora/p025/seed_42/selected_checkpoint/lora_adapter.pt"


def apply(model, cond, original):
    """Restore the original tensors, then apply the condition's edit in place."""
    mlp = wsp.decoder(model).layers[27].mlp
    head = wsp.lm_head(model)
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(original["gate"]); mlp.up_proj.weight.copy_(original["up"])
        mlp.down_proj.weight.copy_(original["down"]); head.weight[wsp.ANSWER_TOKENS] = original["rows"]
        if cond in ("recycle_only", "circuit_shuffled_readers", "circuit"):
            T = load_file(str(wsp.EDITS / f"{cond}.safetensors"))
            P = "language_model.model.layers.27.mlp."
            mlp.gate_proj.weight.copy_(T[P + "gate_proj.weight"]); mlp.up_proj.weight.copy_(T[P + "up_proj.weight"])
            mlp.down_proj.weight.copy_(T[P + "down_proj.weight"])
        elif cond == "fitted_readout":
            head.weight[wsp.ANSWER_TOKENS] = load_file(str(wsp.EDITS / "fitted_readout.safetensors"))["rows"].to(head.weight)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--conditions", nargs="+", default=CONDS)
    ap.add_argument("--save_fixed", action="store_true", help="also save the circuit-edited model as a checkpoint")
    args = ap.parse_args()
    domains = ["clean", "load"] + (["fixed_total"] if args.split == "test" else [])
    model, processor = wsp.load_model()
    mlp = wsp.decoder(model).layers[27].mlp
    original = dict(gate=mlp.gate_proj.weight.detach().clone(), up=mlp.up_proj.weight.detach().clone(),
                    down=mlp.down_proj.weight.detach().clone(),
                    rows=wsp.lm_head(model).weight[wsp.ANSWER_TOKENS].detach().clone())
    summary_path = wsp.TABLES / "greedy_summary.csv"
    import csv
    rows = list(csv.DictReader(open(summary_path))) if summary_path.exists() else []
    for cond in [c for c in args.conditions if c != "lora_p025"] + (["lora_p025"] if "lora_p025" in args.conditions else []):
        if cond == "lora_p025":
            apply(model, "raw", original)
            ckpt = torch.load(LORA, map_location="cpu")
            cfg = ckpt["lora_config"]
            inject_lora(wsp.decoder(model), LoRAConfig(rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                                                       target_modules=tuple(cfg["target_modules"])))
            model.to(model.device)
            load_lora_state_dict(model, ckpt["state_dict"])
            model.eval()
        else:
            apply(model, cond, original)
        for domain in domains:
            recs, summ = wsp.greedy_eval(model, processor, wsp.examples(domain, args.split), batch_size=8)
            wsp.write_csv(wsp.TABLES / "predictions" / f"{cond}_{args.split}_{domain}.csv", recs)
            rows = [r for r in rows if not (r["condition"] == cond and r["split"] == args.split and r["domain"] == domain)]
            rows.append(dict(condition=cond, split=args.split, domain=domain, **summ))
            wsp.write_csv(summary_path, rows)
            print(f"{cond:26s} {args.split} {domain:12s} acc {summ['accuracy']:.3f}  mae {summ['mae']:.2f}  "
                  f"unparsed {summ['n_unparsed']}", flush=True)
        if cond == "circuit" and args.save_fixed:
            out = wsp.HERE / "model_fixed"
            model.save_pretrained(out)
            processor.save_pretrained(out)
            print("saved", out)


if __name__ == "__main__":
    main()
