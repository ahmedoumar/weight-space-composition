"""Shared harness for the weight-space counting study.

Everything is loaded from the local copy in weight_space_counting/model (a byte-identical copy of the pinned
InternVL3.5-1B-HF snapshot), with the parent study's prompt, chat template, greedy decoding and parser, so numbers are
comparable with results/distractor_load_v1.

Data discipline: edits are designed from TRAIN images only, selected on VAL, and evaluated on TEST once
(evaluate.py --split test). Images: data/distractor_load_v1/{clean,load,fixed_total} with the seed-42 split.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]          # weight_space_counting/
ROOT = HERE.parent                                   # repo root
import os
os.chdir(ROOT)                                       # dataset image paths are repo-relative
sys.path.insert(0, str(ROOT / "src"))
from genloss.finetuning import (build_prompt_inputs, build_supervised_batch, greedy_responses,  # noqa: E402
                                load_counting_examples, score_responses, split_examples, summarize_records)
from genloss.models import configure_left_padding, language_model_root, message_builder  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

MODEL_DIR = HERE / "model"
CACHE = HERE / "cache"
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
EDITS = HERE / "edits"
DATA = ROOT / "data/distractor_load_v1"
SPLIT = load_split_file(ROOT / "data/splits/distractor_load_v1_seed42.json")
BUILD = message_builder("image_first")

IM_END = 151645
DIGITS = list(range(15, 25))                         # token ids of "0".."9"
ANSWER_TOKENS = [IM_END] + DIGITS                    # readout classes: index 0 = <|im_end|>, 1+d = digit d
ANSWER_LABELS = ["<end>"] + [str(d) for d in range(10)]


def load_model(device="cuda"):
    import transformers
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    processor = configure_left_padding(transformers.AutoProcessor.from_pretrained(MODEL_DIR))
    model.eval()
    return model, processor


def examples(domain: str, split: str):
    return split_examples(load_counting_examples(DATA / domain), SPLIT[split])


def metadata(domain: str) -> dict:
    return {json.loads(line)["id"]: json.loads(line) for line in open(DATA / domain / "metadata.jsonl")}


def decoder(model):
    return language_model_root(model)


def lm_head(model):
    return model.get_output_embeddings()


def answer_steps(n: int) -> list[int]:
    """Token ids the model must emit for answer n, ending in <|im_end|>."""
    return [15 + int(c) for c in str(n)] + [IM_END]


def greedy_eval(model, processor, exs, batch_size=8):
    responses = greedy_responses(model, processor, exs, build_messages=BUILD, device=model.device,
                                 batch_size=batch_size)
    records = score_responses(exs, responses)
    return records, summarize_records(records)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def teacher_forced(model, processor, exs, batch_size=16, components=False, mlp_in_layer=None):
    """Teacher-force each example's TRUE answer and capture, at every answer step s (0 = prompt-final token):

      final[s]   final-norm state            [n, 1024]   (what lm_head reads)
      resid[s]   pre-norm residual           [n, 1024]
      logits[s]  logits of ANSWER_TOKENS     [n, 11]
      target[s]  index into ANSWER_TOKENS of the correct next token
      comp[s]    (components=True) [n, 1 + L, 1024]: decoder input, then each layer's MLP write
      heads[s]   (components=True) [n, L, 2048]: each layer's concatenated head outputs before o_proj
                 (head h's write into the residual is o_proj.weight[:, 128h:128(h+1)] @ heads[..., 128h:128(h+1)])
      mlpin[s]   (mlp_in_layer=l) the normed input to layer l's MLP and its SwiGLU hidden activations
    Steps are padded to 3 (answers have 2 or 3 steps); 'valid' marks real steps.
    """
    dec = decoder(model)
    head = lm_head(model)
    L = len(dec.layers)
    store = {}
    hooks = []

    def grab(name):
        def fn(module, inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            store[name] = out
        return fn
    hooks.append(dec.norm.register_forward_hook(grab("final")))
    hooks.append(dec.norm.register_forward_pre_hook(lambda m, a: store.__setitem__("resid", a[0])))
    if components:
        hooks.append(dec.layers[0].register_forward_pre_hook(
            lambda m, a, kw: store.__setitem__("emb", (a[0] if a else kw["hidden_states"])), with_kwargs=True))
        for i, layer in enumerate(dec.layers):
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(
                (lambda n: lambda m, a: store.__setitem__(n, a[0]))(f"attn{i}")))   # per-head outputs, pre o_proj
            hooks.append(layer.mlp.register_forward_hook(grab(f"mlp{i}")))
    if mlp_in_layer is not None:
        mlp = dec.layers[mlp_in_layer].mlp
        hooks.append(mlp.register_forward_pre_hook(lambda m, a: store.__setitem__("mlpin", a[0])))
        hooks.append(mlp.down_proj.register_forward_pre_hook(lambda m, a: store.__setitem__("mlphid", a[0])))
    out = {k: [] for k in ("final", "resid", "logits", "target", "valid", "comp", "heads", "mlpin", "mlphid")}
    try:
        for start in range(0, len(exs), batch_size):
            chunk = exs[start:start + batch_size]
            payload, answers, P = build_supervised_batch(processor, chunk, build_messages=BUILD)
            payload = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in payload.items()}
            payload.pop("labels")
            model(**payload)
            b = len(chunk)
            pos = torch.arange(3, device=model.device) + P - 1               # step s is predicted at P-1+s
            pos = pos.clamp(max=payload["input_ids"].shape[1] - 1)
            tgt = torch.full((b, 3), -1)
            for i, a in enumerate(answers):
                for s, tok in enumerate(a):
                    tgt[i, s] = ANSWER_TOKENS.index(tok)
            fin = store["final"][:, pos]                                     # [b, 3, w]
            out["final"].append(fin.float().cpu())
            out["resid"].append(store["resid"][:, pos].float().cpu())
            out["logits"].append(head(fin)[..., ANSWER_TOKENS].float().cpu())
            out["target"].append(tgt)
            out["valid"].append(tgt >= 0)
            if components:
                out["comp"].append(torch.stack([store["emb"][:, pos]] + [store[f"mlp{i}"][:, pos] for i in range(L)],
                                               2).half().cpu())              # [b, 3, 1+L, w]: input, mlp_0..mlp_L-1
                out["heads"].append(torch.stack([store[f"attn{i}"][:, pos] for i in range(L)], 2).half().cpu())
            if mlp_in_layer is not None:
                out["mlpin"].append(store["mlpin"][:, pos].float().cpu())
                out["mlphid"].append(store["mlphid"][:, pos].half().cpu())
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}
