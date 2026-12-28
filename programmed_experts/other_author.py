"""Question templates by another author: a language model that is told only what the questions should mean, not how the
router works. Run once, after the router was written; the output is used as it is, apart from the mechanical filter below.
Writes templates_other_author.json."""
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from detections import HERE

NAME = "Qwen/Qwen3-4B-Instruct-2507"
ASK = {"count": "asks for the number of [A] squares in the image. The answer is a number",
       "more": "is a yes/no question whose correct answer is yes exactly when the image has more [A] squares than [B] squares",
       "fewer": "is a yes/no question whose correct answer is yes exactly when the image has fewer [A] squares than [B] squares"}

if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16).cuda().eval()
    out = {}
    for kind, meaning in ASK.items():
        names = "[A] and [B]" if kind != "count" else "[A]"
        prompt = (f"An image shows coloured squares. Write 40 differently worded English questions or requests. Each one {meaning}. "
                  f"Use the placeholder{'s' * (kind != 'count')} {names} for the colour name{'s' * (kind != 'count')}. Vary the vocabulary, the sentence structure and the "
                  "formality as much as you can. One per line, no numbering, nothing else.")
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
        text = tok.decode(model.generate(**ids, max_new_tokens=1600, do_sample=False)[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        lines = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", x).strip() for x in text.splitlines()]
        need = ["[A]"] + ["[B]"] * (kind != "count")
        good = [x for x in dict.fromkeys(lines) if x and all(n in x for n in need) and (kind != "count" or "[B]" not in x)]
        out[kind] = [x.replace("{", "").replace("}", "").replace("[A]", "{a}").replace("[B]", "{b}") for x in good]
        print(kind, len(lines), "lines,", len(good), "kept")
    (HERE / "templates_other_author.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
