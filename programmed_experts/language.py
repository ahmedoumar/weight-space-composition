"""The frozen encoder's own tokenizer and token vectors, which the router reads."""
import torch
from transformers import AutoTokenizer, Owlv2ForObjectDetection

NAME, REVISION = "google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d"


def frozen_tokens():
    tok = AutoTokenizer.from_pretrained(NAME, revision=REVISION)
    m = Owlv2ForObjectDetection.from_pretrained(NAME, revision=REVISION, dtype=torch.float32)
    return tok, m.owlv2.text_model.embeddings.token_embedding.weight.detach().clone(), tok.get_vocab()
