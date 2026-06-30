"""CPU, full vocabulary, one greedy token per prompt."""
import os
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

MODELS = ("gpt2", "gpt2-medium", "gpt2-large")


def checkpoint(name):
    root = os.getenv("VERDICT_MODELS")
    return str(Path(root) / name) if root else f"openai-community/{name}"


def tokenizer():
    tok = GPT2TokenizerFast.from_pretrained(checkpoint("gpt2"))
    tok.pad_token = tok.eos_token
    return tok


class Decoder:
    def __init__(self, name):
        torch.set_num_threads(2)
        self.tok = tokenizer()
        self.net = GPT2LMHeadModel.from_pretrained(checkpoint(name)).eval()

    @torch.inference_mode()
    def scores(self, prompts, batch=10):
        """Skip vocabulary projection for all but the last real position."""
        out = []
        for start in range(0, len(prompts), batch):
            x = self.tok(prompts[start:start+batch], padding=True, return_tensors="pt")
            if x.input_ids.shape[1] > 1024:
                raise ValueError("GPT-2 context exceeded")
            states = self.net.transformer(**x, use_cache=False).last_hidden_state
            last = states[torch.arange(len(states)), x.attention_mask.sum(1)-1]
            out.append(self.net.lm_head(last).log_softmax(-1))
        return torch.cat(out)

    def answer(self, prompts):
        logp, ids = self.scores(prompts).max(1)
        return [(self.tok.decode([i]), p) for i, p in zip(ids.tolist(), logp.tolist())]
