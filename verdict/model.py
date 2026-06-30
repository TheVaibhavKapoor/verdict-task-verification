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
        self.cache = {}
        self.net = GPT2LMHeadModel.from_pretrained(checkpoint(name)).eval()

    @torch.inference_mode()
    def scores(self, prompts, batch=10):
        """Skip vocabulary projection for all but the last real position."""
        out = []
        for start in range(0, len(prompts), batch):
            x = self.tok(prompts[start:start+batch], padding=True, return_tensors="pt")
            if x.input_ids.shape[1] > 1024:
                raise ValueError("GPT-2 context exceeded")
            # Share the fixed demonstrations, preserving absolute positions.
            part = prompts[start:start+batch]
            prefix = part[0].rpartition("\n")[0]
            if prefix:
                prefix += "\n"
            ids = self.tok.encode(prefix)
            if not ids or not all(row[:len(ids)] == ids for row in x.input_ids.tolist()):
                ids = []
            past = None
            if ids:
                if prefix not in self.cache:
                    self.cache[prefix] = self.net.transformer(
                        torch.tensor([ids]), use_cache=True).past_key_values
                past = tuple(tuple(t.expand(len(part), -1, -1, -1) for t in layer)
                             for layer in self.cache[prefix])
            states = self.net.transformer(
                x.input_ids[:, len(ids):], attention_mask=x.attention_mask,
                past_key_values=past, use_cache=False).last_hidden_state
            last = states[torch.arange(len(states)), x.attention_mask.sum(1)-1-len(ids)]
            out.append(self.net.lm_head(last).log_softmax(-1))
        return torch.cat(out)

    def answer(self, prompts):
        logp, ids = self.scores(prompts).max(1)
        return [(self.tok.decode([i]), p) for i, p in zip(ids.tolist(), logp.tolist())]
