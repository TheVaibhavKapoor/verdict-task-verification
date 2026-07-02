"""Route comparable one-token answers by their model log probabilities."""
from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING, Iterable, NamedTuple, Sequence

if TYPE_CHECKING:
    from transformers import PreTrainedModel


class Decision(NamedTuple):
    """Original batch indices, with the least confident reviews first."""

    accept: list[int]
    review: list[int]


def confidence_gate(log_probs: Iterable[float], coverage: float = 0.5) -> Decision:
    """Accept the most confident floor(coverage * n) answers.

    Pass one natural-log probability per answer, in input order. Both queues
    run from lowest to highest confidence. Exact ties use a local fixed seed,
    so identical inputs give identical decisions without changing global RNG
    state. Negative infinity (zero probability) sorts first for review.
    """
    if not 0 <= coverage <= 1:
        raise ValueError("coverage must be between 0 and 1")
    scores = [float(x) for x in log_probs]
    if any(math.isnan(x) or x > 0 for x in scores):
        raise ValueError("expected nonpositive log probabilities without NaN")
    order = list(range(len(scores)))
    random.Random(2014).shuffle(order)
    order.sort(key=scores.__getitem__)
    cutoff = len(order) - math.floor(coverage * len(order))
    return Decision(accept=order[cutoff:], review=order[:cutoff])


def answer_token_log_prob(
    model: PreTrainedModel,
    prompt_ids: Sequence[int],
    answer_token_id: int | None = None,
) -> tuple[int, float]:
    """Return (token ID, log P(token | prompt)) for a Hugging Face causal LM.

    Use an unpadded prompt encoded with the model's tokenizer. Supply the
    actual generated answer token ID to score it, or omit it for greedy
    decoding. Scores use raw model logits before any sampling filters.
    Runs in evaluation mode and restores the caller's training mode.
    """
    import torch

    if len(prompt_ids) == 0:
        raise ValueError("a nonempty prompt is required")
    ids = torch.as_tensor(prompt_ids, dtype=torch.long, device=model.device)
    if ids.ndim != 1:
        raise ValueError("expected one unpadded prompt")
    training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            logits = model(input_ids=ids.unsqueeze(0)).logits[0, -1].float()
            token = int(logits.argmax()) if answer_token_id is None else answer_token_id
            if not 0 <= token < logits.numel():
                raise ValueError("answer token ID outside model vocabulary")
            return token, float(logits.log_softmax(-1)[token])
    finally:
        model.train(training)
