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
