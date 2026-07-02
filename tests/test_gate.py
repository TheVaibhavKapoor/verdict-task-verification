"""Contract tests for the public confidence gate."""
import random

import pytest

from solution import confidence_gate


def test_review_least_confident_first():
    accept, review = confidence_gate([-.1, -1, -5, -.2])
    assert review == [2, 1]
    assert accept == [3, 0]


def test_fractional_coverage_rounds_down():
    gate = confidence_gate([-.3, -.1, -.2, -.4, -.5], .75)
    assert gate.accept == [0, 2, 1]
    assert gate.review == [4, 3]


def test_ties_are_local_reproducible_and_disjoint():
    state = random.getstate()
    gate = confidence_gate([-1] * 8)
    assert gate == confidence_gate([-1] * 8)
    assert len(gate.review) == 4
    assert sorted(gate.review + gate.accept) == list(range(8))
    assert random.getstate() == state


def test_full_coverage():
    gate = confidence_gate([-3, -.5, -1], coverage=1.0)
    assert gate.accept == [0, 2, 1]
    assert gate.review == []


def test_empty_and_review_all():
    assert confidence_gate([]) == ([], [])
    assert confidence_gate([-.1]) == ([], [0])
    assert confidence_gate([0, -float("inf")], 0) == ([], [1, 0])


def test_invalid_inputs():
    for coverage in (-.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            confidence_gate([-1], coverage)
    for score in (float("nan"), .3):
        with pytest.raises(ValueError):
            confidence_gate([score])


def test_answer_score_matches_causal_lm():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    from solution import answer_token_log_prob

    model = GPT2LMHeadModel(GPT2Config(vocab_size=12, n_embd=8, n_head=1, n_layer=1))
    prompt = [3, 7, 2]
    with torch.no_grad():
        logits = model.eval()(input_ids=torch.tensor([prompt])).logits[0, -1]
        reference = logits.log_softmax(-1)
    model.train()
    token, score = answer_token_log_prob(model, prompt)
    assert token == int(reference.argmax())
    assert score == pytest.approx(reference[token].item())
    other = (token + 1) % 12
    assert answer_token_log_prob(model, prompt, other) == (other, reference[other].item())
    with pytest.raises(ValueError):
        answer_token_log_prob(model, prompt, -1)
    assert model.training
