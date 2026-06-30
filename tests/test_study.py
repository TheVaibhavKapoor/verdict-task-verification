import pytest
import torch
from verdict.model import Decoder, tokenizer
from verdict.task import ADD, addition, lookup, items
from verdict.metrics import metrics
from verdict.verify import judge_prompt, judgement, confidence, disagreement


def test_tokens():
    tok = tokenizer()
    for t in [" Yes", " No"] + [f" {i}" for i in range(100)]:
        ids = tok.encode(t)
        assert len(ids) == 1 and tok.decode(ids) == t


def test_layout():
    row = addition(41, 2)
    assert row["prompt"] == ADD + "41 + 2 ="
    assert row["retry"].endswith("2 + 41 =")
    assert judge_prompt(dict(row, answer=" 43")).splitlines() == [
        "4 + 3 = 7. Is this answer correct? Yes",
        "A: 6, B: 2. A = 2. Is this answer correct? No",
        "41 + 2 = 43. Is this answer correct?"]


def test_lookup():
    row = lookup([("A", 32), ("B", 76)], 1)
    assert row["gold"] == "76" and row["retry"].endswith("B is")
    assert items("lookup", "pilot", 4, 2) == items("lookup", "pilot", 4, 2)


def test_judgement():
    assert judgement(-.1, -3) < 0 < judgement(-3, -.1)


def test_confidence():
    assert confidence(-.1) < confidence(-2)


def test_recheck():
    assert disagreement(" 43", "43") == 0
    assert disagreement(" 42", "43") == 1
    assert disagreement("42", "42") == 0  # shared error


def test_auc():
    result = metrics([1, 1, 0, 0], [0, 1, 1, 2])
    assert result["auc"] == .875
    assert result["acc50"] == .75


def test_ties():
    assert metrics([1, 0, 1, 0, 1], [1]*5)["acc80"] == pytest.approx(.6)


@torch.inference_mode()
def test_reference():
    decoder = Decoder("gpt2")
    prompts = ["Hello", "The capital of France is", ADD + "51 + 2 =", ADD + "23 + 1 ="]
    for prompt, score in zip(prompts, decoder.scores(prompts, batch=2)):
        x = decoder.tok(prompt, return_tensors="pt")
        ref = decoder.net(**x).logits[0, -1].log_softmax(-1)
        assert ref.argmax() == score.argmax()
        torch.testing.assert_close(ref, score, atol=2e-4, rtol=2e-5)
