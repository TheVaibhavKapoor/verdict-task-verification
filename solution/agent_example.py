"""Run with python -m solution.agent_example on CPU after installation."""
import os
from pathlib import Path

if __package__:
    from .verdict_gate import answer_token_log_prob, confidence_gate
else:
    from verdict_gate import answer_token_log_prob, confidence_gate


def main() -> None:
    """Answer a batch, resolve deferred sums with a calculator, then finish."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    root = os.getenv("VERDICT_MODELS")
    checkpoint = str(Path(root) / "gpt2") if root else "openai-community/gpt2"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint).cpu().eval()
    questions = [(32, 0), (41, 2), (56, 0), (78, 5)]
    answers, scores = [], []
    for a, b in questions:
        prompt = f"12 + 3 = 15\n21 + 0 = 21\n{a} + {b} ="
        token, score = answer_token_log_prob(model, tokenizer.encode(prompt))
        answers.append(tokenizer.decode([token]).strip())
        scores.append(score)

    accept, review = confidence_gate(scores)
    for i in review:
        a, b = questions[i]
        checked = str(a + b)
        print(f"Calculator review: {a} + {b}, proposed {answers[i]!r}, checked {checked}")
        answers[i] = checked

    for i, (a, b) in enumerate(questions):
        status = "accepted by rank" if i in accept else "calculator checked"
        print(f"{a} + {b} = {answers[i]} ({status})")
    print("Done. All deferred answers have been checked.")


if __name__ == "__main__":
    main()
