"""One model per process. Resumes at the last atomically written cell."""
import argparse
import json
import time
from pathlib import Path

from verdict.model import Decoder, MODELS
from verdict.task import TASKS, items
from verdict.verify import confidence, disagreement, self_scores, judge_prompt
from verdict.metrics import metrics

RAW = Path("results/raw")
LEVELS = {"addition": .5, "lookup": "mixed"}
CHECKS = ("self", "confidence", "recheck")


def compute(model, cell, rows):
    if cell == "answer":
        predictions = model.answer([r["prompt"] for r in rows])
        return [dict(r, answer=a, logp=p, correct=a.strip() == r["gold"])
                for (a, p), r in zip(predictions, rows)]
    if cell == "self":
        return self_scores(model, rows)
    if cell == "confidence":
        return [dict(risk=confidence(r["logp"])) for r in rows]
    predictions = model.answer([r["retry"] for r in rows])
    return [dict(second=a, risk=disagreement(r["answer"], a))
            for (a, _), r in zip(predictions, rows)]


def run(name, split, model=None, *, raw=RAW, source=None):
    n = {"test": 40, "tuning": 10, "pilot": 5}[split]
    if source is not None:
        n = len(source["addition"][split])
    raw.mkdir(exist_ok=True, parents=True)
    for task in TASKS:
        rows = items(task, split, n, LEVELS[task]) if source is None else source[task][split]
        for cell in ("answer", *CHECKS):
            key = f"{name}_{split}_{task}_{cell}"
            path = raw / (key + ".json")
            if split != "pilot" and path.exists():
                if cell == "answer":
                    rows = json.loads(path.read_text())["rows"]
                continue
            if model is None:
                model = Decoder(name)
            start = time.perf_counter()
            data = compute(model, cell, rows)
            seconds = time.perf_counter() - start
            assert len(data) == n
            if cell == "answer":
                rows = data
            if split == "pilot":
                if cell == "answer":
                    print(rows[0]["prompt"], rows[0]["retry"], sep="\n")
                    print(judge_prompt(dict(rows[0], answer="[answer]")))
                print(key, n, "OK", flush=True)
                continue
            correct = [r["correct"] for r in rows]
            if cell == "answer":
                score = sum(correct)/n
            else:
                score = metrics(correct, [r["risk"] for r in data])["auc"]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(seconds=seconds, rows=data), indent=2)+"\n")
            tmp.replace(path)
            print(key, n, "accuracy" if cell == "answer" else "auc",
                  f"{score:.4f} {seconds:.3f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("split", choices=["pilot", "tuning", "test", "all"])
    args = parser.parse_args()
    if args.split == "all":
        decoder = Decoder(args.model)
        for split in ("pilot", "tuning", "test"):
            run(args.model, split, decoder)
    else:
        run(args.model, args.split)
