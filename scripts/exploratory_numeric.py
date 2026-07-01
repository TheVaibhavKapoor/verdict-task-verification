"""Exploratory constrained lookup retry. No access to test labels for selection."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from scripts.run_experiments import compute
from verdict.metrics import metrics
from verdict.model import Decoder, MODELS
from verdict.replication import samples
from verdict.verify import disagreement

OUT = Path("results/exploratory_raw")
ENDINGS = (":", " ->")


def retry(model, rows, ending):
    ids = [model.tok.encode(f" {i}") for i in range(10, 100)]
    assert all(len(x) == 1 for x in ids)
    prompts = [r["prompt"].removesuffix(" =") + ending for r in rows]
    scores = model.scores(prompts)[:, [x[0] for x in ids]]
    seconds = [str(i + 10) for i in scores.argmax(1).tolist()]
    return [dict(prompt=p, second=s, risk=disagreement(r["answer"], s))
            for r, p, s in zip(rows, prompts, seconds, strict=True)]


def choose(aucs):
    return 1 if np.isfinite(aucs).all() and aucs[1] > aucs[0] else 0


def run(name):
    model = Decoder(name)
    OUT.mkdir(parents=True, exist_ok=True)

    def cell(label, generate):
        path = OUT / f"{name}_{label}.json"
        if not path.exists():
            start = time.perf_counter()
            rows = generate()
            seconds = time.perf_counter() - start
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(label="Exploratory", rows=rows,
                                           seconds=seconds), indent=2)+"\n")
            tmp.replace(path)
            print("Exploratory", name, label, len(rows), f"{seconds:.2f}s", flush=True)
        return json.loads(path.read_text())["rows"]

    tune = cell("tuning", lambda: compute(model, "answer", samples("lookup")["exploratory"]))
    aucs = []
    for i, ending in enumerate(ENDINGS):
        checks = cell(f"candidate{i}", lambda: retry(model, tune, ending))
        aucs.append(metrics([r["correct"] for r in tune], [c["risk"] for c in checks])["auc"])
    ending = ENDINGS[choose(aucs)]
    print("Exploratory tuning AUROCs", aucs, "selected", repr(ending), flush=True)
    for n, root in [(40, Path("results")), (300, Path("results/v2"))]:
        rows = json.loads((root/"raw"/f"{name}_test_lookup_answer.json").read_text())["rows"]
        cell(f"test{n}", lambda: retry(model, rows, ending))


if __name__ == "__main__":
    assert sys.argv[1] in MODELS
    run(sys.argv[1])
