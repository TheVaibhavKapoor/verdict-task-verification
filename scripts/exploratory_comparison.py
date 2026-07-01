"""Exploratory paired comparisons and within-group confidence gains."""
import json
from pathlib import Path

import numpy as np

from scripts.analyze import B, interval
from scripts.exploratory_numeric import OUT, ENDINGS, choose
from verdict.metrics import metrics
from verdict.model import MODELS


def load(path):
    return json.loads(path.read_text())["rows"]


def risk(rows):
    return np.asarray([r["risk"] for r in rows])


def selector(name):
    y = [r["correct"] for r in load(OUT/f"{name}_tuning.json")]
    aucs = [metrics(y, risk(load(OUT/f"{name}_candidate{i}.json")))["auc"] for i in range(2)]
    return {"ending": ENDINGS[choose(aucs)],
            "tuning_auc": [float(a) if np.isfinite(a) else None for a in aucs]}


def indices(rng, n):
    return np.vstack((np.arange(n), rng.integers(n, size=(B, n))))


def compare(name, n, root, seed):
    rng = np.random.default_rng(seed)
    within = np.random.default_rng(seed + 500)
    flipped, confidence = [], []
    result = {"groups": {}}
    for task in ("addition", "lookup"):
        def read(cell):
            return load(root/"raw"/f"{name}_test_{task}_{cell}.json")
        rows = read("answer")
        y = np.array([r["correct"] for r in rows])
        idx = indices(rng, n)
        score = risk(read("confidence"))
        flipped.append(1 - metrics(y[idx], risk(read("self"))[idx])["auc"])
        confidence.append(metrics(y[idx], score[idx])["auc"])
        if task == "lookup":
            old = metrics(y[idx], risk(read("recheck"))[idx])["auc"]
            numeric = load(OUT/f"{name}_test{n}.json")
            selector_ending = selector(name)["ending"]
            assert all(r["prompt"] == a["prompt"][:-2] + selector_ending
                       for r, a in zip(numeric, rows, strict=True))
            new = metrics(y[idx], risk(numeric)[idx])["auc"]
            result["lookup"] = dict(registered=interval(old), numeric=interval(new),
                                    change=interval(new-old),
                                    the=sum(r["second"].strip()=="the" for r in read("recheck")))
            labels = ["three", "four"]
            mask = np.array([r["prompt"].splitlines()[-1].count(",") == 2 for r in rows])
        else:
            labels = ["zero", "positive"]
            mask = np.array([r["prompt"].endswith("+ 0 =") for r in rows])
        for label, group in zip(labels, [mask, ~mask]):
            assert group.sum() == n//2
            sub = indices(within, n//2)
            truth = y[group][sub]
            before = truth.mean(-1)
            after = metrics(truth, score[group][sub])["acc50"]
            result["groups"][label] = dict(n=n//2, baseline=interval(before),
                                           acc50=interval(after), gain=interval(after-before))
    f, c = np.mean(flipped, axis=0), np.mean(confidence, axis=0)
    result["macro"] = dict(flipped=interval(f), confidence=interval(c), difference=interval(f-c))
    return result


if __name__ == "__main__":
    data = {}
    for model in MODELS:
        data[model] = dict(selection=selector(model))
        for n, root, seed in [(40, Path("results"), 202014), (300, Path("results/v2"), 203201)]:
            data[model][str(n)] = compare(model, n, root, seed)
    Path("results/exploratory_comparison.json").write_text(json.dumps(
        dict(label="Exploratory", models=data), indent=2, allow_nan=False)+"\n")
