"""Paired, task-stratified percentile intervals, conditional on tuning."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from verdict.metrics import metrics
from verdict.model import MODELS
from verdict.task import TASKS
from scripts.run_experiments import RAW, CHECKS

SEED = 202014
B = 2000


def interval(x):
    valid = x[1:][np.isfinite(x[1:])]
    if not np.isfinite(x[0]) or not len(valid):
        return dict(mean=None, ci=[None, None], valid=len(valid))
    return dict(mean=float(x[0]), ci=np.percentile(valid, [2.5, 97.5]).tolist(),
                valid=len(valid))


def read(model, split, task, cell, raw):
    path = raw / f"{model}_{split}_{task}_{cell}.json"
    return json.loads(path.read_text())


def task_stats(model, split, task, rng, raw, test_n):
    cells = {c: read(model, split, task, c, raw) for c in ("answer", *CHECKS)}
    y = np.array([r["correct"] for r in cells["answer"]["rows"]])
    n = len(y)
    assert n == (test_n if split == "test" else 10)
    idx = np.vstack([np.arange(n), rng.integers(n, size=(B, n))])
    data = {"baseline": y[idx].mean(-1)}
    for check in CHECKS:
        risk = np.array([r["risk"] for r in cells[check]["rows"]])
        for metric, value in metrics(y[idx], risk[idx]).items():
            data[f"{check}_{metric}"] = value
        for k in (50, 80):
            data[f"{check}_gain{k}"] = data[f"{check}_acc{k}"] - data["baseline"]
    for a, b in combinations(CHECKS, 2):
        for metric in ("auc", "acc50", "acc80"):
            data[f"{b}-{a}_{metric}"] = data[f"{b}_{metric}"] - data[f"{a}_{metric}"]
    return data, sum(v["seconds"] for v in cells.values())


def summarize(model, split, raw=RAW, test_n=40, seed=SEED):
    rng = np.random.default_rng(seed + int(split == "tuning"))
    tasks = {}
    seconds = 0
    for task in TASKS:
        tasks[task], elapsed = task_stats(model, split, task, rng, raw, test_n)
        seconds += elapsed
    a, b = tasks.values()
    tasks["macro"] = {k: (a[k]+b[k])/2 for k in a}
    stats = {t: {k: interval(v) for k, v in d.items()} for t, d in tasks.items()}
    return dict(seconds=seconds, **stats)


def decisions(test, winner):
    s = test["self_auc"]
    r = test["recheck_auc"]
    d = test["recheck-self_auc"]
    g = test[winner+"_gain50"]
    return dict(H1=s["mean"] is not None and s["mean"] <= .60 and s["ci"][1] < .60,
                H2=r["mean"] is not None and r["mean"] >= .75 and r["ci"][0] > .5
                and d["mean"] >= .10 and d["ci"][0] > 0,
                H3=g["mean"] >= .10-1e-12 and g["ci"][0] > 0)


def main(root=Path("results"), test_n=40, seed=SEED):
    results = {}
    for model in MODELS:
        tuning = summarize(model, "tuning", root/"raw", test_n, seed)
        winner = max(CHECKS, key=lambda c: round(tuning["macro"][c+"_acc50"]["mean"], 12))
        test = summarize(model, "test", root/"raw", test_n, seed)
        results[model] = dict(tuning=tuning, winner=winner, test=test,
                              supported=decisions(test["macro"], winner))
    joint = {h: all(r["supported"][h] for r in results.values()) for h in ("H1", "H2", "H3")}
    (root/"results.json").write_text(json.dumps(dict(
        resamples=B, seed=seed, models=results, supported=joint),
        indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true")
    if parser.parse_args().v2:
        main(Path("results/v2"), 300, 203201)
    else:
        main()
