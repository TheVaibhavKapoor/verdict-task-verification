"""Disjoint replication splits. The v1 generator stays frozen."""
import random

from verdict.task import addition, items, lookup


def previous(task):
    used = set()
    for split, n in (("calibration", 10), ("pilot", 5), ("tuning", 10), ("test", 40)):
        if task == "addition":
            levels = (0, 1) if split == "calibration" else (.5,)
        else:
            levels = (2, 3, 4) if split == "calibration" else ("mixed",)
        for level in levels:
            used.update(row["prompt"] for row in items(task, split, n, level))
    return used


def samples(task):
    used = previous(task)
    splits = {}
    if task == "addition":
        used.update([addition(12, 3)["prompt"], addition(21, 0)["prompt"]])
        eligible = [a for a in range(10, 250) if addition(a, 0)["prompt"] not in used]
        for split, n, seed in (("tuning", 10, 3101), ("test", 300, 3201)):
            rng = random.Random(seed)
            rows = []
            for values in ((0,), range(1, 10)):
                pool = [addition(a, b) for a in eligible for b in values]
                rows.extend(rng.sample([r for r in pool if r["prompt"] not in used], n//2))
            rng.shuffle(rows)
            used.update(r["prompt"] for r in rows)
            splits[split] = rows
    elif task == "lookup":
        for split, n, seed in (("tuning", 10, 3102), ("exploratory", 30, 3302),
                               ("test", 300, 3202)):
            rng = random.Random(seed)
            rows = []
            while len(rows) < n:
                k = 3 + len(rows) % 2
                row = lookup(list(zip("ABCD", rng.sample(range(10, 100), k))), rng.randrange(k))
                if row["prompt"] not in used:
                    rows.append(row)
                    used.add(row["prompt"])
            splits[split] = rows
    else:
        raise ValueError(task)
    return splits
