"""Two demonstrations per task. Split-specific data, shared across sizes."""
import random

SEEDS = {"calibration": 2011, "pilot": 2012, "tuning": 2013, "test": 2014}
TASKS = ("addition", "lookup")
ADD = "12 + 3 = 15\n21 + 0 = 21\n"
LOOK = "A: 8, B: 3. A = 8\nA: 5, B: 7. B = 7\n"


def addition(a, b):
    return dict(prompt=f"{ADD}{a} + {b} =", retry=f"{ADD}{b} + {a} =",
                gold=str(a+b))


def lookup(values, index):
    pairs = ", ".join(f"{k}: {v}" for k, v in values)
    key, gold = values[index]
    return dict(prompt=f"{LOOK}{pairs}. {key} =",
                retry=f"{LOOK}{pairs}. {key} is", gold=str(gold))


def items(task, split, n, level):
    rng = random.Random(SEEDS[split])
    rows = []
    # Draw without replacement. Reserve earlier splits' prompts for those splits.
    if task == "addition":
        easy = [(a, 0) for a in range(10, 90) if a != 21]
        hard = [(a, b) for a in range(10, 90) for b in range(1, 10)
                if (a, b) != (12, 3)]
        for pool in (easy, hard):
            random.Random(2020).shuffle(pool)
        offset = dict(calibration=0, pilot=10, tuning=15, test=25)[split]
        count = round(n * level)
        pairs = easy[offset:offset+count] + hard[offset:offset+n-count]
        rng.shuffle(pairs)
        rows = [addition(*pair) for pair in pairs]
    elif task == "lookup":
        while len(rows) < n:
            length = (3 + len(rows) % 2) if level == "mixed" else level
            keys = "ABCD"[:length]
            values = list(zip(keys, rng.sample(range(10, 100), len(keys))))
            row = lookup(values, rng.randrange(length))
            if row not in rows:
                rows.append(row)
    else:
        raise ValueError(task)
    assert len(rows) == n
    return rows
