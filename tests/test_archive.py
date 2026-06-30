"""Check each archived row against the seeded inputs and raw score components."""
import json
from pathlib import Path

import pytest
from verdict.task import items, TASKS
from verdict.verify import confidence, judgement, disagreement

ROOT = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.skipif(not (ROOT/"results.json").exists(), reason="no archived study")
def test_archive():
    study = json.loads((ROOT/"results.json").read_text())
    for name, result in study["models"].items():
        for task, level in zip(TASKS, [.5, "mixed"]):
            for split, n in [("tuning", 10), ("test", 40)]:
                def read(cell):
                    path = ROOT/"raw"/f"{name}_{split}_{task}_{cell}.json"
                    return json.loads(path.read_text())["rows"]
                answers = read("answer")
                gold = items(task, split, n, level)
                for row, spec, c, s, a in zip(answers, gold, read("confidence"),
                                               read("self"), read("recheck"), strict=True):
                    assert spec.items() <= row.items()
                    assert row["correct"] == (row["answer"].strip() == spec["gold"])
                    assert c["risk"] == confidence(row["logp"])
                    assert s["risk"] == judgement(s["yes"], s["no"])
                    assert a["risk"] == disagreement(row["answer"], a["second"])
                assert sum(r["correct"] for r in answers)/n == result[split][task]["baseline"]["mean"]
