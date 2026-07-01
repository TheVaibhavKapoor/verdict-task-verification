import hashlib
import json
from pathlib import Path

import pytest

from scripts.exploratory_numeric import choose
from verdict.model import MODELS, tokenizer
from verdict.replication import samples, previous
from verdict.task import TASKS
from verdict.verify import disagreement, judgement, confidence

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("task", TASKS)
def test_disjoint(task):
    splits = samples(task)
    assert splits == samples(task)
    used = previous(task)
    for split, rows in splits.items():
        assert len(rows) == {"tuning": 10, "exploratory": 30, "test": 300}[split]
        prompts = {r["prompt"] for r in rows}
        assert len(prompts) == len(rows) and not used.intersection(prompts)
        used.update(prompts)
        if task == "addition":
            assert sum(q.endswith("+ 0 =") for q in prompts) == len(rows)//2
        else:
            assert sum(q.splitlines()[-1].count(",") == 2 for q in prompts) == len(rows)//2


def test_wider_targets():
    tok = tokenizer()
    for i in range(10, 259):
        assert len(tok.encode(f" {i}")) == 1


def test_selection():
    assert choose([.4, .65]) == 1
    assert choose([.6, .6]) == choose([float("nan"), .8]) == 0


def test_protocol_integrity():
    for suffix, sha in [("", "5ec70bde943f5f1e0ea29eb1f2b2ef2f6cf420ea74ddc02a6da512d877612739"),
                        ("_v2", "b1b214a2ac2dcddce2affeeb1b84ce50ac4dad6dd7543abf83e8f0d09e83cb62")]:
        data = (ROOT / "paper" / f"PREREGISTRATION{suffix}.md").read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha


def test_v2_scores():
    for task in TASKS:
        splits = samples(task)
        for name in MODELS:
            for split in ("tuning", "test"):
                def cell(check):
                    path = ROOT/"results/v2/raw"/f"{name}_{split}_{task}_{check}.json"
                    return json.loads(path.read_text())["rows"]
                for spec, r, s, c, a in zip(splits[split], cell("answer"), cell("self"),
                                            cell("confidence"), cell("recheck"), strict=True):
                    assert spec.items() <= r.items()
                    assert r["correct"] == (r["answer"].strip() == r["gold"])
                    assert s["risk"] == judgement(s["yes"], s["no"])
                    assert c["risk"] == confidence(r["logp"])
                    assert a["risk"] == disagreement(r["answer"], a["second"])


def test_exploratory():
    base = ROOT/"results"
    extra = json.loads((base/"exploratory_comparison.json").read_text())["models"]
    for n, folder in [(40, base), (300, base/"v2")]:
        models = json.loads((folder/"results.json").read_text())["models"]
        for name, stats in models.items():
            macro = stats["test"]["macro"]
            ex = extra[name][str(n)]
            assert ex["macro"]["flipped"]["mean"] == pytest.approx(1-macro["self_auc"]["mean"])
            assert ex["macro"]["confidence"] == macro["confidence_auc"]
            assert ex["lookup"]["registered"] == stats["test"]["lookup"]["recheck_auc"]
            answers = json.loads((folder/"raw"/f"{name}_test_lookup_answer.json").read_text())
            checks = json.loads((base/"exploratory_raw"/f"{name}_test{n}.json").read_text())
            for r, c in zip(answers["rows"], checks["rows"], strict=True):
                assert c["prompt"] == r["prompt"][:-2] + extra[name]["selection"]["ending"]
                assert c["second"].isdigit() and 10 <= int(c["second"]) <= 99
                assert c["risk"] == disagreement(r["answer"], c["second"])
