"""Exploratory breakdown of difficulty cues and repeated errors."""
import json
from pathlib import Path

raw = Path("results/raw")
out = {}
for model in json.loads(Path("results/results.json").read_text())["models"]:
    groups = {}
    for task in ("addition", "lookup"):
        def read(cell):
            return json.loads((raw/f"{model}_test_{task}_{cell}.json").read_text())["rows"]
        rows = read("answer")
        again = read("recheck")
        for r, a in zip(rows, again, strict=True):
            line = r["prompt"].splitlines()[-1]
            if task == "addition":
                label = "zero" if line.endswith("+ 0 =") else "positive"
            else:
                label = "keys"+str(1+line.count(","))
            for name in (label, task, "all"):
                g = groups.setdefault(name, dict(n=0, correct=0, repeated_errors=0,
                                                changed_correct=0, nonnumeric=0, retry_the=0))
                g["n"] += 1
                g["correct"] += r["correct"]
                g["repeated_errors"] += not r["correct"] and a["risk"] == 0
                g["changed_correct"] += r["correct"] and a["risk"] == 1
                g["nonnumeric"] += not r["answer"].strip().isdecimal()
                g["retry_the"] += a["second"].strip() == "the"
    out[model] = groups
Path("results/exploratory_errors.json").write_text(json.dumps(
    {"label": "Exploratory", "models": out}, indent=2)+"\n")
