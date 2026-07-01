"""Regenerate both plots and the full test tables."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

paper = Path("paper")
models = json.loads(Path("results/results.json").read_text())["models"]
names = ["Small", "Medium", "Large"]
colors = ["#9A4D19", "#006C67", "#524891"]
checks = ["self", "confidence", "recheck"]
labels = ["Self-judgement", "Confidence", "Re-check"]
plt.rcParams.update({"font.size": 11, "text.color": "#192f43", "axes.edgecolor": "white",
                     "xtick.color": "#192f43", "ytick.color": "#192f43", "svg.fonttype": "none"})


def fmt(record):
    if record["mean"] is None:
        return "—"
    lo, hi = record["ci"]
    return f'{record["mean"]:.3f} [{lo:.3f}, {hi:.3f}]'


def plot(field, title, ref, file):
    fig, ax = plt.subplots(figsize=(8.4, 3.7), layout="constrained")
    ax.set_title(title, loc="left", size=15, weight="bold", pad=36)
    ax.axvline(ref, ls="--", color="#768898", lw=1)
    for i, (check, color, label) in enumerate(zip(checks, colors, labels)):
        for j, model in enumerate(models.values()):
            stat = model["test"]["macro"][check+"_"+field]
            point = stat["mean"]
            if point is None:
                continue
            y = 2-j+.22*(1-i)
            ax.plot(stat["ci"], [y, y], color=color, lw=2)
            ax.scatter(point, y, marker="osD"[i], s=65, color=color,
                       edgecolor="white", zorder=4, label=label if j == 0 else None)
    ax.set_yticks([2, 1, 0], names)
    ax.set_ylim(-.48, 2.48)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", color="#e0e8ef")
    ax.set_axisbelow(True)
    ax.set_xlim((0, 1) if field == "auc" else (-.5, .5))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=3,
              borderaxespad=0, handlelength=1)
    fig.savefig(paper / "figures" / (file+".png"), dpi=180)
    plt.close(fig)


plot("auc", "How well does each score identify mistakes?", .5, "ranking")
plot("gain50", "Change in accuracy when retaining half the answers", 0, "gain")
lines = ["# Test estimates", "", "Point estimates with paired 95% percentile intervals. "
         "The baseline is ungated accuracy. All values are fractions.", ""]
for task in ["macro", "addition", "lookup"]:
    lines.extend(["## "+task.title(), "", "|Size|Baseline|Score|AUROC|Acc. 50%|Acc. 80%|",
                  "|---|---|---|---|---|---|"])
    for name, model in zip(names, models.values()):
        data = model["test"][task]
        for check, label in zip(checks, labels):
            fields = [name, fmt(data["baseline"]), label]
            fields += [fmt(data[check+"_"+f]) for f in ["auc", "acc50", "acc80"]]
            lines.append("|"+"|".join(fields)+"|")
    lines.append("")
lines.extend(["## Paired contrasts", "", "|Size|Re-check minus self AUROC|Gate|Gain at 50%|",
              "|---|---|---|---|"])
for name, model in zip(names, models.values()):
    data = model["test"]["macro"]
    w = model["winner"]
    lines.append(f'|{name}|{fmt(data["recheck-self_auc"])}|{w}|{fmt(data[w+"_gain50"])}|')
(paper / "tables.md").write_text("\n".join(lines)+"\n")

# From the repository root, rebuild the two-run report when both archives exist.
if Path("results/exploratory_comparison.json").exists():
    from scripts.comparison import render
    with plt.rc_context():
        plt.rcdefaults()
        render()
