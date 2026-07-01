"""Tables and paired plots for the two samples. No changes to v1 assets."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import json

import matplotlib.pyplot as plt

PAPER = Path("paper")
ROOT = Path("results")
RUNS = {40: ROOT, 300: ROOT/"v2"}
studies = {n: json.loads((root/"results.json").read_text())["models"] for n, root in RUNS.items()}
extra = json.loads((ROOT/"exploratory_comparison.json").read_text())["models"]
names = ["Small", "Medium", "Large"]
groups = ["zero", "positive", "three", "four"]


def pct(v):
    return str((Decimal(str(v))*100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def ci(stat, scale=1):
    decimals = 3 if scale == 1 else 2
    a, b, c = [f"{scale*v:.{decimals}f}" for v in [stat["mean"], *stat["ci"]]]
    return f"{a} [{b}, {c}]"


def table(headers, rows):
    return "\n".join("|"+"|".join(map(str, row))+"|" for row in
                     [headers, ["---"]*len(headers), *rows])


def tables():
    scores, gain, split, numeric, flipped, full, times = [], [], [], [], [], [], []
    for label, key in zip(names, studies[40]):
        for n, study in studies.items():
            d = study[key]
            e = extra[key][str(n)]
            s = d["test"]["macro"]
            w = d["winner"]
            head = [label, n]
            scores.append(head + [ci(s[f]) for f in ["self_auc", "recheck_auc", "recheck-self_auc"]])
            gain.append(head + [w, *[pct(s[f]["mean"]) for f in
                                     ("baseline", w+"_acc80", w+"_acc50")], ci(s[w+"_gain50"], 100)])
            split.append(head + [f'{100*e["groups"][g]["gain"]["mean"]:+.2f}' for g in groups])
            numeric.append(head + [e["lookup"]["the"], *[ci(e["lookup"][k]) for k in
                                                       ["registered", "numeric", "change"]]])
            flipped.append(head + [ci(e["macro"][k]) for k in ["flipped", "confidence", "difference"]])
            times.append(head + [f'{d[phase]["seconds"]:.1f}' for phase in ["tuning","test"]])
            for task in ["macro", "addition", "lookup"]:
                t = d["test"][task]
                for check in ("self", "confidence", "recheck"):
                    full.append(head+[task, check, ci(t["baseline"])] +
                                [ci(t[check+"_"+f]) for f in ("auc", "acc50", "acc80")])
    return {
        "ranking": table(["Size","n","Self","Re-check","Difference"], scores),
        "gains": table(["Size","n","Gate","All","80%","50%","Gain at 50%"], gain),
        "difficulty": table(["Size","n","Plus zero","Plus 1–9","3 keys","4 keys"], split),
        "flipped": table(["Size","n","Flipped","Confidence","Difference"], flipped),
        "numeric": table(["Size","n","‘the’","Original","Numeric","Change"], numeric),
        "times": table(["Size","n","Tuning (s)","Test (s)"], times),
        "full": table(["Size","n","Task","Check","Baseline","AUROC","50%","80%"], full)}


def paired_plot(keys, titles, source, reference, limits, xlabel, filename):
    fig, axes = plt.subplots(1, len(keys), figsize=(10, 3.25), sharey=True, layout="constrained")
    for col, (ax, key, title) in enumerate(zip(axes, keys, titles)):
        ax.set_title(title, fontsize=12, color="#183449", weight="bold", pad=10)
        ax.axvline(reference, color="#778697", ls="--", lw=1)
        for i, model in enumerate(studies[40]):
            for n, offset, color, marker in [(40, .14, "#a65422", "o"), (300, -.14, "#006c67", "D")]:
                stat = source(model, n, key)
                y = 2-i+offset
                ax.plot(stat["ci"], [y, y], color=color, lw=2)
                ax.scatter(stat["mean"], y, marker=marker, s=55, edgecolor="white", color=color,
                           zorder=4, label=f"n = {n}" if i == col == 0 else None)
        ax.set_yticks([2,1,0], names)
        ax.set_ylim(-.43,2.43)
        ax.set_xlim(*limits)
        ax.tick_params(length=0, pad=5, labelsize=10)
        ax.grid(axis="x", color="#e3eaec")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.supxlabel(xlabel, fontsize=10, color="#183449")
    fig.legend(loc="outside upper center", ncol=2, frameon=False, fontsize=11)
    fig.savefig(PAPER/"figures"/filename, dpi=180)
    plt.close(fig)


def render():
    t = tables()
    titles = {"ranking":"Error ranking · AUROC", "gains":"Selected accuracy (%) and gain (points)",
              "difficulty":"Exploratory · Within-group confidence gain (points)",
              "flipped":"Exploratory · Flipped minus confidence AUROC",
              "numeric":"Exploratory · Lookup retry AUROC and count of ‘the’",
              "times":"Cell runtimes", "full":"Full registered test estimates"}
    notes = ["# Original and replication", "Each n counts items per task. Brackets give 95% percentile intervals. "
             "The same row draws are used for paired differences. Time excludes model loading and Exploratory runs."]
    for k, title in titles.items():
        notes.extend(["## "+title, t[k]])
    (PAPER/"comparison.md").write_text("\n\n".join(notes)+"\n")
    paired_plot(["self","recheck","confidence"], ["Self-judgement","Re-check","Confidence"],
                lambda m,n,k: studies[n][m]["test"]["macro"][k+"_auc"], .5, (0,1),
                "Error AUROC   ·   dashed line marks chance", "comparison.png")
    paired_plot(groups, ["Plus zero","Plus 1–9","Three keys","Four keys"],
                lambda m,n,k: extra[m][str(n)]["groups"][k]["gain"], 0, (-.25,.65),
                "Exploratory   ·   change in accuracy at half coverage (fraction)", "exploratory_groups.png")
    for path in [PAPER/"paper.md", Path("README.md")]:
        text = path.read_text()
        for key, block in t.items():
            a, b = f"<!-- {key} -->", f"<!-- /{key} -->"
            if a in text:
                text = text.split(a)[0]+a+"\n\n"+block+"\n\n"+b+text.split(b)[1]
        path.write_text(text)


if __name__ == "__main__":
    render()
