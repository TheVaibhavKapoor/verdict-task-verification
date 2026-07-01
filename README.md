<img src="assets/logo.svg" alt="Verdict" width="240">

# Verdict · Weak verification of task completion

GPT-2’s original token confidence raised accuracy by **21.25–28.75 percentage points** when half the answers were deferred.

![tests](https://img.shields.io/badge/tests-10%20passed-006c67)
[![MIT](https://img.shields.io/badge/license-MIT-183449)](LICENSE)
[![Colab](https://img.shields.io/badge/Colab-CPU%20demo-orange)](notebooks/verdict_colab_demo.ipynb)

[Paper (PDF)](paper/paper.pdf) · [HTML](paper/paper.html) · [Protocol](paper/PREREGISTRATION.md) · [All tables](paper/tables.md) · [Five papers](literature/README.md)

## TL;DR

- ✅ **H1** Self-judgement AUROC was .245, .269 and .318 from small to large. All upper confidence limits were below .60. The score ranked errors backwards.
- ❌ **H2** Re-check AUROC was .635, .553 and .698. All paired advantages over self exceeded .10 but none reached the absolute .75 target.
- ✅ **H3** Tuning selected confidence at every size. At 50% coverage the gains were 21.25, 23.75 and 28.75 points. All paired 95% intervals excluded zero.

|GPT-2|Ungated|Confidence at 50%|Gain in points [95% CI]|Confidence at 80%|Confidence AUROC|
|---|---:|---:|---:|---:|---:|
|Small · 124M|51.25%|72.50%|21.25 [8.75, 28.75]|57.81%|.726|
|Medium · 355M|56.25%|80.00%|23.75 [13.75, 33.75]|64.06%|.811|
|Large · 774M|56.25%|85.00%|28.75 [20.00, 37.50]|65.63%|.874|

![AUROC by size with 95% bootstrap intervals](paper/figures/ranking.png)

## Method

A model can endorse a wrong answer. We test whether that endorsement helps decide what to release. Each original GPT-2 checkpoint answered 40 sums and 40 key lookups after two demonstrations. The first greedy token was frozen. We compared No versus Yes log odds, negative token log probability and disagreement after swapping operands or rephrasing the lookup. A separate evaluator matched the answer against gold. The re-check measures consistency without access to gold.

AUROC treats errors as positive. We compute each metric within each task, then average. We share row indices across conditions in 2,000 bootstrap draws. Tied cutoffs use equal fractional weights. The [pre-registration](paper/PREREGISTRATION.md) was committed at `cf66456` before test scoring.

**Exploratory.** On every rephrased lookup, small and medium produced “the”. That left the binary disagreement score constant. See [counts](results/exploratory_errors.json).

## Use it

For a batch of comparable one-token predictions, route the least confident half to review. This example randomises ties reproducibly. The reported estimates average over ties.

```python
import numpy as np

def review_queue(log_probabilities):
    scores = np.asarray(log_probabilities)
    tie = np.random.default_rng(2014).random(len(scores))
    order = np.lexsort((tie, scores))
    return order[:len(scores)//2]  # indices for review, lowest log probability first
```

Use a trusted calculator or table when available. A rank cannot certify an individual answer.

## Reproduce

Use Python 3.12 on Linux with Pango installed for WeasyPrint. From the repository root run the following. The last four commands rebuild the published analysis, plots, Exploratory counts and paper without model inference.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
export OMP_NUM_THREADS=2
python -m pytest -q
python scripts/analyze.py
python scripts/make_figures.py
python scripts/exploratory_errors.py
python scripts/render.py
```

For fresh inference, use a clean copy and move the archive aside once. Run the loop again after interruption without moving the new cells. Calibration commands reproduce the design checks. The runner's `all` mode performs the masked pilot, tuning and test in order.

```bash
mv results/raw results/archived-raw
for model in gpt2 gpt2-medium gpt2-large; do
  python scripts/calibrate.py "$model"
  python scripts/calibrate.py "$model" three
  python scripts/run_experiments.py "$model" all
done
python scripts/analyze.py
python scripts/make_figures.py
python scripts/exploratory_errors.py
python -m pytest -q
```

Weights come from Hugging Face under `openai-community`. For offline inference set `VERDICT_MODELS` to a directory with subdirectories named for the three checkpoints, each containing config and safetensors weights, plus vocab.json and merges.txt for gpt2. Cached and uncached computation can differ slightly in floating point.

|Two CPU threads|Tuning seconds|Test seconds|Total cell seconds|
|---|---:|---:|---:|
|Small|2.9|12.7|15.5|
|Medium|9.4|44.5|54.0|
|Large|59.6|96.5|156.1|

Times sum unrounded cell measurements, excluding startup, downloads, calibration, pilot and analysis. To try the smaller demo, upload the linked notebook to Colab and run all cells on CPU. Local execution with cached weights took about 36 seconds.

## Layout and limitations

- `verdict/` implements decoding, inputs, scores and metrics. `scripts/` runs and analyses the study.
- `results/raw/` holds 48 ordered JSON cells. [results.json](results/results.json) includes intervals and decisions.
- `paper/`, `literature/`, `notebooks/`, `tests/` and `assets/` contain the report, review, demo, checks and graphics. See [changes](CHANGES.md).

The addition mix contains easy zero-addend items. The Yes and No demonstrations use different tasks. Estimates condition on a small tuning split and one prompt family. Deferral leaves half the requests unresolved. These results do not establish that an agent completed an external action.

## Citation

```bibtex
@misc{verdict2026,
  author = {{Verdict contributors}},
  title = {Verdict: Can {GPT-2} tell when it is wrong?},
  year = {2026},
  note = {Research software and paper, version 1.0.0, problem 20}
}
```
