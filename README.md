<img src="assets/logo.svg" alt="Verdict" width="240">

# Verdict · Weak verification of task completion

**GPT-2’s self-judgement carried signal in the wrong direction.** H1 passes as registered. Original AUROC of .245–.318 means reversed ranking, not near-chance performance. The reversal persisted in a larger replication.

![tests](https://img.shields.io/badge/tests-17%20passed-006c67)
[![MIT](https://img.shields.io/badge/license-MIT-183449)](LICENSE)
[![Colab](https://img.shields.io/badge/Colab-CPU%20demo-orange)](notebooks/verdict_colab_demo.ipynb)

[Paper (PDF)](paper/paper.pdf) · [HTML](paper/paper.html) · [Protocol](paper/PREREGISTRATION.md) · [Replication protocol](paper/PREREGISTRATION_v2.md) · [Both runs](paper/comparison.md) · [Original tables](paper/tables.md) · [Five papers](literature/README.md)

## TL;DR

The original used **40** items per task and size. The replication used **300 fresh items** per task and size. Numbers below follow small, medium and large.

- ✅ **H1 in both runs.** The registered upper bound passes even when the score carries signal in the wrong direction. Self AUROC was .245, .269, .318 originally and .172, .276, .253 in replication. These are reversed rankings.
- ❌ **H2 in both runs.** Re-check AUROC was .635, .553, .698 originally and .630, .591, .621 in replication. It beat self-judgement but missed .75 at every size.
- ✅ **H3 in both runs.** Tuning always selected confidence. At half coverage accuracy improved by 21.25, 23.75, 28.75 points originally and 12.50, 28.50, 32.17 points in replication. All paired 95% intervals excluded zero.

Exploratory analysis suggests that confidence mostly separated easy plus-zero sums from harder sums in replication (large solved every plus-zero sum and missed every other sum, and within-group gains were near zero except for small’s 9.33-point plus-zero gain), while confidence added 11–21 percentage points within each lookup difficulty group at every size.

### Registered ranking

Difference is re-check minus self AUROC. Brackets throughout give 95% bootstrap intervals.

<!-- ranking -->

|Size|n|Self|Re-check|Difference|
|---|---|---|---|---|
|Small|40|0.245 [0.138, 0.361]|0.635 [0.565, 0.699]|0.390 [0.243, 0.524]|
|Small|300|0.172 [0.140, 0.204]|0.630 [0.599, 0.661]|0.458 [0.416, 0.501]|
|Medium|40|0.269 [0.169, 0.365]|0.553 [0.483, 0.625]|0.284 [0.161, 0.406]|
|Medium|300|0.276 [0.242, 0.313]|0.591 [0.569, 0.613]|0.315 [0.271, 0.355]|
|Large|40|0.318 [0.197, 0.440]|0.698 [0.629, 0.769]|0.379 [0.228, 0.531]|
|Large|300|0.253 [0.214, 0.290]|0.621 [0.598, 0.647]|0.369 [0.321, 0.420]|

<!-- /ranking -->

![Registered error AUROC by study and size](paper/figures/comparison.png)

### H3 · Accuracy by coverage

Accuracy is in percent. Gain is the change at half coverage in percentage points.

<!-- gains -->

|Size|n|Gate|All|80%|50%|Gain at 50%|
|---|---|---|---|---|---|---|
|Small|40|confidence|51.25|57.81|72.50|21.25 [8.75, 28.75]|
|Small|300|confidence|40.50|45.83|53.00|12.50 [9.17, 16.33]|
|Medium|40|confidence|56.25|64.06|80.00|23.75 [13.75, 33.75]|
|Medium|300|confidence|54.83|64.17|83.33|28.50 [24.83, 31.50]|
|Large|40|confidence|56.25|65.63|85.00|28.75 [20.00, 37.50]|
|Large|300|confidence|53.83|63.96|86.00|32.17 [29.00, 35.50]|

<!-- /gains -->

### Exploratory · Confidence gains within difficulty

Each column reranks within that subgroup and defers half. Gains are percentage points over that group's baseline. H3 can also benefit by accepting more easy items.

<!-- difficulty -->

|Size|n|Plus zero|Plus 1–9|3 keys|4 keys|
|---|---|---|---|---|---|
|Small|40|+5.00|+0.00|-5.00|+5.00|
|Small|300|+9.33|+0.00|+16.67|+16.00|
|Medium|40|+0.00|-5.00|+15.00|+15.00|
|Medium|300|+0.00|+0.67|+21.33|+10.67|
|Large|40|+0.00|+0.00|+5.00|+20.00|
|Large|300|+0.00|+0.00|+18.67|+18.00|

<!-- /difficulty -->

In replication, large solved every plus-zero sum and missed every positive-addend sum. Its gain within both groups was zero. Confidence still helped within both lookup lengths at every size.

### Exploratory · Flipped self-judgement versus confidence

Flipped AUROC is one minus registered self AUROC. Difference is flipped minus confidence.

<!-- flipped -->

|Size|n|Flipped|Confidence|Difference|
|---|---|---|---|---|
|Small|40|0.755 [0.639, 0.862]|0.726 [0.621, 0.827]|0.028 [-0.128, 0.182]|
|Small|300|0.828 [0.796, 0.860]|0.723 [0.675, 0.770]|0.105 [0.047, 0.169]|
|Medium|40|0.731 [0.635, 0.831]|0.811 [0.718, 0.896]|-0.080 [-0.187, 0.034]|
|Medium|300|0.724 [0.687, 0.758]|0.845 [0.814, 0.876]|-0.121 [-0.167, -0.079]|
|Large|40|0.682 [0.560, 0.803]|0.874 [0.795, 0.944]|-0.192 [-0.332, -0.050]|
|Large|300|0.747 [0.710, 0.786]|0.891 [0.864, 0.916]|-0.144 [-0.189, -0.101]|

<!-- /flipped -->

In replication the flipped score beat confidence on small by 0.105 AUROC. It trailed confidence by 0.121 on medium and 0.144 on large. All three paired intervals excluded zero.

### Exploratory · Numeric lookup retry

The registered lookup re-check often produced “the”. We tuned colon versus arrow endings on 30 held-out lookups (seed 3302), restricted outputs to integers 10–99, then used the same selected format for both runs. The table counts registered “the” responses and shows lookup AUROC. Change is numeric minus registered. H2 still uses the original re-check.

<!-- numeric -->

|Size|n|‘the’|Original|Numeric|Change|
|---|---|---|---|---|---|
|Small|40|40|0.500 [0.500, 0.500]|0.720 [0.573, 0.854]|0.220 [0.073, 0.354]|
|Small|300|300|0.500 [0.500, 0.500]|0.746 [0.694, 0.796]|0.246 [0.194, 0.296]|
|Medium|40|40|0.500 [0.500, 0.500]|0.510 [0.391, 0.640]|0.010 [-0.109, 0.140]|
|Medium|300|300|0.500 [0.500, 0.500]|0.622 [0.571, 0.671]|0.122 [0.071, 0.171]|
|Large|40|33|0.620 [0.543, 0.714]|0.893 [0.773, 0.981]|0.273 [0.133, 0.387]|
|Large|300|261|0.606 [0.575, 0.638]|0.748 [0.699, 0.797]|0.143 [0.084, 0.200]|

<!-- /numeric -->

Small and medium selected the colon, large the arrow. Replication lookup AUROC rose at all sizes. The repair changes both wording and decoding, so these results cannot isolate their individual effects.

[Exploratory scores and intervals](results/exploratory_comparison.json) · [Exploratory original failure counts](results/exploratory_errors.json)

### Original results retained

|GPT-2|Ungated|Confidence at 50%|Gain in points [95% CI]|Confidence at 80%|Confidence AUROC|
|---|---:|---:|---:|---:|---:|
|Small · 124M|51.25%|72.50%|21.25 [8.75, 28.75]|57.81%|.726|
|Medium · 355M|56.25%|80.00%|23.75 [13.75, 33.75]|64.06%|.811|
|Large · 774M|56.25%|85.00%|28.75 [20.00, 37.50]|65.63%|.874|

![AUROC by size with 95% bootstrap intervals](paper/figures/ranking.png)

## Method

A model can endorse a wrong answer. We test whether that endorsement helps decide what to release. Each original GPT-2 checkpoint answered two-shot sums and key lookups. The first operand range widened from 10–89 to 10–249 to allow 150 distinct new plus-zero items. This limits attribution to sample size. We kept task templates and equal difficulty shares. The first greedy token was frozen. We compared No versus Yes log odds, negative token log probability and disagreement after swapping operands or rephrasing the lookup. A separate evaluator matched the answer against gold. The re-check measures consistency without access to gold.

AUROC treats errors as positive. We compute each metric within each task, then average. We share row indices across conditions in 2,000 bootstrap draws. Tied cutoffs use equal fractional weights. Each protocol was committed before the corresponding test run. No test prompts overlap.

[Original estimates](results/results.json) · [Replication estimates](results/v2/results.json)

## Solution

[Confidence gate and Hugging Face helper](solution/verdict_gate.py) · [Agent skill](solution/skill/SKILL.md) · [Runnable CPU example](solution/agent_example.py)

Use one log probability per answer in a batch of comparable one-token predictions. Higher values indicate greater confidence.

```python
from solution.verdict_gate import confidence_gate

accept, review = confidence_gate([-0.1, -1.0, -5.0, -0.2], coverage=0.5)
print(accept)  # [3, 0]
print(review)  # [2, 1] — check the least confident first
```

Both lists contain original batch indices. The gate accepts the highest-ranked share, rounding the count down. A fixed local seed breaks ties reproducibly. The research tables instead average over tied choices.

### Use it with a causal model

```python
from solution.verdict_gate import answer_token_log_prob

# With a loaded Hugging Face causal LM and its tokenizer
prompt_ids = tokenizer.encode("12 + 3 = 15\n21 + 0 = 21\n41 + 2 =")
token_id, log_prob = answer_token_log_prob(model, prompt_ids)
answer = tokenizer.decode([token_id]).strip()
```

Pass the actual generated token ID as the third argument to score an existing answer. For a complete loop, run `python -m solution.agent_example` from the repository root after installation. The example uses GPT-2 small on CPU, defers half the batch and checks those sums with a calculator before reporting completion. It ran in about 20 seconds with cached weights. The first run also downloads the checkpoint.

A rank cannot certify an individual answer. Use an independent check for any required guarantee. See the skill for how to handle unavailable scores and unresolved reviews.

## Reproduce

Use Python 3.12 on Linux with Pango installed for WeasyPrint. From the repository root run the following. The analysis and rendering commands work from the archived cells without model inference.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
export OMP_NUM_THREADS=2
export PYTHONPATH="$PWD"
python -m pytest -q
python scripts/analyze.py
python scripts/analyze.py --v2
python scripts/exploratory_errors.py
python scripts/exploratory_comparison.py
python scripts/make_figures.py
python scripts/render.py
```

For fresh inference, use a clean copy and move the archive aside once. Run the loop again after interruption without moving the new cells. Calibration commands reproduce the design checks. The runner's `all` mode performs the masked pilot, tuning and test in order.

```bash
mv results/raw results/archived-raw
mv results/v2/raw results/v2/archived-raw
mv results/exploratory_raw results/archived-exploratory
for model in gpt2 gpt2-medium gpt2-large; do
  python scripts/calibrate.py "$model"
  python scripts/calibrate.py "$model" three
  python scripts/run_experiments.py "$model" all
  python scripts/replicate.py "$model"
  python scripts/exploratory_numeric.py "$model"
done
python scripts/analyze.py
python scripts/analyze.py --v2
python scripts/exploratory_errors.py
python scripts/exploratory_comparison.py
python scripts/make_figures.py
python scripts/render.py
python -m pytest -q
```

Weights come from Hugging Face under `openai-community`. For offline inference set `VERDICT_MODELS` to a directory with subdirectories named for the three checkpoints, each containing config and safetensors weights, plus vocab.json and merges.txt for gpt2. Cached and uncached computation can differ slightly in floating point.

### Both runs on two CPU threads

<!-- times -->

|Size|n|Tuning (s)|Test (s)|
|---|---|---|---|
|Small|40|2.9|12.7|
|Small|300|4.9|100.4|
|Medium|40|9.4|44.5|
|Medium|300|23.4|327.5|
|Large|40|59.6|96.5|
|Large|300|25.5|765.2|

<!-- /times -->

Original totals for reference

|Two CPU threads|Tuning seconds|Test seconds|Total cell seconds|
|---|---:|---:|---:|
|Small|2.9|12.7|15.5|
|Medium|9.4|44.5|54.0|
|Large|59.6|96.5|156.1|

Times sum unrounded cell measurements, excluding startup, downloads, calibration, pilot and analysis. To try the smaller demo, upload the linked notebook to Colab and run all cells on CPU. Local execution with cached weights took about 36 seconds.

## Layout and limitations

- `verdict/` implements decoding, inputs, scores and metrics. `scripts/` runs and analyses the study.
- `results/raw/` and `results/v2/raw/` each hold 48 ordered JSON cells. `results/exploratory_raw/` contains separate Exploratory tuning and retry records. [results.json](results/results.json) includes intervals and decisions.
- `paper/`, `literature/`, `notebooks/`, `tests/` and `assets/` contain the report, review, demo, checks and graphics. See [changes](CHANGES.md).

After we widened the first operand range to 10–249, small’s addition accuracy fell from 47.5% to 20.7%, below the 30–80% calibration target. The addition mix contains easy zero-addend items. The Yes and No demonstrations use different tasks. Estimates condition on a small tuning split and one prompt family. Deferral leaves half the requests unresolved. These results do not establish that an agent completed an external action.

## Citation

```bibtex
@misc{verdict2026,
  author = {Vaibhav Kapoor},
  title = {Verdict: Can {GPT-2} tell when it is wrong?},
  year = {2026},
  note = {Research software and paper, version 1.1.0, problem 20}
}
```
