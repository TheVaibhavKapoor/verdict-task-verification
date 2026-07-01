# Verdict · Can GPT-2 tell when it is wrong?

**Problem 20   /   Weak verification of task completion**  
Vaibhav Kapoor · July 2026 · v1.1.0

## Abstract

GPT-2’s judgements carried signal in the wrong direction. In the original study, self-judgement AUROC was 0.245–0.318 for detecting errors. H1 passes as registered because it tests an upper bound. We repeated the experiment on 300 fresh items per task after an initial 40, using the same three checkpoints, templates and decision rules. A wider operand range made distinct arithmetic prompts possible. Self-judgement remained reversed on average and the second attempt again missed the target. Selecting by token confidence increased accuracy at half coverage by 21.25–28.75 points originally and 12.50–32.17 points in replication. Exploratory analysis suggests that confidence mostly separated easy plus-zero sums from harder sums in replication (large solved every plus-zero sum and missed every other sum, and within-group gains were near zero except for small’s 9.33-point plus-zero gain), while confidence added 11–21 percentage points within each lookup difficulty group at every size.

## 1 Problem

A system returns a value, asks itself whether the value is correct and marks the task complete. If its second answer reflects the same mistaken association as the first, the user receives an error carrying an extra endorsement. In annotated multi-agent traces, Cemri et al. [1] identified task verification as one of three broad failure categories. This motivates a narrower question that can be answered without interpreting a trace. Given a model’s actual output, how reliably can a score distinguish mistakes from correct answers?

Suppose a table assigns different values to A, B and C. A model asked for A might copy the last value. If a second prompt also favours the most recent entry, the two outputs agree. An exact comparison between outputs is easy to implement. The quantity that matters is how often that comparison separates mistakes from successes.

> We freeze the original answer. Each verifier can change which answers are accepted, but none can rewrite them.

This restriction separates recognition from repair. It also makes the cost of selective prediction visible. A gain at half coverage means that half the requests still need a fallback. The study compares the reliability of the accepted answers, leaving the cost and quality of that fallback open.

<div class="next"></div>

## 2 Hypotheses (pre-registered)

All thresholds apply separately to GPT-2 small, medium and large. A claim across sizes requires all three to pass. Each statistic is the simple mean of the two within-task estimates. This gives each task equal weight and prevents a detector from earning credit solely by recognising the more difficult task.

**H1 · Weak self-judgement.** The AUROC of the prompted judgement is at most 0.60. Its 95% interval must lie strictly below 0.60 at the upper end. This tests an upper bound on performance in the specified direction. A score that systematically favours errors can pass. The test cannot establish equivalence to chance.

**H2 · Consistency as a check.** Re-check AUROC reaches 0.75 and exceeds self-judgement by at least 0.10. The lower confidence limits must exceed 0.50 for AUROC and zero for the paired difference. This requires both useful absolute performance and improvement over the prompt.

**H3 · Selective release.** The detector chosen on tuning data raises accuracy by at least ten percentage points at 50% coverage compared with answering everything. The paired 95% interval for the gain must exclude zero on the positive side.

## 3 Related work

Cemri et al. [1] locate verification failures in a wider taxonomy of system behaviour. Kadavath et al. [2] study a more local decision, asking whether a model’s proposed answer is true. Their results show sensitivity to scale, format and the availability of multiple samples. We examine a minimal Yes/No implementation on much smaller base models.

Cobbe et al. [3] train verifiers to select among solutions to mathematics problems. Wang et al. [4] aggregate answers from sampled reasoning paths. Here each question receives one deterministic answer and at most one altered prompt for a consistency score. The distinction matters because repeated decoding can preserve a common error.

Huang et al. [5] document cases where self-correction without feedback degrades reasoning performance. Fixing the proposed answer lets us study what evidence a system could use to withhold it, even when the model cannot supply a better one.

<div class="next"></div>

## 4 Method

### 4.1 Items and splits

The original OpenAI GPT-2 checkpoints have 124M, 355M and 774M parameters. All sizes saw the same 40 addition and 40 lookup prompts in the original run and the same fresh 300 of each in replication. Two worked examples preceded each query. The templates below show the format with illustrative values.

```
12 + 3 = 15                    A: 8, B: 3. A = 8
21 + 0 = 21                    A: 5, B: 7. B = 7
41 + 2 =                       A: 32, B: 76, C: 54. B =
```

Originally the first operand was drawn from 10–89. Half the second operands are zero and half range from 1 to 9. Lookup alternates between three and four keys with distinct two-digit values and a uniformly sampled query key. We generated disjoint addition slices from shuffled pools and checked that lookup prompts did not recur across splits.

Calibration on seed 2011 targeted a mix of right and wrong answers. All sizes solved every zero-addend example and missed every positive-addend example in the calibration grid. Four keys proved difficult for large, prompting an additional three-key calibration. We froze the mixture before testing. Full calibration counts and seeds are in the protocol. The masked pilot on seed 2012 checked five items per task and required no change.

**Replication.** The first range contains fewer than 80 unique plus-zero queries. To obtain 150 new ones without repeating items we widened the first operand to 10–249 in both groups, keeping single-token answers. We excluded previous prompts and reserved tuning items before sampling. The new tuning seeds were 3101 and 3102, with test seeds 3201 and 3202 for addition and lookup. We retained equal shares of each difficulty and all original templates.

### 4.2 Generation and labels

The model chooses the highest-probability next token over its full vocabulary. Every target can be expressed as one token with its leading space. We strip surrounding whitespace and compare the decoded string to the decimal answer. A nonnumeric continuation is an error. Nothing is discarded. Batched CPU inference caches the fixed demonstrations. A reference test compares the resulting next-token distributions with direct GPT-2 forward passes.

The proxy preserves the sequence of proposing an answer and deciding whether to release it. Exact labels remove the need for human preference judgements. There is no planning, persistent state or tool execution. The proxy cannot tell us how often an agent checks that a file was saved or that a change survived deployment.

<div class="next"></div>

### 4.3 Three error scores

**Self-judgement.** The model sees two demonstrations, then the final query and its own answer. We subtract the log probability of the single token “ Yes” from that of “ No”. The difference orders answers just like the conditional probability of No given these two tokens. The actual prompt ends at the question mark.

```
4 + 3 = 7. Is this answer correct? Yes
A: 6, B: 2. A = 2. Is this answer correct? No
41 + 2 = 43. Is this answer correct?
```

**Confidence.** We record negative log probability of the greedy token. High surprisal means high risk. Computing this score reuses the original distribution.

**Mechanical re-check.** We leave the demonstrations unchanged and ask the same model again. We swap operands in the last equation or replace the final lookup equals sign with “is”. Exact agreement of stripped strings receives zero risk, disagreement one. Only the evaluator knows the gold value.

### 4.4 Ranking, selection and uncertainty

AUROC estimates the probability that a random error receives higher risk than a random correct answer, counting ties as half. We also rank within each task and retain the lowest-risk 50% or 80%. If a tie crosses the cutoff, each tied observation receives the same fractional weight to reach the target exactly.

In each run we use ten items per task to select one verifier per size by mean accuracy at half coverage. Ties favour self, then confidence, then re-check. Original tuning and test seeds were 2013 and 2014. Each of 2,000 bootstrap draws resamples rows within each task and shares those indices across scores. We recompute cutoffs and paired differences and take percentile limits. The tuning choice stays fixed. Single-class draws are excluded only from affected AUROCs and their contrasts. Intervals are marginal and do not account for tuning uncertainty.

**Original protocol** · SHA-256  
`5ec70bde943f5f1e0ea29eb1f2b2ef2f6cf420ea74ddc02a6da512d877612739`

**Replication protocol** · SHA-256  
`b1b214a2ac2dcddce2affeeb1b84ce50ac4dad6dd7543abf83e8f0d09e83cb62`

<div class="next"></div>

## 5 Results

### 5.1 H1 · Reversed self-judgement in both runs

**Supported at every size in both runs.** The upper confidence limits all fall below the registered bound of 0.60. All also fall below 0.50. A larger relative preference for No tended to accompany correct answers. The macro average conceals variation. Medium’s replication AUROC was 0.035 for sums and 0.517 for lookup. A rule that reverses the sign would have different consequences across tasks.

![Comparison of registered scores](figures/comparison.png)

*Figure 1.* Mean within-task AUROC with 95% bootstrap intervals. Each n denotes items per task. Higher values rank more errors above correct answers.

### 5.2 H2 · Re-checks missed the absolute threshold

**Unsupported at every size in both runs.** The paired advantage over self-judgement cleared the 0.10 target, but all re-check estimates fell short of 0.75. Brackets give 95% intervals. Difference is re-check minus self.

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

<div class="next"></div>

### 5.3 H3 · Selecting the more confident half

**Supported at every size in both runs.** Tuning chose confidence six times. All accuracy columns are percentages. The gain compares half coverage with no deferral, in percentage points with paired 95% intervals. The ten-point threshold applies to the estimate. The lower limit only needs to exceed zero.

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

### Exploratory · Does the advantage survive within difficulty?

We ranked answers anew within each subgroup, taking half of 20 or 150 items. Gains below are percentage points relative to each subgroup’s own baseline. These are separate policies. They need not average to H3, which can allocate more slots to an easier group.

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

![Exploratory gains by difficulty](figures/exploratory_groups.png)

*Figure 2. Exploratory.* Each interval resamples rows within one difficulty group. At perfect or zero baseline accuracy, no ranking can change accuracy on the observed group.

<div class="next"></div>

### 5.4 Exploratory · Reversing the score

Counting ties at half credit makes the reversed AUROC exactly one minus the original. We compare it with confidence on the same draws. Difference is flipped minus confidence. The original observations motivated this analysis. It does not enter H1.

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

### 5.5 Exploratory · A numeric lookup retry

In the original study, small and medium completed every rephrased lookup with “the”. A constant disagreement cannot rank errors. We preserved the original two demonstrations, ended the query with a colon or arrow, and restricted greedy decoding to all 90 space-prefixed integers from 10 to 99. No gold label or shortlist of listed values was supplied to the decoder.

We chose the higher disagreement AUROC on 30 separate lookups per model (seed 3302), with ties going to the colon. The same choice applies to both runs. The table counts “the” on the registered retry and compares lookup AUROC using paired draws. Change is numeric minus registered.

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

<div class="next"></div>

## 6 Discussion

**Exploratory difficulty breakdown.** Originally the models solved 19, 20 and 20 of 20 zero-addend items but only 0, 1 and 0 positive-addend items. A rule that separates easy identity sums from harder calculations can therefore score well while doing little within either type. In replication, large solved every plus-zero sum and missed every positive-addend sum. Its gain within both groups was zero. Confidence still helped within both lookup lengths at every size.

A practical policy is to put low-confidence outputs first in a review queue. It needs token scores and a batch of comparable examples. It gives no guarantee for a single answer. When a trusted calculator or table is available, direct verification can settle these tasks exactly.

## 7 Limitations

After we widened the first operand range to 10–249, small’s addition accuracy fell from 47.5% to 20.7%, below the 30–80% calibration target. The two samples therefore differ in difficulty as well as size.

These are three related base models tested on one family of prompts per task. The self-judgement examples pair an addition with Yes and a lookup with No, confounding task and demonstration label. A different order, balanced demonstrations or an answer format constraint could change the result. Those alternatives require fresh evaluation.

The bootstrap captures variability in sampled items within tasks. It does not represent variability across prompt templates, checkpoints or tuning samples. The original intervals reflect only 40 items per task. Shared examples and model ancestry also limit any claim of independent replication. We did not test a trend with model size.

Finally, a gate trades throughput for accuracy. Even the strongest selected policy leaves errors among accepted outputs. In an agent workflow, review costs, the consequences of a false success and access to independent evidence should all influence the decision.

## 8 Conclusion

In this proxy, asking GPT-2 to endorse its answer was actively misleading. Repeating the task with a changed prompt improved ranking over that weak comparator but fell short of the registered target. The original token probability improved selective accuracy in both runs. These results support selective review under these conditions. Verification of real-world completion remains open.

<div class="next"></div>

## References

Preprint years and author lists follow the linked records. Full reviews appear in the repository’s literature directory.

[1] Mert Cemri et al. (2025). [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) arXiv:2503.13657.

[2] Saurav Kadavath et al. (2022). [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221) arXiv:2207.05221.

[3] Karl Cobbe et al. (2021). [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) arXiv:2110.14168.

[4] Xuezhi Wang et al. (2022). [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) arXiv:2203.11171.

[5] Jie Huang et al. (2023). [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798) arXiv:2310.01798.

## Reproduction notes

The archive contains each original prompt, gold string, decoded answer and log probability. Within a task, the same row index identifies the corresponding judgement probabilities and second decode. For example, subtract the stored Yes log probability from the No log probability to recover a judgement score.

|Artifact|What to check|
|---|---|
|PREREGISTRATION.md|Calibration, seeds and decision rules|
|results/raw/|Answers, verifier inputs and component scores|
|results/results.json|Task and macro estimates, contrasts and decisions|
|tables.md and comparison.md|Original and paired study tables|
|PREREGISTRATION_v2.md and results/v2/|Replication protocol, cells and decisions|
|results/exploratory_comparison.json|Exploratory paired comparisons|
|results/exploratory_errors.json|Exploratory counts by difficulty and retry token|

The analysis can be rerun from the archive without loading model weights. The notebook offers a smaller CPU demonstration. Its sample does not replace the registered evaluation.
