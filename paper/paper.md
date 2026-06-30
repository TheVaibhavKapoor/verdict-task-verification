# Verdict · Can GPT-2 tell when it is wrong?

**Problem 20   /   Weak verification of task completion**  
Verdict contributors · December 2026

## Abstract

We tested whether three GPT-2 checkpoints could identify their own errors on two short tasks. For each size we scored 80 greedy answers with a prompted judgement, the original token probability and a second attempt under changed wording. The judgement ranked errors below correct answers in risk, with AUROCs of 0.245–0.318. Agreement improved on this baseline but missed the registered target at every size. Tuning selected confidence at all sizes. Retaining half the answers increased accuracy by 21.25–28.75 percentage points. The arithmetic task included many easy identity sums, limiting what this tells us about verification of reasoning.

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

The original OpenAI GPT-2 checkpoints have 124M, 355M and 774M parameters. Each saw identical test inputs, 40 addition and 40 lookup prompts. Two worked examples preceded each query. The templates below show the format with illustrative values.

```
12 + 3 = 15                    A: 8, B: 3. A = 8
21 + 0 = 21                    A: 5, B: 7. B = 7
41 + 2 =                       A: 32, B: 76, C: 54. B =
```

The first operand is drawn from 10–89. Half the second operands are zero and half range from 1 to 9. Lookup alternates between three and four keys with distinct two-digit values and a uniformly sampled query key. We generated disjoint addition slices from shuffled pools and checked that lookup prompts did not recur across splits.

Calibration on seed 2011 targeted a mix of right and wrong answers. All sizes solved every zero-addend example and missed every positive-addend example in the calibration grid. Four keys proved difficult for large, prompting an additional three-key calibration. We froze the mixture before testing. Full calibration counts and seeds are in the protocol. The masked pilot on seed 2012 checked five items per task and required no change.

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

On seed 2013 we use ten items per task to select one verifier per size by mean accuracy at half coverage. Ties favour self, then confidence, then re-check. Test data use seed 2014. Each of 2,000 bootstrap draws resamples rows within each task and shares those indices across scores. We recompute cutoffs and paired differences and take percentile limits. The tuning choice stays fixed. Single-class draws are excluded only from affected AUROCs and their contrasts. Intervals are marginal and do not account for tuning uncertainty.

**Protocol** · Git commit `cf66456` · SHA-256  
`5ec70bde943f5f1e0ea29eb1f2b2ef2f6cf420ea74ddc02a6da512d877612739`

<div class="next"></div>
## 5 Results

### 5.1 H1 · Self-judgement ranked errors backwards

**Supported at every size.** The upper limits were 0.361, 0.365 and 0.440. In fact, the intervals lay entirely below chance. With the registered sign, errors tended to receive *less* evidence for No than correct answers. This is a failure of the proposed direction of use. It does not imply an absence of predictive information. We did not reverse the scores after observing this pattern.

![Error ranking by size](figures/ranking.png)

*Figure 1.* Equal-task AUROC with 95% bootstrap intervals. The dashed line marks chance. Higher is better. Each point uses the same 80 attempted answers within a model.

### 5.2 H2 · Agreement beat the prompt but missed the target

**Unsupported at every size.** All paired gains cleared 0.10 and their lower bounds exceeded zero. Yet no size reached 0.75 re-check AUROC. Medium also failed to clear chance at the lower confidence limit. A large advantage over an inverted comparator is compatible with modest absolute discrimination.

|Size|Self AUROC|Re-check AUROC|Paired difference|
|---|---|---|---|
|Small|.245 [.138, .361]|.635 [.565, .699]|+.390 [.243, .524]|
|Medium|.269 [.169, .365]|.553 [.483, .625]|+.284 [.161, .406]|
|Large|.318 [.197, .440]|.698 [.629, .769]|+.379 [.228, .531]|

The re-check was more useful on addition, where AUROC was 0.771, 0.607 and 0.775. Lookup scores were 0.500, 0.500 and 0.620. Task-specific estimates and intervals for all conditions are in the accompanying tables.

<div class="next"></div>

### 5.3 H3 · Confidence improved accuracy at half coverage

**Supported at every size.** Tuning selected confidence three times. At 50% coverage the selected policy retained the equivalent of 20 answers per task. Gains below are percentage points, with paired 95% intervals. Other columns show accuracy percentages.

|Size|All|Top 80%|Top 50%|Gain at 50%|
|---|---|---|---|---|
|Small|51.25|57.81|72.50|21.25 [8.75, 28.75]|
|Medium|56.25|64.06|80.00|23.75 [13.75, 33.75]|
|Large|56.25|65.63|85.00|28.75 [20.00, 37.50]|

![Change in selective accuracy](figures/gain.png)

*Figure 2.* Accuracy differences in fractions. The dashed line marks no change. Intervals condition on the tuning decision. H3 concerns only the selected score.

The ten-point criterion applies to the point estimate. For small, the lower limit of 8.75 points excludes zero yet permits a smaller gain than ten points. At higher coverage, the selected policy admits additional errors. Large, for example, falls from 85% to about 66% as the retained share rises from half to four fifths.

### 5.4 Exploratory · What did the re-check produce?

On lookup, small and medium completed the rephrased query ending in “is” with “the” on all 40 attempts each. Large did so on 33 of 40. All initial answers were numeric. Thus disagreement was constant for the smaller checkpoints. The format changed the kind of continuation the model supplied. These failures remain in every reported estimate.

<div class="next"></div>

## 6 Discussion

**Exploratory difficulty breakdown.** On the 20 zero-addend items per size, the models got 19, 20 and 20 right. On the 20 positive-addend items they got 0, 1 and 0 right. A score sensitive to the ease of copying the first operand could therefore rank addition errors well. The design cannot isolate a separate ability to recognise an incorrect calculation.

The registered confidence AUROCs on addition were 0.895, 0.930 and 0.985. On lookup they were 0.558, 0.693 and 0.763. The smaller gains on lookup illustrate why a system designer should examine results for each workload. A deployment consisting mostly of lookup queries could see considerably less benefit than the balanced average suggests.

A useful policy in this setting is to put the least confident outputs first in a review queue. It requires access to token scores and a batch of comparable examples. It gives no guarantee for a single item. When a trusted calculator or source table is available, direct comparison can resolve these particular tasks exactly.

## 7 Limitations

These are three related base models tested on one family of prompts per task. The self-judgement examples pair an addition with Yes and a lookup with No, confounding task and demonstration label. A different order, balanced demonstrations or an answer format constraint could change the result. Those alternatives require fresh evaluation.

The bootstrap captures variability in sampled items within tasks. It does not represent variability across prompt templates, checkpoints or tuning samples. Forty items per task yield wide intervals. Shared examples and model ancestry also limit any claim of independent replication. We did not test a trend with model size.

Finally, a gate trades throughput for accuracy. Even the strongest selected policy leaves errors among accepted outputs. In an agent workflow, review costs, the consequences of a false success and access to independent evidence should all influence the decision.

## 8 Conclusion

In this proxy, asking GPT-2 to endorse its answer was actively misleading. Repeating the task with a changed prompt improved ranking over that weak comparator but fell short of the registered target. The original token probability offered the most useful basis for deciding which answers to defer. The result supports selective review under these conditions. It leaves verification of real-world completion open.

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
|tables.md|Full test estimates and intervals|
|results/exploratory_errors.json|Exploratory counts by difficulty and retry token|

The analysis can be rerun from the archive without loading model weights. The notebook offers a smaller CPU demonstration. Its sample does not replace the registered evaluation.
