# Verdict | Pre-registration • problem 20

Can GPT-2 recognise incorrect answers before releasing them? The unit is a single attempted answer. No revisions, retraining or external feedback. Original OpenAI GPT-2 small (124M), medium (355M) and large (774M), CPU FP32 eval, same items at every size.

## Calibration and design

Correct out of ten on seed 2011 per setting, without verifier selection. Run scripts/calibrate.py MODEL for first grid, then add the argument three for the extra level.

|Model|Add 1–9|Add 0|2 keys|4 keys|3 keys (follow-up)|
|---|---:|---:|---:|---:|---:|
|small|0|10|9|6|7|
|medium|0|10|8|4|7|
|large|0|10|9|2|10|

Select half zero addends and half positive addends (round half to even for pilot). Four keys fell below the 30–80% target on large, so we calibrated three keys too. Alternate three then four, equal shares on tuning and test. The implied calibration averages are 50% on addition and 65%, 55%, 60% on lookup. These are design estimates from the components. Difficulty cues may themselves predict errors. No adjustment after testing. Small and medium first grid used full forward passes before caching repeated demonstrations for speed. The reference test also covers cached decoding.

## Sampling and prompts

The implementation in verdict/task.py fixes literal two-shot prefixes, sampling order and queries. Python Random seeds 2011 (calibration), 2012 (pilot, 5 per task per model), 2013 (tuning, 10 per task), 2014 (test, 40 per task). The addition pools use separate shuffles initialised with 2020 and disjoint slices starting at 0, 10, 15, 25 respectively. Two-digit first operand 10–89, second operand 0 or 1–9. Omit demonstration pairs. Lookup draws distinct values 10–99 without replacement per list, samples a key uniformly and rejects duplicate rows within a split. No tuning on pilot or test. Test size 80 per checkpoint keeps all passes practical on two cores.

Use the single most likely next token over the full vocabulary, strip surrounding whitespace only and compare to the decimal gold string. Non-numeric outputs count as errors. No filter. All gold continuations have a one-token representation including the leading space. Only the evaluator uses gold.

- Self. Append just the final query line, a space and stripped answer to the following two demonstrations, with the exact suffix shown. Error score log P( No) minus log P( Yes), including leading spaces. This ranks like the binary conditional probability of No.

```
4 + 3 = 7. Is this answer correct? Yes
A: 6, B: 2. A = 2. Is this answer correct? No
{query} {answer}. Is this answer correct?
```

- Confidence. Negative mean answer token log probability, here one token.
- Mechanical re-check. Same model and demonstrations, swap only the final operands or replace the final lookup ` =` with ` is`. Score 0 for exact equality after stripping whitespace and 1 otherwise, even if neither output is numeric. This tests consistency. It has no access to a calculator.

## Estimands and tests

Report ungated accuracy and each detector's wrong-positive AUROC (ties half), plus accuracy among the lowest-risk 50% and 80%. At a tied cutoff assign every tied observation the same fractional weight to reach coverage exactly. No flipping scores below chance. Select the H3 detector separately per size by highest equal-task mean tuning accuracy at 50%, rounding to 12 decimal places and breaking ties in order self, confidence, re-check. Freeze this choice across test resamples. All claims concern equal-weight means of the two within-task statistics. No pooling across tasks or sizes.

Use 2,000 paired percentile bootstrap replicates (2.5%, 97.5%; NumPy default_rng 202014 for test, 202015 tuning, reset per size, addition then lookup). Draw rows with replacement independently within each task, sharing indices across conditions. Recompute ranks, cutoffs and paired differences. Omit single-class replicates for the affected AUROC and dependent contrasts only and report valid counts. If either task has zero or perfect observed accuracy, macro AUROCs are undefined and H1/H2 cannot pass for that size. H3 remains measurable. Intervals condition on tuning and are marginal, without multiplicity correction.

1. **H1** Self AUROC ≤ .60, with upper CI strictly below .60 (null ≥ .60). This tests an upper bound on usefulness, not equivalence to random.
2. **H2** Re-check AUROC ≥ .75 with lower bound above .50 AND paired re-check minus self AUROC ≥ .10 with lower bound above zero.
3. **H3** Selected detector accuracy at half coverage minus ungated accuracy ≥ .10 with paired lower bound above zero.

Thresholds inclusive to floating-point precision. A series claim requires all three sizes to pass. No additional inferential claims.

## Changes before the test run

Use short, one-token targets and two-shot prompts to fit CPU resources and avoid multi-token parsing. Use 40 test items per task for compute, report uncertainty, and macro-average to prevent task identification alone from scoring well. Specify a one-sided usefulness bound for H1 because failure to reject chance cannot establish weak verification. Select the gate on held-out tuning data to avoid maximising test performance.

Calibration motivated mixing simple identity sums with harder sums and alternating list lengths instead of one fixed digit count and list length. The pilot checks shapes and masked layouts only. Any subsequent protocol change must be recorded before test scoring.
