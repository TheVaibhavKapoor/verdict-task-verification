# Verdict | Replication protocol

Frozen before generating or scoring the replication test set. The original protocol and numbers remain intact. This is a larger replication with a wider arithmetic range. We know the original results. No replication outcomes informed these decisions.

## Sample

Original OpenAI GPT-2 small, medium and large. Identical prompts across sizes. Keep the literal two-shot generation, judgement and retry templates in verdict/task.py and verdict/verify.py, greedy full-vocabulary next token, whitespace stripping, exact decimal labels, CPU FP32. Use the original answer and risk functions unchanged. No dropping nonnumeric outputs.

Generate 300 unique test rows per task and size. Disallow any final query used in the first study's calibration (all levels), pilot, tuning or test. Reserve new tuning rows before test. Python Random with independent seeds, with addition first and lookup second in the following pairs.

- Gate selection uses 10 fresh items per task (3101, 3102). Tests use 3201 and 3202.
- Addition uses 150 zero and 150 positive second operands (5 each for tuning). The original range admits fewer than 80 distinct identity problems. Expand the first operand to 10–249 for both groups. Exclude first operands whose zero query was used previously or in demonstrations from both pools. Enumerate in ascending operand order, excluding previously used pairs and demonstrations. Sample without replacement from the zero pool, then the 1–9 pool, then shuffle together. All possible targets 10–258 fit one token. This input shift limits direct attribution of changes to sample size.
- Lookup alternates three and four keys, distinct values sampled from 10–99, query uniform, redraw collisions. Reserve 30 further lookup rows on seed 3302 before test for Exploratory format selection only.

## Estimands and decisions

Use exactly the original rules. Error risk is log P(No) minus log P(Yes) with leading spaces, negative greedy token log probability, or binary disagreement after swapping the final operands or changing the final lookup equals sign to “is”. The registered re-check stays unconstrained. Compute error-positive AUROC (half credit for ties), ungated accuracy and lowest-risk accuracy at 50% and 80% with proportional boundary ties. Average the two within-task estimates equally. Choose the H3 verifier by highest tuning macro accuracy at half coverage rounded to 12 decimal places, breaking ties self, confidence, re-check.

Use 2,000 paired percentile bootstrap draws (2.5%, 97.5%), NumPy default_rng 203201 test, 203202 tuning reset per size. Resample rows independently within task, addition then lookup, sharing indices across scores and recomputing ranks, cutoffs and contrasts. Hold the tuning choice fixed. Omit single-class draws for affected AUROCs and dependent contrasts only. If a task has one observed class, H1 and H2 cannot pass. H3 remains evaluable. Marginal intervals, no multiplicity correction.

1. H1 passes if self AUROC ≤ .60 and its upper limit is strictly below .60. Reversed signal qualifies. This does not establish chance ordering.
2. H2 requires re-check AUROC ≥ .75 with lower limit > .50 AND paired re-check minus self ≥ .10 with lower limit > 0.
3. H3 requires selected accuracy at 50% minus ungated accuracy ≥ .10 with paired lower limit > 0.

Each series claim needs all sizes to pass separately. Do not pool runs or replace original estimates.

## Exploratory only

Outside the three tests, compare 1 − self AUROC against confidence. Re-rank by confidence within each difficulty group and compare its half-coverage accuracy against the group's ungated accuracy. For the Exploratory numeric lookup retry compare two alternate endings (“:”, “ ->”) after the queried key with the original demonstrations. Constrain greedy selection to space-prefixed decimal tokens 10–99. Within size choose the higher disagreement AUROC on the separate 30 rows (first wins ties or undefined). Apply unchanged to both study samples. These checks cannot affect registration decisions.
