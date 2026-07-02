# Differences from the brief and implementation choices

- The machine offered two CPU cores and 8 GiB. We ran one model at a time, cached repeated demonstrations and used 40 test items per task per size. One greedy token covers all gold answers. No candidate restriction was applied.
- Calibration led to an equal mix of two-digit plus zero and two-digit plus 1–9 sums. We added a three-key calibration after four keys proved hard for large, then alternated three and four keys. These mixtures make difficulty cues a potential shortcut.
- We macro-average within-task estimates. H1 tests an upper bound of .60, so an inverted score can pass. H3 selects on separate tuning items. Fractional ties prevent arbitrary choices at coverage cutoffs. The suggested effect thresholds are unchanged.
- The masked pilot required no changes. We retained every condition, including failed lookup retries. The post-test difficulty and retry breakdown is labelled Exploratory.
- The standalone notebook was run locally with cached weights. Hosted Colab and cold download time remain unverified. The optional videos were omitted. Nothing was published.

## Pre-registered replication

- Kept the original 40-item data, estimates, plots and protocol. Committed the second protocol before generating or scoring 300 new items per task for each model. Separate archives and new seeds preserve both evaluations.
- Expanded the first operand to 10–249 for both groups because the original range cannot supply 150 fresh plus-zero prompts. Templates, one-token generation, task weights, statistical tests and thresholds remain unchanged. The range shift affects comparability.
- Clarified H1 throughout. Its upper bound passes when the score points in the wrong direction. Both runs show reversed macro ranking.
- Added Exploratory paired comparisons of flipped self-judgement with confidence and numeric lookup retries with the registered retry. A separate 30-row tuning split selected the colon for small and medium and the arrow for large. Constrained decoding permits all two-digit values. H2 uses only the original retry.
- Added Exploratory half-coverage gains within each of four difficulty groups. The within-group analysis removes the gate’s ability to prefer easier groups. It leaves H3 unchanged.
- Extended the paper, tables, plots, README and tests. The notebook remains a reduced demonstration of the original study. No remote publication.

## Version 1.1.0

- Added the Exploratory within-difficulty comparison to the abstract and TL;DR, including the small model’s plus-zero exception. Both limitations sections describe the calibration miss.
- Updated authorship and citation metadata for Vaibhav Kapoor. The July 29–30 Git dates follow the requested release schedule and preserve the order of work. They are not experiment timestamps.

## Confidence gate and agent example

- Added a standalone gate, a Hugging Face token scoring helper, a CPU calculator example and an agent skill. These additions leave the registered results and protocols unchanged.
- The executable gate assigns whole items using a fixed tie order. It rounds the acceptance count down so it never exceeds the requested share. The study estimates continue to use fractional boundary ties.
- The solution commits follow the July 31 release schedule.
