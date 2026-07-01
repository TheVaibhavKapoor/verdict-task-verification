# Differences from the brief and implementation choices

- The machine offered two CPU cores and 8 GiB. We ran one model at a time, cached repeated demonstrations and used 40 test items per task per size. One greedy token covers all gold answers. No candidate restriction was applied.
- Calibration led to an equal mix of two-digit plus zero and two-digit plus 1–9 sums. We added a three-key calibration after four keys proved hard for large, then alternated three and four keys. These mixtures make difficulty cues a potential shortcut.
- We macro-average within-task estimates. H1 tests an upper bound of .60, so an inverted score can pass. H3 selects on separate tuning items. Fractional ties prevent arbitrary choices at coverage cutoffs. The suggested effect thresholds are unchanged.
- The masked pilot required no changes. We retained every condition, including failed lookup retries. The post-test difficulty and retry breakdown is labelled Exploratory.
- With no supplied byline or date schedule we used a generic Verdict contributors credit, a local research Git identity and actual commit times. The standalone notebook was run locally with cached weights. Hosted Colab and cold download time remain unverified. The optional videos were omitted. Nothing was published.
