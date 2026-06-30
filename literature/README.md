# When is a task finished?

An agent can produce a plausible answer and declare success while leaving a requirement unmet. Cemri and colleagues document verification failures in multi-agent traces. If the same evidence drives both generation and acceptance, a confident mistake can pass twice. An acceptance rule should therefore be evaluated on actual errors and on how many answers it leaves for someone else to check.

## Five papers

Titles, authors and first submission years checked against the linked arXiv records. Years refer to preprints.

1. Mert Cemri et al. (2025). [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) Human annotation of system traces informed MAST, which groups 14 failure modes into three categories including task verification. The taxonomy locates a failure in a workflow. It does not measure how well a particular score separates correct outputs from errors.
2. Saurav Kadavath et al. (2022). [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221) The authors asked models to estimate whether proposed answers were true. Performance improved with scale and access to multiple samples, with calibration sensitive to format and transfer. The effectiveness of a two-example Yes/No prompt on small base models remains uncertain.
3. Karl Cobbe et al. (2021). [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) On GSM8K a trained scorer helped select among candidate solutions and improved accuracy. That approach requires supervision and multiple candidates. How useful is a score already available during one decode?
4. Xuezhi Wang et al. (2022). [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) Sampling reasoning paths and aggregating final answers improved performance across reasoning benchmarks. Two deterministic prompts offer far less diversity. Whether their disagreement predicts error is a separate question.
5. Jie Huang et al. (2023). [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798) Asking models to revise reasoning without external feedback sometimes degraded accuracy. Revision mixes detection with repair, so a failed revision alone cannot tell us how good the detector was.

## Gap

Verdict holds the original answer fixed and ranks it three ways. It measures the value of withholding low-ranked answers on problems where an external evaluator can label every attempt exactly.
