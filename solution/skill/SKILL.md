---
name: verdict-gate
description: Rank comparable model answers by token confidence and verify deferred answers before reporting task completion.
---

# Verify before reporting completion

1. Collect comparable answers from the same model and prompt family. Keep the original task inputs, answer token IDs and log probabilities. Score the actual answer token before marking any task done. Use the model's raw next-token distribution, including the original whitespace tokenization. If scores are unavailable, send the answer to a trusted check.
2. Choose the share to accept in advance. For a batch of comparable one-token answers, call `confidence_gate(log_probs, coverage=0.5)` from `solution.verdict_gate`. Higher log probabilities mean higher confidence. Accept only the highest-ranked share. A single answer at half coverage goes to review.
3. Work through the review indices from lowest confidence upward. Recompute arithmetic with a calculator, read the original lookup table, run a relevant test against the actual output, or ask a human. Resolve discrepancies using the trusted evidence. Treat a failed or unavailable check as pending. Never silently raise coverage to clear the queue.
4. Keep an audit trail of proposed answers, decisions, checks and corrections. Report completion only after resolving every deferred answer and satisfying any mandatory checks. Distinguish answers accepted by rank from independently verified answers. If every item requires verification, check all of them.

Never trust the model's own Yes/No answer to “Is this correct?” as verification. In Verdict, that score ranked errors backwards on average across the two tasks in both studies.

## Evidence boundary

The evidence covers GPT-2 small, medium and large producing one-token arithmetic and lookup answers. Much of the arithmetic gain came from separating plus-zero sums from harder sums. Confidence is a relative ranking, not proof of correctness. The study did not establish reliability for longer answers, other model families, tool execution, persistent changes or real-world completion. Validate any new policy on independent examples before relying on it.
