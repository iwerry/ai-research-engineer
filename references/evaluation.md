# Evaluation and release

Freeze the data split, prompt, tool permissions, decoding parameters and budget. Tune only on validation. Score the baseline and candidate on the same test cases. Track the number of independent examples and failures. Use paired bootstrap intervals over independent groups when appropriate. If a result is inconclusive, state which additional evidence would change the decision.

Measure task success alongside latency p50/p95, throughput, cost per successful task and peak memory. Separate cold start, prefill and decoding. Keep hardware, context and concurrency fixed. Compare quantized models on quality as well as speed. Review the worst regressions by language and user group.

For agents, use isolated fixtures with synthetic secrets. Include misleading retrieved instructions, unavailable tools, duplicate requests and interrupted runs. Score final state, unauthorized side effects, retry bounds and safe recovery. Require explicit permissions for writes. Redact logs. Validate automated judges against blinded human ratings.

## Worked example

A Portuguese support assistant must cite the correct product manual. Freeze 200 held-out questions grouped by manual. Compare keyword retrieval with a candidate embedding retriever using the same generator. Predeclare a five percentage point improvement in supported answers, zero cross-customer disclosure and a two-second p95 latency limit.

Illustrative results only — 150/200 supported answers become 164/200, a gain of seven points. One answer exposes another customer's text. Block release despite the gain. Enforce tenant filtering before retrieval and add a regression fixture. Retest on fresh held-out cases. Aggregate counts alone cannot establish paired uncertainty.

For deployment, record the incumbent revision, canary size, monitoring window, owner and rollback thresholds. Verify restoration before rollout.
