# Simulation and serving comparison metrics

This reference owns metric names and comparison rules. Validation reports own
their original populations, formulas, values and acceptance decisions. A common
label must not silently convert an older report to a different statistic.

## Choose the time boundary first

Model-forward latency measures the work represented by the model graph.
Serving latency may also include queueing, scheduling, tokenization and transport,
under the selected client's rules. Simulator serving metrics use virtual time;
CPU wall time measures how long the simulation takes to execute on its host.
Analytical memory estimates are a separate capacity question. Compare results
only after matching these boundaries. For an output-first walkthrough, see
[results and validation](../../user/results.md).

## Required comparison identity

Every comparison table or plot declares:

- model and source revisions, GPU SKU and allocated GPU count;
- framework/runtime realization, including speculation, graph and kernel choices;
- workload, included requests, warmup, admission, grace and drain rules;
- token numerator, elapsed interval, units and aggregation order;
- prediction/reference identities, progress policy and any supplied conditions;
- test group size, exclusions, missing values and the actual acceptance rule.

Keep a matched same-stack comparison separate from agreement with a published
reference that has different runtime choices. A known configuration difference
does not authorize changing the reference values or claiming a quantified causal
effect without the corresponding evidence.

## Latency and interactivity

| Metric | Meaning and reporting requirement |
| --- | --- |
| TTFT | Time to first token under the source client's timestamp/inclusion rules; declare whether queue, transport and tokenization are included |
| E2EL | Request end-to-end latency under the same declared boundaries |
| TPOT | Source-defined time per output token; preserve its first-token exclusion, token denominator and request aggregation |
| Full-response ITL | Source-defined per-token response interval; do not substitute streaming chunk intervals or assume it is identical to TPOT |
| Mean-based interactivity | Reciprocal of the declared mean interval; for milliseconds use `1000 / mean_interval_ms`, in output tokens/s/user |
| Mean E2E normalized interactivity | For request data, compute `1 / mean(E2E seconds / actual output tokens)` across eligible requests, giving each request equal weight. When every included request produces the same OSL, this simplifies to `OSL / mean(E2E seconds)` |
| P90-based interactivity | Take the reciprocal of the source's P90 interval in seconds |

`1 / mean(interval)` differs from `mean(1 / interval)`. Taking a percentile and
taking a reciprocal also do not commute. Preserve the source's order of
operations. A missing denominator is unavailable, not zero error or infinite
speed. Labels such as "interactivity" alone are insufficient for a comparison.

A serving result's mean E2E must come from its measured request durations;
AIPerf summaries report it as `request_latency.avg` in milliseconds. A
median E2E, or an estimate assembled from TTFT and TPOT, does not establish that
measured mean. Report a missing statistic as unavailable.

In AIPerf summaries, TTFT, TPOT and E2E use `time_to_first_token`,
`inter_token_latency` and `request_latency` in milliseconds. Global output
throughput uses `output_token_throughput` in tokens/sec. Keep the original
producer and source references in metadata when projecting historical
measurements into AIPerf form. Such a projection does not claim that AIPerf
executed the original benchmark.

### Built-in Estimator metric conventions

For `static_decode`, `isl` is the starting decode history length and `osl` is the
request's output length. The static convention assigns the first output token
to prefill, so `decode_tokens = max(osl - 1, 0)`. The backend sums the modeled
forwards while growing the history, then reports their mean as `tpot_ms`.
For `osl=2`, there is one decode forward; for `osl=128`, there are 127.
`static_decode` excludes prefill cost. Use the single-forward API for a fixed-history
cost, or `static_e2e` to include prefill and decode.

For static `static_e2e`/`static_decode`, `tokens_per_s` counts decode tokens over
the modeled request duration, including batch/PP normalization. `static_prefill`
retains its one-request prefill-throughput convention. Disaggregated
`tokens_per_s` uses rate-matched requests/s times **all OSL output tokens**,
including the first token.

At OSL=1 there is no post-first-token decode interval. Static TPOT, decode-token
throughput and per-user decode interactivity retain numeric **0 for N/A**;
these values do not mean a complete one-token request is free. Read TTFT from
prefill or static E2E; `static_decode` does not model that token. PD's rate matcher
also reports zero capacity when decode duration is zero, so that OSL=1 capacity
is N/A. Use `static_prefill` for a prefill-only capacity question. Match numerator
and interval before comparing static and PD throughput.

## Throughput

Name both the numerator and normalization:

- **Output throughput:** included output tokens / declared elapsed seconds.
- **Input-plus-output throughput:** included input plus output tokens / declared
  elapsed seconds. State whether cached prompt tokens count in that numerator.
- **Per-GPU throughput:** the corresponding deployment total divided by the
  number of GPUs actually allocated to that deployment. Do not multiply that
  count again for attention-DP or use request concurrency as the GPU count.

The denominator may be the source benchmark duration or the interval from first
included submission to last included completion. Use the original metric
owner's interval; a nominal 3600-second admission horizon is not automatically
the throughput denominator.

Plot axes are presentation choices: `x` and `y` are not metric identities.
Labels and comparison joins must use the full metric definition and units.

**Fixed-window committed output** is another explicitly named metric: sum the
selected profiling requests' committed output events inside the declared virtual
window and divide by that window's duration. This can include output from a
request cancelled later. It differs from successful-request output over an
earliest-start/latest-completion envelope. Exclude warmup by request ownership
as well as timestamp, and report grace output separately. An early-ended stream
does not establish a complete fixed-window point. The selected Simulator ledger
and benchmark client own these event/inclusion definitions.

## Retained V4.1 studies

| Evidence | Interactivity | Throughput | Population and limitation |
| --- | --- | --- | --- |
| [Conditional Fixed](../validation.md#v41-fixed) | Reciprocal of reported TPOT | Input-plus-output tokens / virtual second / allocated GPU | 162 points, ten formal waves each; supplied per-point mean acceptance, not independent natural-acceptance prediction |
| [Retained AgentX](../validation.md#v41-agentx) | `1000 / original mean full-response ITL_ms` | Original input-plus-output tokens / original benchmark duration, deployment total; cached prompts follow the original convention | Nine matched 3600-second runs |

The simulations of both studies read collections of SGLang 0.5.22. No comparison of a
simulation on collections of SGLang 0.5.21, the release the server examples name, with
hardware is stated.

For the frozen AgentX study, the original client profiling records own the
included request population. A complete timed measurement can still reach its
configured grace deadline with an unfinished native request that has no
completed client metric record. Preserve `grace_period_timeout_triggered` when
explaining a changed population. A zero `cancelled_records` count in the
exported records does not establish that every submitted request completed.
Native `RequestStats.output_length` is the requested output budget, and its
latency-list entries can represent multi-token native output events. Neither
establishes completed client output tokens for a grace-excluded request.
Do not add that budget to the original successful-client throughput numerator.

Do not combine these test groups into one MAPE or label one study's metric as
another's. A given-acceptance run and a natural/candidate progress model also
remain separate comparisons even if their displayed axes match.

## Error and acceptance

For a positive reference `r_i`, point APE is
`100 * abs(prediction_i - r_i) / r_i`. MAPE is the unweighted mean of these point
APEs over the declared matched test group, unless the report explicitly defines
another weighting. A ratio of aggregate means is a different statistic.

Report zero/invalid references and missing pairs explicitly; do not silently
drop them. Retain full precision for decisions and round only display values.
Distinguish a mean-error gate, a maximum-point gate and the percentage of points
under a threshold. They answer different questions.

The conditional Fixed study requires all five complete-test group MAPEs strictly
below 20%, plus its stated guards and evidence. Four numerical passes do not
make that study accepted. Its TTFT gate remains unmet in the retained report.
Other studies retain their own gates; this reference creates no universal 20%
threshold or new accuracy acceptance.

## Diagnosing a prediction change

Match the declared comparison identity before attributing a difference to the
cost model. A scenario/layout match can support an exploratory preview while
execution or metric metadata is incomplete; it does not establish comparability.
In particular, a predicted median completion time and measured mean TTFT need
their own declared statistical interpretation.

Choose the diagnostic stage appropriate to the suspected error:

1. Compare costs for the same prepared work and observed state before execution.
2. Use explicitly conditioned event replay to inspect virtual time, inclusion
   rules and metric accounting. This does not qualify free-running scheduling.
3. Evaluate closed-loop batching, queues, cache and token progress alongside the
   final serving metrics. Supplied acceptance remains a conditional experiment.
4. Use held-out conditions for generalization or deployment decisions, such as
   configuration ranking and SLO classification, when those are the claimed use.

Record raw composition, calibration domain and adjusted estimates separately.
Missing calibration coverage does not authorize transferring a correction across
execution modes. Repeating the training shapes at another time measures repeatability
under those conditions; it does not validate unseen workloads or parallel layouts.

## Presentation and delivery

Blog labels link to the owning validation report and carry the
metric definition, reference series, units and test group. Preserve immutable JSON,
CSV and evidence bytes. Correct explanatory prose or create a newly identified
projection when a presentation needs another definition; never relabel source
values. Use the [SGLang Simulator guide](../../user/sglang-simulator-guide.md)
to choose the matching installation, recipe and report.
