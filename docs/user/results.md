# Results and validation

A completed prediction is an estimate with identified inputs. To decide what
it supports, check the model, GPU, runtime, workload and metric against the
matching support row and validation report.
[Comparison scope and accuracy](#comparison-scope-and-accuracy) states what a
result can be compared with.

## Read a prediction release

`simopus estimator --run` prints a release directory under `--output`,
by default `results/predictions/`. Start with `summary.csv` for the cases and predicted
metrics. Use `prediction-run-manifest.json` for completion, and
`prediction-results/` for detailed phase/component costs and lookup evidence.
Keep the complete release together; the CSV alone omits evidence needed to
explain a prediction.

| In `summary.csv` | Interpretation |
| --- | --- |
| `ttft_ms` | Modeled prefill/first-token time, in milliseconds; see the PD calculation paths below |
| `tpot_ms` | Mean modeled latency of the decode forwards after the first output token, in milliseconds |
| `request_throughput_per_second` | Modeled request capacity of the deployment |
| `tokens_per_second_per_gpu` | Modeled output throughput normalized by allocated GPUs |
| `tokens_per_second_per_user` | Modeled per-user output interactivity |
| `resolutions` | How the recorded lookups were answered; `extrapolated` marks a lookup outside the measured range; see below |
| `has_substitutions`, `substitutions` | Whether recorded queries used a different measured configuration; see below |

For PD TTFT, inspect the case file under `prediction-results/`:

| Case record | Calculation |
| --- | --- |
| `backend_summary.ttft_fit` is present | Empirical serving mean from [fixed PD TTFT parameters](reference/api.md#fixed-pd-ttft-parameters) |
| No `backend_summary.ttft_fit` | Prefill and transfer cost scaled by `disagg_ttft_merge_factor` |

AIPerf exports record the parameters as `metadata.pd_ttft_fit`. Compare PD TTFT
values only when both results use the same calculation path.

Compare one dimension at a time: for example, keep model, lengths and placement
fixed while comparing batch sizes. These are model-forward estimates;
[comparison scope](#comparison-scope-and-accuracy) states what they leave to a
serving simulation. The [metric reference](../developer/reference/simulation-metrics.md)
owns exact denominators and the mapping to AIPerf summaries. Example-program
CSV names differ from recipe CSV names; use that program's output description.

For decode-only `static_decode` examples, TTFT is **N/A**: prefill and the first
output token are not modeled. The numeric CSV/API field is zero; it is not a
prediction of zero serving TTFT.

At output length 1, there is no post-first-token interval: TPOT and per-user
decode rate are zero, meaning **N/A**. Static
decode-token throughput is also zero, while request capacity is computed from
prefill time. PD reports zero capacity, also N/A, when decode duration is zero;
use the `static_prefill` mode for prefill-only capacity. Such
requests can be exported without requiring a decode measurement.

## Check which configuration supplied the costs

`summary.csv` includes `has_substitutions` and `substitutions`.
If recorded queries used substitute configurations, the command also prints a warning with the
number of affected cases. `substitutions` lists each changed field, the requested value, the
measurement value used, and the reason. Repeated occurrences are listed once.

For example, the lookups of one case can select the following measurements:

| Field | Requested | Measurement used |
| --- | --- | --- |
| MLA KV cache dtype | FP8 | BF16 |
| GEMM execution mode | CUDA Graph | Eager |
| MLA attention heads | 32 | 16 |

Inspect
`requested_key`, `resolved_key`, and `substitutions` in the matching file under
`prediction-results/` before using the estimate to assess the requested configuration. A BF16
measurement does not validate FP8 execution.

`resolutions` lists how the recorded lookups of a case were answered. `exact` describes a query
match within the selected data bucket; it can coexist with configuration substitutions.
`interpolated` lies between measured points. `extrapolated` lies outside the measured range of
its operation, such as a larger batch or a longer prompt than was collected: the lookup holds
the value of the nearest measured point or continues the measured slope, and the `axes` of the
query in `prediction-results/` name the requested value and the points used. The completion
summary of `simopus estimator --run` counts the cases with such a lookup. `delegated` marks the
record of a composite operation, such as an MLA attention block, whose cost other recorded
lookups supplied; those lookups say how they were answered. In a recipe result `fallback`
marks an FFN block (`ffn_block`) priced as the sum of its three GEMM lookups because the runs
hold no measurement of the block itself; `substitutions` lists it. `sol` labels an analytic estimate
in place of a measurement; a recipe run uses none and stops instead, so its results never
hold it. Check both the lookup
resolution and the substitution fields. The summary reflects
recorded queries: decode sequences normally retain first/last step details. Absence of a recorded
substitution does not establish every unrecorded step.
See the [API reference](reference/api.md) for evidence sampling and full query records.

## Read an SGLang Simulator run

Read the original result for the execution route you used:

| Run | Result |
| --- | --- |
| Fixed-length workload | `result/result.json`, under its `formal` section |
| AgentX Harness workload | `result/profile_export_aiperf.json`; use `phase_windows.json` beside it for warmup/profiling boundaries |

Keep `run.json`, the generated configurations and logs with the results. Mount a host output
directory to preserve them after the container exits. The
[first simulation](../examples/simulator/first-simulation/README.md#read-the-results) explains the
fields of a Fixed result; the
[SGLang Simulator guide](sglang-simulator-guide.md#4-review-results) identifies
the output locations.

Latency and throughput use the virtual serving clock; host wall time measures
the CPU cost of running the simulation, as
[the time boundary](../developer/reference/simulation-metrics.md#choose-the-time-boundary-first)
explains. Preserve workload horizons, completion
populations, token numerators, GPU normalization and cache/progress assumptions
when comparing runs.

## Comparison scope and accuracy

Before comparing a prediction with measurements, match the model revision,
GPU, framework build, parallel layout, workload and metric boundary.

A Built-in Estimator result is **model-forward**: the time of the model's own
computation for a given batch and lengths, with explicitly modeled
communication or transfer terms. It holds no request queueing, scheduling,
tokenization, sampling or transport. The one exception is the mean TTFT of a PD
case and the E2E metrics derived from it: an empirical serving estimate from
fixed PD TTFT parameters, or the prefill and transfer cost scaled by
`disagg_ttft_merge_factor`, as [the `ttft_ms` row](#read-a-prediction-release)
describes. A static batch does not simulate
arrivals, and a PD capacity calculation does not execute a scheduler. The
result is a representative cost and a decode average, not a request-latency
distribution. Compare model-forward estimates with model-forward measurements.
Serving results also include scheduler, cache and request-progress behavior,
which the [SGLang Simulator](sglang-simulator-guide.md) models.

- The [built-in support matrix](built-in-estimator-support.md)
  identifies maintained configurations. [Model-forward comparisons](../developer/validation.md#built-in-estimator)
  apply to their named workloads and metric definitions.
- [V4.1 Fixed](../developer/validation.md#v41-fixed) uses supplied per-case mean
  acceptance. Its TTFT comparison exceeds the study's error bound; do not treat
  the results as an unconditional TTFT-accuracy or token-progress prediction.
  A Fixed result holds the means of its case; the percentiles over its requests
  are not predicted.
- [AgentX](../developer/validation.md#v41-agentx) uses a separate full-horizon
  request population and progress policy. Its errors and throughput denominators
  cannot be combined with Fixed into one accuracy percentage.
- The V4.1 Fixed and AgentX comparisons were computed on collections of
  DeepSeek-V4.1-Flash with SGLang 0.5.22. No comparison of a simulation on runs of SGLang
  0.5.21, the release the server examples name, with hardware
  is stated ([SGLang Simulator support](sglang-simulator-support.md#scope-and-limits)).

A repeatable result shows that the same identified inputs reproduce an estimate.
It does not establish accuracy against a GPU. Use the
[metric definitions](../developer/reference/simulation-metrics.md) and the matching
comparison report before applying a result to a deployment decision.

## Data availability

Some retained performance data, original inputs and evidence packages are
access-restricted. Public descriptions state their scope and limitations;
source availability does not imply permission to obtain or redistribute them.
Obtain authorized input files separately and keep their original identities.
