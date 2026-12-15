# Native segment data and prediction inputs

Use this reference when a prediction reads DeepSeek V4.1 native segment costs from
the PerfDB: which runs are read, what a prediction takes from them, and what the lookup,
interpolation and analytic-fallback rules allow. The
[collection guide](../../user/collector-guide.md) owns ordinary usage and the
[collector development constraints](../native-implementation-details.md) own how
measurements are collected.

The `dspark_segments` Collection of the DeepSeek V4.1 Flash collection adapter stores the
`DsparkSegmentPrefill` and `DsparkSegmentDecode` rows of the worker segments, whose
run-level columns hold the engine set-up of its run
([rows of the dspark_segments Collection](../architecture/collector-v41.md#rows-of-the-dspark_segments-collection)).
Prediction reads the rows of the completed runs it reads.

## Official native data

For the maintained V4.1 Flash MI355X dataset, use the
[official-data consumer](../../user/sglang-simulator-guide.md).
It reads the completed runs of the PerfDB measured on MI355X with the SGLang
release its server configuration names (`simulation.scheduler.backend_version`); the
`dspark_segments` rows of every one of them answer.
The Fixed and AgentX server examples name SGLang 0.5.21 and read the runs of that release
in the released PerfDB (`perfdb.sqlite`, published with a SimOpus release and not part of
the checkout). The
validation record describes runs on MI350X and at TP8
([MI350X at TP2](../validation.md#mi350x-at-tp2),
[MI355X at TP8](../validation.md#mi355x-at-tp8)) among the collections of SGLang 0.5.22
that its numbers were computed on: no Fixed or AgentX case read them.

Resolve tables through the normal SDK. Do not average conflicting observations;
preserve the original driver domains and never move
rows between native runs. Reproduce each offline configuration independently
against that same PerfDB file before plotting. Data consolidation alone is not
an accuracy gain.

Compare full keys and original cost hex values when auditing the released
PerfDB against a run-owned PerfDB. A higher row count does not
prove inclusion. Verify an actual fresh normal SDK read.

## What a prediction reads of a run

A prediction names no run. The `dspark_segments` rows of
every run it reads answer a query, by the
[coordinates of its work](../reference/native-segment-costs.md#coordinates-of-a-work-and-the-lookup);
the reader builds the query of a stored row from its `segment_kind` and the work its
columns hold (the TP size of its run, its requests and, for a decode row, its decode
facts), with the contract that names a projected request.

`load_native_segment_assets` takes two run-level columns of the rows, `acceptance_law`
and `has_cpu_seq_lens`, from the runs of its TP size that hold rows, and refuses runs
that recorded different values
([native runs](../architecture/perfdb.md#deepseek-v41-native-runs)). No prediction
reads `request_pool_capacity`, `sampler_capacity`, `padding_disabled`,
`supports_source_work` or the captured batch sizes: the graph a decode batch replays is
chosen from the capture profile of the caller.

## Measured coverage and interpolated demand

For native V4.1 segment costs, retain exact-plan measured coverage separately from
resolved workload demand. After an exact miss, a query is interpolated between the
stored points that surround it: a prefill along its batch size, new tokens and
prefix, a decode step along its graph size and prefix; the discrete coordinates stay
exact ([lookup](../reference/native-segment-costs.md#coordinates-of-a-work-and-the-lookup)).
Inspect recorded resolution, the full anchor identities and weights. Do not
count an interpolated query as a measured row or fill a missing endpoint or
graph category by approximation. Preserve
the full original P/Q demand and validate accuracy on independent request chains
or repetitions. See the [native segment contract](../architecture/deepseek-v41.md#coarse-native-worker-segments).

## Analytical fallback and cost selection

For explicit segment analytic fallback, inspect the retained calibration anchor.
Compatible prefill anchors rank by batch size, then new-token work Q, then prefix P;
decode retains batch/P ordering. Observed latency never chooses the anchor. A new
selection rule still needs independent validation and cannot fill a missing FIT
domain or turn an estimate into measured coverage. Keep serving geometry and
sampling differences separate from cost error.
See the [analytic fallback contract](../architecture/deepseek-v41.md#explicit-analytic-native-segment-fallback).

The opt-in staged `qualified_uniform_prefill_residual_v1` candidate uses only
uniform cached target prefill inside a matching FIT convex hull of logical B and
per-request P/Q. Inspect every full anchor, rational weight, source and
exact sampling recipe, including output budget. Mixed/cold/decode and unsupported
geometry keep the ordinary fallback with an explicit new-path refusal; support
does not establish interpolation accuracy or native timing qualification. Never
count these estimated residuals as measured rows or cross budget domains.

Every stored point of the runs a prediction reads may anchor the analytic fallback.
The cost selection is the `repeated_points` of `load_native_segment_assets`, which a
simulator configuration sets as `predictor.repeated_points`: `"latest"` (the default:
the run that ended last answers a point several runs measured) or `"mean"` (the mean
of those runs answers). Any other value is refused.
Verify the intended data union independently and keep any seen engineering panel
distinct from a new blind validation.

The Fixed and AgentX server examples under `docs/examples/simulator/` select
`"repeated_points": "mean"`: the mean of the runs where a TP size was collected more than
once. Where a TP size was collected once, `"mean"` and `"latest"` give the same answer.
