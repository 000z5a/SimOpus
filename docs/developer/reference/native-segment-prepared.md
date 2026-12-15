# Prepared native segment API

This route prices one source-owned V4.1 worker segment through `UMDStaticModel`,
the registered family callback and the common executor. It reads the native
segment costs already in the PerfDB and does not introduce another estimator,
scheduler or progress law. Whole-forward and ordinary model calls keep their
defaults and wire formats. The
[native-segment cost reference](native-segment-costs.md) owns the lookup and
analytic policies this route uses.

## Scope and limits

- The route covers TP1, TP2, TP4 and TP8 attention-DP1 work of 1 to 64 ordered
  requests and the nine phase mappings below.
- Attention-DP2 work is not priced.
- A phase is a complete source segment, not a complete worker or request. Token
  progress is not modeled, and no method here commits a simulation event.
- Loading assets or generating a plan creates no measured row, enables no new
  batch/TP/source domain and certifies no hardware execution.

## Initialize verified assets

```python
from simopus.sdk import (
    DecodeExecutionProfile, build_umd_static_model, load_native_segment_assets,
)

capture_profile = DecodeExecutionProfile.from_dict(server_capture_profile)
assets = load_native_segment_assets(
    database,
    execution_profile=capture_profile,
    tp_size=2,                              # the rows of this TP size answer
    analytic_model=analytic_model,          # or None: no analytic fallback
    source_work_policy=source_work_policy,  # or None; validated, selects no lookup
    repeated_points="mean",                 # or "latest", the default
)
model = build_umd_static_model(database, model_id, native_segment_assets=assets)
```

The loader names no run. `execution_profile` is the capture profile of the server
the forwards run on: a decode batch replays the smallest of its
`graph_capture_batches` that holds the batch, or the graph of its own size when
`graph_batch_policy` is not `pad_to_capture`. Every stage call must pass the same
profile again.

`assets.source_policy` holds `tp_size`, the GPU of the PerfDB, and two facts of the
runs of that TP size that hold rows: the acceptance law (`golden_law`) and whether the
attention backend needed the sequence lengths on the CPU
(`reference_needs_cpu_seq_lens`). Runs that recorded different values are refused, and a
PerfDB without rows of the TP size raises `PerfDataNotAvailableError`. In SOL no row
is read: with an analytic model the policy holds what the model prices, the law
`dspark_match_expected_351_v1` and no sequence lengths on the CPU.

The analytic model is its
[parameter document](native-segment-costs.md#explicit-analytic-native-segment-fallback),
which the `NativeSegmentAnalyticModel` validator checks, including its
policy, calibration and bounds, and which takes its hardware rates from the
description of the GPU of the database. The database must
explicitly use HYBRID or SOL, and the TP size must match. No coefficient is derived
from current output timings. The operation still selects stored
exact data first, applies only its declared interpolation policies and uses
analytic fallback only where its own guards allow it.

A source-work policy needs the acceptance law
`dspark_match_expected_351_v1` and TP2 or TP4. The loader validates it and records it
in the assets for the serving-simulator adapter, which passes it. It selects no
lookup: every query is looked up by the
[coordinates of its work](native-segment-costs.md#coordinates-of-a-work-and-the-lookup).
The loader does not read the column `supports_source_work` of the runs: it accepts the
policy on runs that store 0, as runs collected with SGLang 0.5.21 do.

`repeated_points` says how a point several runs measured is answered: `"latest"`, the
run that ended last, or `"mean"`, the mean of the runs.

Assets bind the initialized database and target GPU. Reopen and reload them after
the PerfDB gains native rows; do not reuse assets against another database.

## Describe one causal stage

```python
from simopus.sdk import ExtendRequestShape

requests = tuple(
    ExtendRequestShape(prefix_len=p, extend_len=q)
    for p, q in ordered_work
)
runtime = {"native_segment_stage": {
    "phase": "target_verify",
    "normalized_sampling": ordered_normalized_sampling,
    "request_metadata": ordered_request_metadata,
    "seq_lens_cpu": before_seq_lens_cpu,
    "nxt_kv_lens_cpu": before_nxt_kv_lens_cpu,
    "buffer_capacity": before_buffer_capacity,
    "buffer_device_matches": before_buffer_device_matches,
}}
result = model.estimate_prepared_forward_result(
    forward_mode="DECODE", requests=requests,
    execution_profile=capture_profile, runtime=runtime,
)
seconds = result.latency_ms / 1000
scope = result.runtime_resolved["work_scope"]
```

All seven stage fields are required; unknown fields fail. Explicit `None` means
known absence or inapplicability under the original source contract. It does not
default a missing fact. Request metadata entries are ordered
`(original_input_len, to_finish_present, input_embeds_present,
multimodal_inputs_present)` tuples or JSON arrays. The SDK projects the stage
with `project_native_segment_query`, preserving complete sampling, CPU mirrors,
graph selection, buffer high-water capacity and ordered P/Q. Missing CPU mirrors
retain the original conservative graph-selection semantics.

| Worker mode | Phase | Segment |
| --- | --- | --- |
| EXTEND | `worker_preamble` | `prefill_preamble` |
| EXTEND | `target_prefill` | `prefill_target` |
| EXTEND | `draft_kv_inject` | `prefill_draft_kv` |
| EXTEND | `worker_tail` | `prefill_tail` |
| DECODE | `worker_preamble` | `decode_preamble` |
| DECODE | `proposal` | `decode_proposal` |
| DECODE | `target_verify` | `decode_target` |
| DECODE | `accept_commit_publication` | `decode_accept_commit` |
| DECODE | `worker_tail` | `decode_tail` |

The segment names are those of the `dspark_segments` Collection of the DeepSeek V4.1 Flash
collection adapter; see [regions of the worker call](../architecture/collector-v41.md#regions-of-the-worker-call).

The derived `runtime_resolved.work_scope` holds `modeled_scope`,
`complete_worker_partition`, `unmodeled_worker_segments`,
`complete_dspark_worker_phase`, the worker phase (`native_worker_phase`,
`prefill` or `decode`) and `token_progress_modeled=false`. Scope is
derived by preparation, not selected by a caller assertion. Node and query
evidence retain original shapes,
source, resolution, anchors and weights, and name the run of each stored row that
answered (`run_id`). `runtime_input.native_segment_assets`
records the capture profile, optional analytic parameters and
source-work policy.

`estimate_prepared_forward_ms` shares this same preparation and executor and
returns only milliseconds. The structured method is preferred for adapters that
must validate coverage and retain evidence. The Simulator applies progress,
updates requests and advances its clock
only after a successful finite cost result.

## Plan identity

```python
from simopus.sdk import CollectTarget, generate_prepared_collect_plan

plan = generate_prepared_collect_plan(
    model=model_id,
    target=CollectTarget(gpu="mi355x", backend="sglang",
                            version=framework_version, profile="framework"),
    forward_mode="DECODE", execution_profile=capture_profile,
    cases=[{"requests": requests, "runtime": runtime}],
    native_segment_assets=assets,
)
```

This calls the same family preparation as the estimate above and returns a
CollectPlan that lists the operation and the
[coordinates of the work](native-segment-costs.md#coordinates-of-a-work-and-the-lookup)
of every cost the prediction looks up for those cases. The work document of a
forward is not in the plan. Each case has exactly `requests` and
`runtime`; the target profile must be `framework`, and the GPU of the assets must
be the target GPU. The callback uses the already-bound model description and
assets and performs no file I/O or timing.

The plan describes demand. The DeepSeek V4.1 Flash `dspark_segments` Collection
measures a work that is a batch of equal requests, as it measures the points of a grid
([run points](../architecture/collector-v41.md#run-points)); a ragged batch has no
run point, and its cost is interpolated between the points of grids. The Collection stores
the `DsparkSegmentPrefill` and `DsparkSegmentDecode` rows this route reads as
`dsv41_dspark_segment_module` costs, and the reader names each row with the same query contract
([rows of the dspark_segments Collection](../architecture/collector-v41.md#rows-of-the-dspark_segments-collection)).

## Runtime reuse

Native segment prediction reuses immutable parsing and preparation facts without
changing cost formulas, query identities or evidence. Every cache is bounded
and keyed by the complete immutable input: the canonical JSON text of a query
or native input, the full flat shape, the serialized analytic model,
the complete anchor group, or the contents of the model
configuration file. A changed input, model, data snapshot or configuration
therefore has another key.

- Cached: successful input validation, typed-query construction, serialized
  shapes, scalar runtime views, analytic anchor
  parsing, anchor coordinates and analytic bases, and operation-option
  keyword-name bindings.
- Never cached: observed latencies, current-query work, residual arithmetic,
  phase costs, case results or simulation outcomes. Invalid inputs are not
  retained as successful validations.
- Uncached path: inputs above a cache's size cap (1 MiB for the caches of a
  query, 256 KiB for those of a native input), non-ASCII or nonstandard inputs,
  and replaced or
  custom parser, serializer, accessor or estimator interfaces.

Public values stay detached from cache storage: `NativeForwardInput`
construction is fresh, and returned shapes, model-parameter dictionaries and
structured evidence are copies. `estimate_prepared_forward_ms` skips building
evidence metadata when no evidence recorder is active.
Selection, conflicts, anchor validity and finite positive result checks run in
both paths.
