# SGLang Simulator provider

SimOpus exposes one SGLang Simulator latency-provider contract. The simulator supplies the
already-scheduled forward shape; SimOpus predicts that forward without reproducing scheduler or
cache policy.

## Contract boundary

The adapter accepts three forward modes:

- `EXTEND` and `MIXED`: one ordered request vector containing each request's new-token length and
  visible prefix length, plus the exact prefill execution profile.
- `DECODE`: one ordered vector of sequence lengths (`seq_lens`: the tokens of each request after
  the forward), plus the exact decode execution profile.

One ordinary complete simulator forward produces exactly one SimOpus call. Latency crosses
the boundary in milliseconds and is converted to seconds by the adapter. A failed prediction
does not advance the simulation clock. Staged execution is specified in
the [prepared-forward contract](#unified-prepared-forward-target).

There is no contract-version or reduction-policy selector. Call
`reduce_extend_batch(batch)` or `estimate_ragged_extend_forward_ms(...)` with the actual request
lengths and no policy argument. The `schema_version` of a persisted artifact
identifies its format and does not select runtime behavior.

The adapter is part of the SGLang Simulator source that `docker/Dockerfile` fetches at the
commit `docker/environment.py` names and installs in the SGLang of the image.
`src/simopus/cli/simulator/runtime/server.py` launches that source.
Adapters import types, factories and model configuration from `simopus.sdk`, never
from a component's implementation path. Use the read-only
`model.native_segment_assets` property to reuse a verified pair; do not inspect
private model fields or modify SDK methods.

## Configuration

```json
{
  "predictor": {
    "name": "simopus",
    "model_id": "deepseek-ai/DeepSeek-R1",
    "database_mode": "SILICON",
    "attn_kernel_impl": "cuda_graph",
    "decode_attn_kernel_impl": "cuda_graph",
    "attn_dtype": "bfloat16",
    "kv_cache_dtype": "fp8",
    "model_revision": "<full model commit>",
    "execution_profile": { "...": "exact reviewed prefill profile" },
    "decode_execution_profile": { "...": "exact reviewed decode profile" }
  }
}
```

The adapter opens the data as `PerfDB(system, backend=..., version=...)`, which finds the
PerfDB as every SimOpus command does: the directory `SIMOPUS_PERFDB_DIR` names, which is
`/perfdb` in the image. The three values are the
modeled GPU, the framework and its release, such as `0.5.22`: the SDK reads every
completed run on that GPU whose stack records that framework at that release, and a
point that several of them measured is answered by the run that ended last.
A DeepSeek V4.1 native configuration names no run: `load_native_segment_assets` takes
the TP size of `scheduler.tp_size`, and the `dspark_segments` rows of that TP size answer
([native runs](schemas.md#deepseek-v41-native-runs)). It holds the capture profile as
`native_capture_profile` and, with `HYBRID`, the
[parameter document](native-segment-costs.md#explicit-analytic-native-segment-fallback)
of the analytic model as `native_analytic_model`, each as the object itself; the SDK
takes the hardware rates of the model from the description of the modeled GPU in the
PerfDB. Its optional `repeated_points` is `latest`, the default, or
`mean`: the mean of the runs then answers a point several of them measured. The progress
kind `given_mean_acceptance` takes the mean accepted length as `mean_acceptance`, a number
from 1 to 6. Every request of a decode step commits the whole number below the mean or the
one above it, drawn once per step with the probability that keeps the mean; the mean and
`model_seed` seed the draws. The progress kind `source_golden351` takes no `mean_acceptance`:
it models the acceptance law of the AgentX benchmark, `dspark_match_expected_351_v1`, under
which the rows of its TP size must have been collected, and `model_seed` seeds its draws.
The maintained native configurations, the Fixed and AgentX server examples under
`docs/examples/simulator/`, use `repeated_points: mean`: the mean of the runs where a
TP size was collected more than once. They name the release 0.5.21. Where a TP size
was collected once, `mean` and `latest` give the same answer. `simopus simulator --run` records the
SDK revision in `run.json`
([written files](schemas.md#installed-simulator-delivery-and-results)).

Storage belongs to the SDK. Adapters open the data through `sdk.PerfDB` and load native
policy through `sdk.load_native_segment_assets(...)`.
An SDK missing the required interface fails initialization; adapters do not fall
back to reading the PerfDB as a filesystem directory.

The adapter fails closed when model geometry, dtype, framework version, topology,
profile identity, or calibrated domain does not match. With `database_mode` `SILICON`, as
above, a missing measured cost fails and no synthetic or fallback value is substituted. The
maintained native configurations set `HYBRID`: a measured cost first, the analytic model of
`native_analytic_model` otherwise. For a simulation from theory alone a provider opens the
data with `database_mode` `SOL` and passes the analytic document: the SDK then reads no
run and prices every stage with the model. The adapter of the image accepts `SILICON` and
`HYBRID` only, and no TP1, so it does not run such a simulation yet.

## SDK initialization and records

The public entry point includes the types needed by simulator initialization:

| Interface | Use |
| --- | --- |
| `build_model_description`, `ModelDescription` | Read the common UMD description of a pinned model |
| `NativeSegmentAssets`, `NativeSegmentSourcePolicy`, `NativeSegmentAnalyticModel` | Inspect typed assets returned by `load_native_segment_assets`; source and cost admission remain SDK-owned |
| `UMDStaticModel.native_segment_assets` | Read the exact already-loaded assets bound to a model, or `None`; this property cannot be assigned |
| `bind_runtime_point`, `evaluate_phase_composition`, `capture_prediction_evidence` | Bind a declared UMD runtime point, evaluate its phase composition and retain query evidence in simulator adapters |
| `PerfDataNotAvailableError` | Handle a missing measured cost without importing its reader implementation |
| `DatabaseProvenance`, `NodeEvidence`, `QueryEvidence`, `InterpolationAxis`, `SamplingInfo`, `SubstitutionEvidence` | Read or construct the existing structured prediction records |
| `SAMPLING_FIELDS` | Name the fields of the complete normalized sampling recipe; they do not establish timing or progress accuracy |

`bind_runtime_point` with `evaluate_phase_composition` prices a phase in the execution
mode the point binds, and a point that names none binds the mode of the model for either
phase. On runs whose GEMM and fused-MoE rows all record their mode, name the mode of the
phase in the point; a forward call takes `eager` for prefill and `cuda_graph` for decode
by default. The
[PerfDB design](../architecture/perfdb.md#rows-without-a-recorded-execution-mode) owns
the rule.

## Prefill call

The adapter calls:

```python
provider.estimate_ragged_extend_forward_ms(
    forward_mode=mode,
    requests=tuple(
        ExtendRequestShape(
            extend_len=request.extend_length,
            prefix_len=request.past_kv_length,
        )
        for request in batch.reqs
    ),
    execution_profile=prefill_profile,
    **runtime,
)
```

Request order is authoritative. SimOpus conserves the exact total new-token count, uses exact
ragged MLA identity for non-homogeneous batches, and applies only calibration matching the supplied
execution profile.

## Decode call

The adapter calls:

```python
provider.estimate_profiled_decode_forward_ms(
    seq_lens=tuple(request.past_kv_length for request in batch.reqs),
    execution_profile=decode_profile,
    **runtime,
)
```

Decode uses the whole-forward anchor and component contrast installed for that exact profile. It
does not collapse histories at the simulator boundary.

## Metrics

`get_metrics()["simopus"]` reports the stable contract name
`simopus-forward-latency`, the SDK version, the model revision, topology, runtime settings,
both execution profiles, and successful call counters.

## Ownership

SGLang Simulator owns request arrival, chunking, prefix-cache state, batching, and scheduling.
SimOpus owns forward-shape validation, PerfDB lookup, calibrated composition, provenance, and
failure categories. Keeping this boundary narrow prevents the two projects from implementing
different versions of scheduler behavior.

## Unified prepared-forward target

`UMDStaticModel.estimate_prepared_forward_ms` and
`estimate_prepared_forward_result` share registered family preparation and graph
execution for the bounded EXTEND/DECODE paths. The structured method
returns node/query evidence and derived scope without committing events.
The [native-segment stage descriptor](native-segment-prepared.md) is implemented
for its declared TP1, TP2, TP4 and TP8 ADP1 domain. The external adapter that translates
native ADP1 worker stages through this API is a separate upstream contribution; it keeps
its own simulator progress and starts a cold modeled draft buffer. CPU contract and
runtime checks do not establish timing qualification or accuracy.

The ordered external contributions are
[generic closed-loop scheduling](https://github.com/sgl-project/sglang/pull/44287),
[ordinary SimOpus latency and KV budgets](https://github.com/sgl-project/sglang/pull/36069),
and [bounded native staged execution](https://github.com/sgl-project/sglang/pull/48814).
AgentX integration is split into
[clock injection](https://github.com/SemiAnalysisAI/agentx-harness/pull/70) and
[coordinated transport](https://github.com/SemiAnalysisAI/agentx-harness/pull/71).
These links identify unmerged contributions, not released capabilities. Reproduce
an integration check from its recorded full SDK, SGLang and AgentX commits; retain
the exact model, data/profile and progress-policy identities separately. A host
framework update does not rewrite the physical source version of measured data.

Ordinary ragged EXTEND/MIXED and profiled DECODE APIs above remain supported.
Unsupported prepared families/modes remain explicit failures.

### Reuse existing initialization

Keep the existing `build_umd_static_model` call shape, calibration inputs and defaults.
Move external cost assembly behind SDK-owned source/profile/calibration readers and
the registered family. Existing manifest readers, typed profiles and analytic-model
readers already own these checks. Add a narrow public input only when a migrated
caller demonstrates a gap; this design introduces no generic options container,
parallel asset loader or new release format.

Preserve database mode, exact source eligibility and current lookup rules.
Adapters do not pass formulas, private node options or a model-specific alternative
engine. Existing model APIs continue to work without new arguments.

The implemented [native segment route](native-segment-prepared.md) adds the narrow
`native_segment_assets` initialization input and `runtime.native_segment_stage`.
It builds its source policy from the stored native runs and reuses the existing
native operation and its analytic model. Its complete stage, partial worker scope is
derived in `PredictionResult.runtime_resolved.work_scope`; ordinary composition
schemas are unchanged.

### One work description for collection and prediction

Retain the existing prepared-forward arguments. The structured counterpart
uses the same inputs and executor as the numeric method:

```python
# Implemented for existing prepared families and their declared EXTEND/DECODE domain.
def estimate_prepared_forward_result(
    self,
    *,
    forward_mode: str,
    requests: Sequence[ExtendRequestShape],
    execution_profile: ExtendExecutionProfile | DecodeExecutionProfile,
    runtime: Mapping[str, Any],
) -> PredictionResult: ...
```

There is no caller-selected completeness flag. The family derives cost scope and
stage from validated work and source boundaries. Existing segment descriptions
already retain `modeled_scope`, `complete_worker_partition`,
`unmodeled_worker_segments` and `complete_dspark_worker_phase`; reuse those facts.
A required complete-forward request rejects incomplete work rather than promoting
a partial graph by label.

When a stage is required, represent it once in the family's strict runtime work
descriptor. Both `generate_prepared_collect_plan` and the prediction facade pass
that same descriptor to the same pure `FamilySpec.prepare_forward`. Preserve the
existing plan case envelope (`requests`, `runtime`), existing omitted/default
behavior, plan bytes and full cost keys. No prediction-only stage keyword is added.
New stage descriptors are admitted only by their explicitly implemented realization;
unknown fields and unsupported families still fail.

| Field | Meaning and validation |
| --- | --- |
| `forward_mode` | Worker/request EXTEND/DECODE phase; prepared MIXED remains unsupported until explicitly implemented |
| `requests` | Ordered P/Q facts: P is visible cached prefix and Q is new/verification work, not committed progress |
| `execution_profile` | Exact reviewed execution/source domain; existing profiles remain valid without added fields |
| `runtime` | Strict causal work, including a stage descriptor only where the family implements it; no future real output/timing selectors |
| Derived scope | SDK output/validation evidence from the prepared graph and source coverage, not caller authority |

Preserve actual framework TARGET_VERIFY separately from the worker's `decode` phase.
Draft history, sampling, padding/capture/planner and active/idle peer facts remain
independent where the source requires them. Keep the full ordered demand and all
anchors for any validated internal approximation; no mean-prefix substitution or
B1 cost multiplied by batch is introduced at the adapter boundary.

The implementation gate is concrete: one stage descriptor must generate a normal
CollectPlan and produce the identical operation/query identity through the real
public prediction call. Pure family preparation performs
no I/O, database lookup, latency computation or random progress.

### Structured evidence and historical compatibility

Reuse the current query recorder and structured results. Complete EXTEND and DECODE
retain their existing operation, prefill/decode phase and serialization. Do not
preassign a new operation or globally bump the result schema as a prerequisite to
moving code. The current strict decoder and phase checks require explicit compatibility
work if new stage semantics cannot be represented.

For genuinely new stage evidence, choose the smallest compatible representation
during that implementation slice. It must retain derived coverage/scope, graph,
nodes, query source/resolution, data/profile identity and all selected anchors and
weights. It must not label a stage as a whole forward or relabel EXTEND as decode.
If a schema extension is necessary, old supported results remain readable, historical
byte round trips remain valid and ordinary-model writes remain unchanged. Keeping
old bytes on disk alone is not sufficient compatibility.

Existing models, SDK/CLI prediction calls, CollectPlans, PerfDB row tables,
cost keys, profiles and qualification semantics require no rewriting, conversion or
recollection. No new field is mandatory for an old supported
realization. New unsupported domains fail locally without invalidating old data.

The common result carries finite nonnegative milliseconds and inspectable provenance.
Zero is not a missing-row substitute. SDK query evidence counts evaluated costs;
Simulator event evidence identifies committed events. Given-AL provenance belongs
to the authored condition/evaluation record; it does not rewrite work Q or become
a sampled progress output of the latency API.

### Failure and clock commit

| Failure | Required behavior |
| --- | --- |
| Invalid work/profile/source/topology | Reject before cost lookup or output creation; retain the original cause |
| Missing cost | Preserve the normal typed data-unavailable failure; only a deliberately configured compatible resolver may use its declared fallback |
| Outside interpolation/FIT domain | Explicit domain refusal or the already declared resolver behavior; no clamp or nearest-profile rescue |
| Unsupported family/stage | Explicit unsupported result/error; do not call a hidden legacy estimator |
| Nonfinite/negative result or evidence failure | Fail the event; do not commit clock, progress or cache changes |

Keep existing stable SDK failure categories and adapter translation. `HYBRID` may
catch only its typed cost-unavailability case; source/qualification errors must not
be converted to analytic success. Units cross the public cost boundary in
milliseconds; the adapter performs the single seconds conversion at event commit.
Previously committed stages remain committed if a later event fails. Preserve the
failed event's authored/sampled condition; do not automatically reroll progress to
obtain a different cost or successful branch.

See [simulator integration](../architecture/sglang-simulator-integration.md)
for event ordering, cost calls and clock commits. Validate those behaviors
against the selected external adapter as well as the SDK.
