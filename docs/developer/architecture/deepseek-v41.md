# DeepSeek V4.1 Flash module composition

V4.1 uses the shared UMD, operation, collector and PerfDB pipeline. This page
owns how its costs are composed. The
[V4.1 collection](collector-v41.md) page owns what is measured, and the
[native-segment cost reference](../reference/native-segment-costs.md) owns the
worker-segment lookup and analytic policies.

## Scope and limits

- The conditional worker results do not qualify the SGLang 0.5.22 module path. The
  [support matrices](../../user/README.md) own measured support.
- A registration, codec, plan, profile or source check described here is a
  software contract. It creates no measured row and establishes no coverage,
  interpolation validity, runtime qualification, multinode support or accuracy.
- Each realization (parallel layout, monokernel mode, padding, graph regime)
  needs its own measurement and independent heldouts before a claim.
- The worker segment `dsv41_dspark_segment_module` is the one V4.1 native operation:
  it is collected and predicted.
- `UMDStaticModel` rejects a single module and a module composition as
  complete model-forward estimators.
- The nine worker segments are the family graph. A node declares the
  [coordinates of its work](../reference/native-segment-costs.md#coordinates-of-a-work-and-the-lookup),
  a grid plans them and the plan gives the run points of the Collection
  ([run points](collector-v41.md#run-points)). A forward is priced for the work it
  names: a prepared forward gives it, and a [static forward](#static-forward) names
  it from its point.
- Token progress is a separate model owned by the Simulator. Costs never use
  future real acceptance, path or timing.

## Integration rules

V4.1 is a family extension of the product architecture. Every prediction route
uses family-declared work, registered operations, normal collector and PerfDB
identities and the common SDK composition executor. Native, analytical and
hybrid costs are resolution sources within this path, not parallel model engines.
The external adapter uses the
[simulator integration](sglang-simulator-integration.md).

The nine worker segments are the maintained granularity of V4.1 costs.

### Cost-boundary composition rules

| Cost boundary | Included work / scope | Combination rule |
| --- | --- | --- |
| Native worker segment | Exactly the source-owned interval for its prefill or decode segment | Source-ordered, disjoint segments may form their declared worker partition; a subset remains partial |
| Analytic/residual resolution | An estimate of one of the same declared operation scopes | It replaces/resolves that operation cost; it is not another independent stage to add |

Every selected graph preserves included/excluded work, source/profile, logical and
physical work, rank scope/reduction, units and qualification. Source event boundaries,
not labels alone, establish disjointness. Use `sum` for declared serial dependencies
and `max` only for justified overlap. Do not infer parallelism from TP/DP counts or
independently maximize modules across ranks without the corresponding synchronization.

### Observation, progress and conditional execution

The reduction of the `dspark_segments` Collection checks what the ranks observed
([what the reduction refuses](collector-v41.md#what-the-reduction-refuses)). Simulator owns
the progress model, event outcomes and request/cache state transitions. Its given-AL
policy is an explicit conditional experiment; its request-correlated candidate is
a separately validated hypothesis. Neither enters the SDK latency provider as an
implicit progress sampler. Only declared conditions or causal simulated outcomes
may select outcome-dependent work.

## Cost model

    model geometry + ordered requests + runtime realization
      -> UMD module work and composition
           -> OpSpec / CollectPlan -> row tables of the PerfDB
           -> the same queries -> composition -> bounded calibration -> provider
    independent whole-forward truth -> validation and residual diagnosis

UMD owns work/composition, OpSpec operation identity, and PerfDB rows/lookup.
SGLang Simulator owns scheduling/cache/time; AgentX owns workload/tool dependencies. Do not add a
workload-specific estimator or an integration-specific formula.

The `deepseek-v4.1-flash` collection adapter has two Collections, `dspark_segments` and
`server_prompt` ([V4.1 collection](collector-v41.md#collections)). Prediction reads their rows
([stored data](collector-v41.md#stored-data)).

Framework modules may contain fused kernels. Use source-faithful reusable boundaries, not mandatory
per-kernel decomposition. Whole-worker data is diagnostic or an explicitly selected alternative
model. Registering it as one operation does not fill module gaps.

### Static forward

A static forward is a point of the family graph: a prefill chunk of `B` equal requests
with `P` cached and `E` new tokens, or a decode step of `B` equal requests of `G`
tokens. A `UMDStaticModel` built with `native_segment_assets` prices it, and one built
without them refuses it. The family names the work of the point (`static_native_work`)
through the projection of a prepared forward (`project_native_segment_query`), with:

- the sampling settings of the stored rows of the phase and no output budget left, so
  a decode step replays the attention variant a point of a grid has;
- for a decode step, a proposal buffer that is ready and no CPU mirror of the
  sequence lengths;
- the capture profile and the source policy of the assets.

The [lookup](../reference/native-segment-costs.md#coordinates-of-a-work-and-the-lookup)
answers a point that has the coordinates of a stored row `exact`. The costs take the
cost selection and the analytic model of the assets, as those of a prepared forward
do, so a point no stored point answers raises `PerfDataNotAvailableError` in SILICON
mode.

A static configuration gives the accepted length of a decode step as
`StaticRuntimeConfig.mean_acceptance`. The prefill gives the first output token. A
decode step then accepts the whole number below the mean or the one above it, the
upper one in the share of the steps that gives the mean, and the request ends with the
step that reaches its output length: it takes `ceil((OSL - 1) / mean_acceptance)`
steps, and step `k`, counted from 0, is priced at `ISL + floor(k * mean_acceptance)`
tokens with the batch of the configuration. These are the two whole numbers and the
mean of the Simulator's `given_mean_acceptance` progress, which draws one of the two
for every forward; a static result has no draw.

## Logical layer roles

The pinned text configuration has forty target layers and three appended draft layers. It declares
compression ratios 0/1/2, KV owners 2/8/14/20, index owners 2/8/14/20/24/28/32/36, candidate owner
20, Engram layers 1/14 and DSpark target layers 37/38/39. DSpark target layers are inside the target
backbone, not the appended draft layers.

Matching roles do not certify interchangeable timing. Composition must preserve these
roles: a ratio-group median or a global correction factor can erase infrequent
source-owner and outside-hook work.

## Source ledger and boundaries

An image file existing does not prove execution. A collection run records
the detected software stack with the installed SGLang build, and the image
identifier recorded with the invocation.

| Boundary | Work and distinction to preserve |
| --- | --- |
| Attention preparation/backend/output | Projections, SWA, compression/index/candidate ownership, cache writes and reductions; logical P/Q versus physical rows |
| MoE/platform stage | Router, shared/routed experts, dispatch/combine and already-included collectives |
| mHC/platform boundary | Residual mixing, fused previous-post/next-pre work, adjacent-layer and stream ownership |
| Model loop/Engram | Hashing/Engram outside inner attention/MLP hooks; actual host/GPU placement |
| Replay tail | Full source-KV preparation, per-request tail rows, state transitions and changed DP/graph work |
| Entry/finalization/head | Embedding, final residual/norm/output and publication within the declared scope |
| DSpark | Draft, verification, selection and hidden/KV updates; dependencies and separate token progress |
| AMD monokernel | Actual fused launches, adjacent-boundary effects and served-shape guards; distinct on/off data |

The inspected model loop executes Engram before a layer call. HIP can dispatch through
forward_layer_fused_boundary or NonCudaDecoderMixin.forward_hc_pre_from_prev. The latter contains
both attention/FFN hyper-connections and can prepare the next boundary. Thus inner attention/MLP
hooks are not automatically complete additive layer costs. A complete platform layer is a
candidate composite; actual dispatch/stream and measurement controls determine final selection.

The constructor starts bounded replay at the last KV owner and prepares full source KV separately.
Platform dispatch determines actual work. Do not assume fixed tail rows for a whole ratio group.

Full graph replay does not rerun Python module hooks. CPU-range membership and unverified profiler
DispatchTask child durations are not accepted module hardware timings.
A module measurement must reproduce the selected source realization and compare kernel/route/capture
identity and independent whole-forward execution.

## Shared query and plan requirements

The first executable loop targets TP2/attention-DP1 on the SGLang 0.5.22 stack. Freeze each concrete
module contract with its collector owner before dependent implementation. Reuse UMD preparation
and OpSpec; retain historical operations when new persisted semantics differ.

Each boundary declares included/excluded work, exact implementation, phase, target/draft role,
ordered logical P/Q/history, material content/Engram assumptions, local dimensions and physical
padding/capture when relevant. Bind TP/EP/attention-DP, active/idle participation, included
communication, units, rank/group timing scope, reduction and any interpolation domain.

Predictive selectors use facts known before the associated module. Earlier simulated-stage output
may select later work. Preserve full provenance without request IDs/timestamps becoming reusable
performance keys or role differences disappearing into mean-prefix/total-token summaries.

The same description emits collection/prediction queries. Union/deduplicate compatible fixed and
AgentX demands through CollectPlan; enumerate unexpressible work and misses.

## Parallel composition and calibration

Rebind local work, rank placement, collectives, graph regimes and capacity for new TP/EP/ADP.
Reuse complete compatible identities only. TP2-to-TP4 is not division by two; ADP is not a multiplier.
Compose actual dependencies and overlap. Distinguish rank-local and distributed costs; an already
distributed cost gets no extra rank multiplier. Do not sum inclusive parent/child spans.
Idle peers can still run collectives and padded graphs.

If fusion crosses a proposed boundary, measure a necessary composite or represent a verified
dependency rather than adding guessed kernels. Monokernel and graph specializations remain
distinct realizations. Add real fabric/topology/routing for the two-node extension.

Uncalibrated composition is the baseline. First fix missing work, wrong state, double counting
and execution-regime mismatches. Repair observer perturbation at collection, not with coefficients.
Keep independent whole-forward truth separate from component training data.

Prefer a bounded correction for an attributable residual. Simple affine calibration requires
explicit phase/runtime/graph domain, source, fit evidence and coefficients, then independent
validation. Do not fit per case or silently transfer a coefficient across topology/kernel modes.
Structured discontinuities require an execution-model repair. Calibration belongs to UMD
composition/runtime ownership, not table storage or the scheduler. Empirical constants retain
their source; coverage, interpolation and accuracy are separate results.

## Evidence

Use short source/state/rank/stream/graph/warmup/observer controls and complete one real
plan-to-rows-to-query-to-composition loop. Then collect supported domains while other layouts
develop. Freeze calibration
before heldouts, validate token progress separately, and report forward, serving and reference
errors independently, including failures and gaps.

## Coarse native worker segments

The nine source-bound worker segments use the same UMD, OpSpec, CollectPlan and
PerfDB path as other operation granularities. The collector's `dspark_segments` Collection
records them ([regions of the worker call](collector-v41.md#regions-of-the-worker-call)).
Their costs cannot be added to nested layer/module costs. The [native-segment cost reference](../reference/native-segment-costs.md)
owns boundary, query identity, exact/interpolated lookup and analytic policy
details. The [prepared SDK reference](../reference/native-segment-prepared.md)
describes the SDK route that prices one segment. A prediction names no collection run
([native runs](perfdb.md#deepseek-v41-native-runs)): the segment rows of every run it
reads answer a query
([coordinates of a work](../reference/native-segment-costs.md#coordinates-of-a-work-and-the-lookup)).

### Explicit analytic native-segment fallback

The cost reference owns the
[analytic fallback](../reference/native-segment-costs.md#explicit-analytic-native-segment-fallback)
and the [uniform cached-prefill residual](../reference/native-segment-costs.md#opt-in-uniform-cached-prefill-residual-candidate).
