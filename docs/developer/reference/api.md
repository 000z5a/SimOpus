# Specialized SDK and tooling contracts

The [Python API reference](../../user/reference/api.md) owns public SDK inputs,
results and usage. This page documents the internal and extension contracts
used by developers: recipe and release records, PerfDB writing, UMD runtime binding,
stack identity, collection tooling and the source-qualified native calls.

Source-qualified APIs retain their model, source and profile admission.
An exported name alone does not extend a support-matrix row. The
[architecture](../architecture/overview.md) defines component ownership.


## Public SDK reference

| Task | Owner |
| --- | --- |
| Predict latency, run recipes or inspect model work | [Estimator API](../../user/reference/api.md#estimator) |
| Collect measurements into the PerfDB | [Collector API](../../user/reference/api.md#collector) |
| Read or inspect performance data | [PerfDB API](../../user/reference/api.md#perfdb) |
| Interpret returned costs and records | [Prediction results](../../user/reference/api.md#prediction-result-types) |

## Recipe and release contracts

`sdk/estimator/` owns Benchmark Recipes and prediction execution; shared release records live in `sdk/contracts/`.
This section defines release-tooling contracts;
[Versioned contract schemas](schemas.md) owns exact payload and identity rules.
“Versioned” here refers only to the internal `schema_version` format discriminator: each contract has
one current form and no externally named `v1` API. `simopus.schema.SCHEMA_REGISTRY` and the
validation errors name the recipe and release contracts with the prefix `dashboard.`, such as
`dashboard.benchmark_recipe`.

```python
from simopus.sdk import (
    BenchmarkRecipe,
    ExpandedCaseSet,
    expand_recipe,
    load_benchmark_recipe,
    write_json_contract,
)

recipe: BenchmarkRecipe = load_benchmark_recipe("recipe.yaml")
expanded: ExpandedCaseSet = expand_recipe(recipe)

print(recipe.comparison_contract_dict())
print([case.case_id for case in expanded.cases])
write_json_contract(expanded, "expanded-cases.json")
```

The [public reference](../../user/reference/api.md#prediction-recipes-and-saved-results)
lists the recipe and release names that `simopus.sdk` exports.
`write_json_contract`, also imported from `simopus.sdk`, writes canonical
newline-terminated JSON; for an expanded case set its Runtime envelopes use the
static and disaggregated runtime types. Every `from_dict` strictly validates its current schema version and
fixed fields.

`RunIdentity` under `simopus.sdk.contracts.run_identity` is the shared, storage-neutral provenance contract for
external GPU work. SimOpus intentionally exposes no endpoint resolver or remote
execution API.

## PerfDB catalog and writing

The released PerfDB is the SQLite file `perfdb.sqlite`, published with a SimOpus release
and not part of the checkout. The package does not include the measured data: keep the
file in a directory of your own and name that directory with `--perfdb-dir` or
`SIMOPUS_PERFDB_DIR`. `list_runs("/path/to/perfdb-dir")` lists its runs.

The [public PerfDB API](../../user/reference/api.md#sqlite-files) owns `init_perfdb`,
`require_perfdb` and `check_perfdb`. Tooling also imports these names from `simopus.sdk`:

| Name | Use |
| --- | --- |
| `resolve_perfdb_dir(perfdb_dir=None, *, purpose="read")`, `PERFDB_DIR_ENVIRONMENT`, `PERFDB_FILENAME` | Find the PerfDB directory from the argument or `SIMOPUS_PERFDB_DIR` |
| `PerfDBWriteError` | The PerfDB refused what a Collection, the collect session or a registry change wrote, or `init_perfdb` found a `perfdb.sqlite` that it was not told to replace |
| `OpSpec`, `PlanField`, `put_operation(spec)`, `delete_operation(name)`, `put_dispatch(...)`, `delete_dispatch(...)`, `put_kernel_source(name, kind, env)` | Change the [operation registry and the dispatch rows](../architecture/perfdb.md#change-the-registry-or-the-dispatch-rows) of the active PerfDB |
| `use_database(location, *, writable=False, create=False)` | Context manager that makes a PerfDB directory or file the active PerfDB inside the block; a program that changes the registry of a PerfDB opens it with `writable=True`. With `create=True` the database file need not exist yet and is opened for writing |
| `describe_registry(path)` | The kernel sources, the operations with their plan fields and the dispatch rows of a file as plain data, for comparing two versions of a PerfDB. The file becomes the active PerfDB of the process |

`simopus.sdk.perfdb.calibration.calibrated_models(run_ids)` lists the models that have a
`layer_overhead` entry of one of the runs in the active PerfDB.
`simopus.sdk.perfdb.pd_ttft.stored_pd_ttft_fit(model_path, run_id)`
reads one `pd_ttft` calibration entry of the active PerfDB; the
[public API](../../user/reference/api.md#fixed-pd-ttft-parameters) stores one. See
[fixed PD serving TTFT parameters](../architecture/perfdb.md#fixed-pd-serving-ttft-parameters).

The [PerfDB architecture](../architecture/perfdb.md) explains runs, row classes, what
a prediction reads and the engine of the process.


### Store functions

`simopus.sdk.perfdb.store` is what the collection session and `PerfDB` call.
Every function opens its own short session on the active PerfDB
(`simopus.sdk.perfdb.engine`); callers pass rows, names and run ids, never a connection.
The following is a schematic lifecycle of one run. Ordinary collection uses the
Collector instead of calling these functions.

```python
from simopus.sdk.perfdb import engine, store
from simopus.sdk.perfdb.schema import Gemm

engine.configure("/data/perfdb", writable=True)
run_id = store.start_run("mi355x")                # status "running"
store.set_run_stack(run_id, stack)                # the mapping probe_stack returns
store.insert([Gemm(run_id=run_id, kernel_source="hipblaslt", quant="bfloat16",
                   exec_mode="eager", m=1, n=4096, k=4096, latency_ms=0.021)])
store.finish_run(run_id)                          # "completed" or "failed"
store.count_run_rows(run_id)                      # {"gemm": 1}
```

| Function | Stores or returns |
| --- | --- |
| `start_invocation(command, *, plan=None, image=None, source_revision=None, started_at=None)`, `invocation(invocation_id)` | Store one collect command (its command line and complete plan, and the image and the SimOpus revision it is given) and return its `invocation_id`; one stored command as a mapping (`invocation_id`, `started_at`, `command`, `plan`, `image`, `source_revision`) or `None`. `simopus.sdk.start_invocation(perfdb_dir, command, *, plan=None, image=None)` passes the commit of the SimOpus that executes it as `source_revision` |
| `start_run(gpu, *, model=None, invocation_id=None, started_at=None)` | A `running` run on `gpu` and its id, bound to `model` when given and belonging to the collect command `invocation_id`; requires a `gpu` row for the GPU |
| `bind_run_model(run_id, model)` | Bind a run without a model to `model` before anything is measured; a run of the same model stays as it is, a run of another model raises `PerfDBWriteError` |
| `allocate_starts(run_id, count)` | Give `count` starts of a target the next places of the run (`run.num_starts`) and return the first, so the `position` of `server_run` and `trace_run` rows is unique within the run across several `collect` calls |
| `set_run_stack(run_id, stack)` | Record the software stack from a mapping with the `STACK_FIELDS`. A later call with different stack values raises `PerfDBWriteError` |
| `insert(rows)` | Row objects through their `collection_<row>` views, all of one call or none; returns the count |
| `finish_run(run_id, status="completed", ended_at=None)` | The end of the run as `completed` or `failed` |
| `append_run_output(run_id, *, stdout="", stderr="")`, `run_output(run_id)` | Add text to `stdout` and `stderr` of a run, after what the run holds; an empty text leaves its column as it is. What the worker processes of a run wrote, as a mapping with `stdout` and `stderr`, each `None` when the run holds nothing for that stream, or `None` for no such run. No other function reads the two columns |
| `add_run_gpu_check(run_id, check)`, `run_gpu_checks(run_id)` | Store one GPU check of a run after those it holds; `check` gives `command` (a list) and, as far as the check got, `exit_status`, `num_gpus`, `gpus_idle`, `error` and `output`. `simopus.sdk` exports `add_run_gpu_check` ([Collector API](../../user/reference/api.md#collector)). The checks of a run in the order they were made, one mapping each with `position` and those keys: the columns of [`run_gpu_check`](schemas.md#core-tables) |
| `add_run_workers(run_id, specs)`, `run_workers(run_id)` | Store the unit specifications of worker processes of a run, one row of [`run_worker`](schemas.md#core-tables) each, after the workers the run holds and in the order of `specs`. The specifications of the workers of a run as mappings, in the order of `position` |
| `run(run_id)`, `run_rows(row_class, run_id)`, `count_run_rows(run_id)` | One run (`run_id`, `gpu`, `status`, `started_at`, `ended_at`, `stack_id`, `invocation_id`); the rows a run stored as objects of one row class; `{row name: rows}` of a run, whether or not it completed |
| `completed_runs(run_ids=None)`, `runs_started_in(minute)`, `run_models(run_ids)` | The completed runs with their stacks, the one that ended first first, optionally those of the given ids only; the ids of the completed runs that started in one UTC minute, such as `"2026-10-20T04:35Z"`; the models the runs measured |
| `prediction_rows(source, run_ids, **equals)` | The rows a prediction reads from the completed runs among `run_ids`: the columns of `prediction_columns`, and for a point that several of the runs measured the row of the run that ended last. `source` is a row class or a row name |
| `calibration(name)`, `put_calibration(name, value)`, `calibration_names(prefix="")` | One calibration entry or `None`; store or replace an entry; the names that start with a prefix |
| `gpu_names()`, `gpu_description(gpu)`, `put_gpu(gpu, description)` | The GPUs the PerfDB describes and their hardware descriptions |
| `put_operation(spec)`, `delete_operation(name)` | Store one operation with its plan fields, replacing the operation of that registry name and keeping its dispatch rows; remove an operation that has no dispatch row |
| `put_dispatch(*, op, quant, collect_kernel_sources, default_kernel_source=None, exec_mode=None)`, `delete_dispatch(*, op, quant, exec_mode=None)` | Store one dispatch row, replacing the row of the same identity (the default source is the first when omitted); remove one |
| `put_kernel_source(name, kind="operator_library", env=None)` | Store or replace one value of `kernel_source`; `env=None` is a source dispatch cannot select |
| `count_performance_rows()` | `{table: rows}` of the tables that hold performance data and are not empty |

- Every function commits before it returns. Another process sees the rows at once, and an
  interrupted collection keeps what it stored as rows of a run that never completed.
- A point measured twice in one run, a run-level value that differs within one start of
  the target and a negative value are refused with `PerfDBWriteError`. To supersede a measurement, collect
  the point again in a new run; a prediction that names both runs reads the later one.
- Parallel collector workers write the same run concurrently; SQLite serializes them, and
  each statement of a writer waits up to a minute for those before it
  (`engine.LOCK_WAIT_SEC`) before it fails with `database is locked`.
- `finish_run(status="completed")` requires a recorded stack (`set_run_stack`).
- A change to the registry drops the registry objects the process loaded from the active
  PerfDB (`simopus.sdk.perfdb.op_registry.current()`), so the next lookup reads it again.
- A file that is not a PerfDB of the current schema version (23) is refused
  with `PerfDBFileError` when the engine connects.

The session reduces what a Collection collected with the Collection's own reduction
(`simopus.sdk.collector.reduce`), stores the returned rows with `insert` and the
returned calibration entries with `put_calibration`. See the
[Collector architecture](../architecture/collector.md).

## Operation-query ownership

PerfDB returns stored facts. Estimator operations own compatible-cost selection
and interpolation; their numerical evidence comes from the same resolution.

### MLA table-derived estimates

Estimator's MLA operation selects a compatible realization with usable shape
support before considering isolated exact points in alternative realizations.
Inside a bucket it preserves measured anchors and uses the existing linear
interpolation/extrapolation primitives. A lone endpoint is a last-resort
approximation, not an in-range cell. Nonfinite or negative extrapolation falls
back to the nearest valid anchor.

For a ragged batch/length grid, compare batches at the requested length. When a
batch lacks that length band, a better-covered batch can supply the length trend
only through an overlapping measured anchor of the requested batch. Scale the
reference trend by the ratio at that anchor; retain both anchors and the
reference axes in query evidence. This preserves each batch's measured points
without treating different short endpoints as one common long input.

The numerical value and evidence come from one lookup result. Existing query
axes, substitutions and row metadata identify extrapolation, endpoint estimates
and shared length trends. These are data-derived estimates, not newly measured
rows or accuracy qualification. An empty or incompatible table is a miss, and a
module has no [estimate](../architecture/perfdb.md#the-estimate-of-an-operation) to
answer it with in any mode. No scan history or monotonic correction enters lookup.

### The cost of a prompt

`ServerPrompt(name, model_path=..., kernel_source=..., batch_size=..., seq_len=...).query(database)`
returns what a server needs for `batch_size` prompts of `seq_len` tokens in
handling at once until its scheduler has the last request, in milliseconds. It
reads the [`ServerPrompt` rows](collector-measurements.md#deepseek-v41-flash)
of the model on the kernel source, `sglang_chat` or `sglang_generate`.

| Requested point | Cost | Resolution |
| --- | --- | --- |
| A stored point | Its row | `exact` |
| Between stored values of `seq_len`, of `batch_size` or of both | Linear along `seq_len` among the rows of each stored batch size, then linear along `batch_size` | `interpolated` |
| Outside the stored values of a coordinate | The nearest stored value of that coordinate answers | `extrapolated` |

A stored batch size that lacks a length answers from its nearest stored length,
so a point beside it is `extrapolated`. Runs without a prompt of the model on
the kernel source raise `PerfDataNotAvailableError`, and another kernel source
raises `ValueError`.


---

## UMD runtime and graph contracts

### Runtime binding

The estimator consumes the UMD plus `StaticRuntimeConfig` or `DisaggRuntimeConfig`. Runtime v1 is a
persistable discriminated envelope (`kind: static|disagg`); `runtime_config_from_dict()` restores
the corresponding dataclass and reruns its validation. The UMD is model structure; Runtime supplies
every value needed to resolve which ops run and bind their shapes.

Runtime categories have one authored default source in `sdk/contracts/runtime/defaults.py`. A
family references that source in its `FamilySpec.runtime_defaults` or in its runtime binder (and
may add family-only categories such as DeepSeek decode `moe_distribution`); the `DEEPSEEKV4` and
`QWEN4EXP` templates state their own defaults, and the `DEEPSEEKV41` template its own `exec_mode`.
`bind_runtime_point()` is the only merge path used by
collect-plan generation and op-trace resolution:

```text
explicit RuntimeConfig / trace point > model-config geometry > family runtime_defaults
```

The supported serving baseline is `exec_mode=cuda_graph`, `attn_dtype=bfloat16`,
`kv_cache_dtype=fp8`. The DeepSeek defaults override KV to `bfloat16`; the Qwen3.5 defaults
use `exec_mode=eager` and a `bfloat16` KV cache. DeepSeek decode additionally defaults
to `moe_distribution=auto`: EP1 uses `power_law_1.5`; EP>1 switches to `balanced` once
`batch_size * num_experts_per_tok >= num_experts / ep`, when grouped TopK can saturate the local
expert set. Explicit runtime fields remain the A/B override mechanism.
Runtime-affecting environment variables are not read while family modules import, so process import
order cannot change a generated graph.

Conceptual binding rule (pseudocode, not a runnable SDK program):

```text
concrete_shape(node) = eval_tree(node.shape, geometry ∪ {B:batch, E:new_tokens, P:prefix, S:E+P, G:past_kv, tp, ep, quant, kv_dtype})  # expression-tree evaluator
kernel(node)         = RuntimeConfig.lib_for(node.op)         # backend-select, e.g. aiter
latency(node)        = op.query(perfdb, concrete_shape, kernel(node))   # same op classes as today
model_latency        = compose(op latencies over op_graph, layer_repeat)  # prefill / decode
```

Every family declares both phase compositions. LLAMA and DeepSeek execute through the same
`evaluate_phase_composition()` path; family code may bind derived runtime variables or validate
parallelism, but it does not implement a second latency summation. Model construction rejects
duplicate node ids, undeclared layer groups, composition references to unknown nodes/groups, and
graph nodes omitted from the composition. This makes graph/composition agreement a build-time
contract rather than a prediction-time convention.

DeepSeek's exact non-homogeneous ragged path keeps its measured MLA module as an unscaled component.
An optional exact-topology Axis-A profile may affine-calibrate only the remaining FFN/MoE/all-reduce
residual, selected in the same declarative composition tree. The profile is independently keyed for
eager and CUDA graph. It is inactive for homogeneous W2 requests and ordinary P=0 prefill, so a
ragged model-forward fit cannot silently rewrite those established paths.

The realization-aware path selects the exact homogeneous or ragged MLA node first, then composes
`exact_mla + max(affine_non_mla_residual, selected_short_graph_floor)`. The floor is zero outside
the frozen CUDA-graph short-token regime. Calibration lookup includes TP/EP/PP, `exec_mode`, and
the complete execution profile; domain validation happens before any operator query.

### Runtime configuration compatibility

The deprecated shared `exec_mode` override of a runtime record applies one
execution mode to both phases and cannot be combined with either phase field. A
serialized record that carries the shared `exec_mode`, even as null, keeps its
family-default resolution and case identity, and is written back without phase
fields. A record without it serializes both phase modes. Use `summary.to_dict()` for
JSON-ready static or PD metrics without internal compatibility state.

### Resolved parallel placement

`resolve_sglang_moe_tp_size`, exported by `simopus.sdk`, and
`resolve_sglang_moe_parallel` in `simopus.sdk.contracts.runtime.parallelism`
provide the MoE mapping rules. A PD call sets `prefill_moe_ep_size` and
`decode_moe_ep_size` per pool, as the
[R1 placement example](../../examples/estimator/pd-placement/README.md) shows.

Planning, family runtime binding and static/PD summaries resolve placement through
the same transient layout in `sdk.contracts.runtime.parallelism`. Attention TP is
the width of one attention-DP group; its replicas and MoE ranks share one world.
PD counts that world once per worker in each pool, including PP stages. Explicit
wider MoE groups retain the existing inferred attention-DP behavior. Resolution
does not write files or change authored runtime serialization or case identity.
The [public reference](../../user/reference/api.md#runtime-configuration-and-results)
lists the layout methods of the runtime records.

### Transient disaggregated TTFT

`run_static_disagg()` remains the steady-state rate-matching path and the owner of throughput.
Transient TTFT is a separate backend operation, `run_transient_disagg_ttft()`, because request
admission and queueing are framework behavior rather than UMD model-forward work.

The transient path reuses static prefill compute and KV-transfer estimates, then emits an explicit
median-request timeline:

```text
arrival → router_done → prefill_done → kv_transfer_done → decode_admitted → first_token
```

`DisaggTransientRuntimeConfig` contains only non-negative framework timing parameters. The current
SGLang admission policy has two trace-derived regimes: below a per-prefill-worker prompt-token
threshold, TTFT is service time; at or above the threshold, an admission floor grows once per
doubling of token pressure:

```text
tokens_per_worker = ceil(concurrency / prefill_workers) * ISL
admission_floor   = base_ms + log2(tokens_per_worker / threshold_tokens) * slope_ms
queue_ms          = max(0, admission_floor - (prefill_ms + kv_transfer_ms))
TTFT              = router_ms + prefill_ms + kv_transfer_ms + queue_ms + first_token_ms
```

The threshold must come from scheduler telemetry, not a numeric search. Base and slope may be fitted
from Axis B only with whole workload families held out. They never modify Axis A calibration or the
UMD composition. A threshold of 0 disables the admission floor, so no queue time is added.

### Operation trace
`resolve(UMD, RuntimeConfig)` produces the structural **op trace**: the concrete op list with stable
node id, shape, layer-group multiplicity, raw/resolved runtime bindings, and the resolved
latency-composition tree (`sum`, `max`, `repeat`, runtime `select`, correction `scale`, and per-step
constants) for both phases. Prediction and trace evaluate the same composition expression. Export
the trace with
`simopus collector --list --model <model> --view trace --batch … --isl … --prefix-len … --tp … --ep … --out op_trace.(json|md)`.
The exported trace is:

- the structural explanation of which nodes and composition execute,
- the concrete query-shape side of the collector/estimator contract, and
- comparable across runtime points, such as prefill/decode or placement changes.

Latency, selected perf row, interpolation, and provenance are prediction evidence. They belong to
`PredictionResult`, keyed by `node_id`, rather than the structural Trace schema.

One Trace v4 entry, from DeepSeek-R1 at batch 64, TP4 and EP2:

```json
{"node_id": "routed_moe", "phase": "decode", "layer_group": "moe", "repeat": 58,
 "op": "fused_moe",
 "shape": {"num_tokens": 64, "num_experts_per_tok": 8, "num_experts": 256, "hidden_size": 7168,
           "moe_intermediate_size": 2048, "moe_tp_size": 2, "moe_ep_size": 2, "quant": "fp8_block",
           "distribution": "balanced"},
 "count": 1}
```

Runtime choices that change the work must appear in the graph and composition,
rather than a hidden latency hook. Likewise, a fused implementation needs a node
at the measured boundary. These are extension rules, not support claims for
unimplemented runtime options. The [UMD design](../architecture/umd.md#family-templates)
owns that boundary; support matrices own maintained configurations.

### Shape variables and binding rules

Numeric and structured forward calls normalize inputs before family binding or
integer conversion. They share the static/PD field constraints in
`sdk/contracts/runtime/contract.py`; optional defaults remain family-owned. One is
chosen before binding: the `exec_mode` of a forward call that names none follows the
[rows of the runs](../architecture/perfdb.md#rows-without-a-recorded-execution-mode).
Structured calls execute the same family engine with evidence recording.

| Variable | Meaning | Collection (grid) | Prediction (point) |
|----------|---------|-------------------|--------------------|
| `B` | model batch dimension | grid | bound model batch |
| `S` | visible context length | grid | `E + P` |
| `E` | new tokens processed by this prefill forward | authored or derived as `S-P` | runtime extend length |
| `P` | already-visible KV prefix | authored; default `0` | runtime prefix length |
| `G` | decode past-kv length | grid | current decode position |
| `tp` | tensor parallel of the attention | grid | runtime |
| `attention_dp_size` | data-parallel copies of the attention, each on `tp` ranks; the family binder derives `moe_tp_size` from `tp`, `attention_dp_size` and `ep` through the [resolved placement](#resolved-parallel-placement) | grid, default `1`; a family takes another value only when it lists the variable in `runtime_vars`: its binder derives `moe_tp_size` from it, and its Collections time every operation its graph gives such a point ([model grid](../../user/reference/collect-jobs.md#model-grid)) | runtime |
| `ep` | expert parallel (MoE) on the `tp × attention_dp_size` ranks | grid; in a supplied grid it divides `tp × attention_dp_size` and the expert count | runtime |
| `quant` | GEMM/MoE quant mode | fixed set | runtime |
| `attention_type` | MLA vs DSA module path (`mla`/`dsa`) | from model geometry | predict query key on `mla_*_module` |
| `kv_dtype` | KV cache dtype | fixed set | runtime |

**Rules:**
1. Division by `tp`/`ep` (a `div` node) must resolve to an integer; the expression-tree evaluator asserts divisibility.
2. A node may be **absent** for a family (e.g. `router`/`moe` in `dense`); `layer_repeat` selects which nodes apply per layer group.
3. On a missing cost, `DatabaseMode` selects implemented fallback policy. Interpolation
   stays within a compatible measured scope; missing or incompatible evidence remains explicit.
4. The serialized CollectPlan is the source of collection work. Collection turns
   it into work items by operation, normalized shape and kernel source and routes each to the Collection that supplies its operation; equal inputs of one Collection run once. A collection executes
   every run point into its new collection run; when several of the runs a prediction
   names measured a point, the run that ended last answers.
5. Collection, the stored rows and prediction interpret each concrete shape through the same
   `OpSpec.plan_fields` contract. Serialized plans enter through one strict `load_collect_plan`
   parser; stored rows enter through one `row_schema` normalizer.
6. `OpSpec` remains dependency-light identity metadata. Executable behavior is registered at
   each layer boundary: immutable graph-op adapters resolve prediction queries, and Collections list the registry names they supply (`supplied_operations()`). Completeness
   checks require every declared graph op to have exactly one adapter and every collected
   operation to be supplied by a Collection.
   Prediction may pass explicit `operation_kwargs` through the existing composition
   executor to a registered SDK adapter. These runtime-only constructor options
   are signature-validated before graph/database work; they cannot replace an
   adapter or shadow its database, node name or shape. Omitted options retain the
   three-argument adapter call. They are absent from runtime identities, UMD
   shapes, CollectPlans and persisted rows. The native segment adapter accepts
   only a typed `analytic_model` and `repeated_points`.

### Prepared model graphs

`FamilySpec.prepare_forward` is an optional pure translation from an ordered
request vector, phase-specific execution profile and closed runtime mapping to a
prepared `ModelDescription` and binding point. It preserves model identity and
does not query costs.

`UMDStaticModel.estimate_prepared_forward_ms` takes `forward_mode`, ordered
`ExtendRequestShape` values, a typed `ExtendExecutionProfile` or
`DecodeExecutionProfile`, and an explicit `runtime` mapping. It binds the
prepared description through the family runtime binder and composition
executor, which obtain measured PerfDB costs. Unsupported families or
realizations fail explicitly.

`generate_prepared_collect_plan(model=..., target=..., forward_mode=...,
execution_profile=..., cases=...)` expands the same prepared graphs through the
same callback and graph materializer. Each case contains `requests` (typed
ordered shapes) and `runtime` (the full closed mapping); an invalid case fails
instead of disappearing from a scan. The result uses the normal CollectPlan
schema and lists the shapes prediction queries; for a DeepSeek V4.1 worker
segment that is the
[coordinates of its work](native-segment-costs.md#coordinates-of-a-work-and-the-lookup). The run points of the
DeepSeek V4.1 Flash `dspark_segments` Collection that supplies the segment operation come
from the grid of a job, like those of every Collection
(see [V4.1 collection](../architecture/collector-v41.md#run-points)).

For explicitly partial component work, `generate_module_collect_plan` accepts a
single `module` graph or an opt-in `module_composition` graph. Compositions must
be nonempty source-order sums, with count1, no conditional nodes and layer-repeat1.
They use the same materializer, dispatch, union/deduplication and CollectPlan schema;
provenance retains the composition scope and caller's actual work. A frontier or
execution subset is not a full-plan replacement. `UMDStaticModel` rejects both
partial scopes as complete model estimators.

## Stack identity

### `missing_operator_lib_fields(operator_libs) -> tuple[str, ...]`

| | |
|--|--|
| **Purpose** | Detect a stack that records no usable operator libraries |
| **Input** | `{"gpu_sku": "mi350x"}` |
| **Output** | `("rocm", "hipblaslt", "rccl", "aiter", "composable_kernel")` |

## Collector tools

The [CLI reference](../../user/reference/cli.md#collection) owns the collection
commands, the [public Collector API](../../user/reference/api.md#collector) the
SDK calls, their inputs and results, and the
[collector architecture](../architecture/collector.md) tasks, timers and
locators. GPU collection runs inside the
[SimOpus image](../../../docker/README.md).

### Collection assessment details

[`assess_collection`](../../user/reference/api.md#collection-feasibility) routes
the work to Collections with `plan_work`. The child process that observes the
node initializes HIP and exits before the assessment returns.
Each task of a routed Collection contributes what it declares:

| Task declaration | Used for |
| --- | --- |
| `devices(point, options)` | How many GPUs a run point occupies under the job's options: 1 for `simple`, the rank count for `torchrun`, the TP ranks for `server`, `tp_size` for `engine`, including an `options.engine` override |
| `requirements` (`"package.module:function"`) | The `MemoryRequirement` records of one run point; a task without one is reported as unknown, not as zero memory |
| `checkpoints(options)` | Each checkpoint option maps to its directory and whether weights are needed there. The assessment checks `config.json` in every directory and the indexed shards in directories whose weights will be read. The Engine includes a separately mounted draft; a `simple` task names its `checkpoint` when its fixture reads the configuration or the tokenizer there, and no weights |
| `reads()` | The collection options the task reads; `simopus collector --run` refuses a launch parameter no Collection of the job reads |
| `spread` | A `simple` task whose run points may be spread over `parallel_workers` devices |

`report.to_dict()` holds `status`, `scope`, `findings`, `node`, `collections`,
`memory`, `host_memory` and `limitations`. A `collections` entry names one
Collection the work is routed to (`collection_adapter`, `collection`) and its
`run_points`. `MemoryRequirement` separates
`native_bytes` from `collector_bytes`; sequential stages are not added together.
`host_bytes` is known private host storage at that stage (`None` is unknown).
`rank` optionally selects a participant in execution order; otherwise the
description applies to each participant. `budget_only` marks a requested pool
cap rather than a necessary allocation; exceeding it is advisory. `memory` rows
identify the worker, rank and logical device after sharding. `host_memory` reports
the sum of participants' individual peak budgets per Collection; independent
peaks need not coincide. Missing allocation terms appear in findings and affect
status, not just the detailed JSON. Native padding, workspace and Graph capture
remain unassessed where the Collection cannot describe them.

### Collection SDK contracts

Besides the names of the public Collector API, `simopus.sdk` exports:

| Interface | Purpose |
| --- | --- |
| `RunObserver` | The hook that records more about a run: `started(run_id, unit)` before each Collection executes and `finishing(run_id, unit)` after it executed, before the run is ended. `simopus collector --run` stores its GPU checks from one, with `add_run_gpu_check` |
| `probe_stack(framework=..., framework_build=..., operator_libs=...)`, `observed_operator_libs(gpu_sku, operator_libs=...)` | Build the software-stack description a run records |
| `require_framework_runtime_version(backend, framework_build=None)`, `framework_release_version(version)` | The declared build of the framework, falling back to the installed distribution (`RuntimeError` when there is neither); the release of a build, `0.5.17` for `0.5.17.dev20260821+gdad6fd0f04` |
| `RunIdentity`, `RunCheck`, `GpuIdentity`, `EvidenceFile` | Construct or read the identity record of a reproducible run |
| `Artifact`, `FrameworkIdentity` | Construct or read the artifact and framework identity records of the persisted [recipe and release contracts](#recipe-and-release-contracts) |

Tasks (`simple`, `torchrun`, `server`, `engine`), timers (`simple`, `profiler`,
`rocprof`) and locators are implementation-layer modules under
`simopus.sdk.collector`; a collection adapter module imports them from there. So are the
reduction types and helpers of `simopus.sdk.collector.reduce`: `Collected`,
`Reduction`, `ReductionError`, `latency_ms`, `per_call_ms` and `by_repetition`. They
are not part of the `simopus.sdk` facade.

### Environment auto-probe

A collection run records the serving framework and its installed build and detects the
operator-library versions of its environment. Each version supplied in
`CollectConfig.operator_libs` takes precedence over detection for that library.
When package metadata is
unavailable or only reports a bundled/editable component, the probe can read
hipBLASLt/RCCL version macros from the installed ROCm SDK headers, including
Python-packaged SDK headers. For an Aiter-bundled Composable Kernel checkout,
the probe requires its physical Git root, clean tracked files and an exact
match to Aiter's Git submodule entry before reporting `git:<commit>`.
Untracked cleanliness and the identity of an executed kernel are separate
claims; these checks do not establish either one or timing qualification.

### Collection worker (internal)

`simopus collector --run` executes each Collection in a worker process of its own. The
session starts the worker with its own process id as the only argument and gives it the
unit specification (`UnitSpec`) as JSON on standard input, through a pipe:

```bash
python -m simopus.sdk.collector.worker [<process id of the session>]
```

The argument is optional. On Linux a worker that is given it executes nothing, and
exits with status 1, when the process it names is not its parent: a session that
started the worker ended before the worker could ask the kernel to be told of that end
([ending early](../architecture/collector.md#ending-early)). A worker that is started
without it executes its specification whatever its parent is. On another system a
worker asks the kernel for nothing and compares nothing.

The session stores the same specification as a row of the table
[`run_worker`](schemas.md#core-tables). The specification names the GPU, the PerfDB
directory, the backend, the run, the collection adapter, the Collection, the run points,
the collection options and the environment the collection adds. A Collection spread over
parallel workers gets one specification per shard, each with its device. A Collection whose
task isolates kernel sources gets one specification per kernel source of its run points,
with the source and the environment that selects it; the worker is started with that
environment, binds it before it imports anything else and executes the run points of
that source only. A Collection whose task isolates run points gets one specification per
run point, with the device of its shard. A reduction
reads the rows the run holds already, stored by the Collections of the run that
executed before this one, with `Collected.earlier(row_class)`. The worker
reduces what it collected and stores the rows. The session writes no file: it stores the
specifications of the workers of a Collection, or of one of its kernel sources, before
the first of them starts, and nothing else until they have ended. A thread of the session writes a specification to the
pipe, so a specification of any size does not hold the session.

A worker writes its own messages as log lines on standard error, such as
`INFO generic/gemm: stored 4 row(s) in run 7`. Its standard output holds what the target
prints. The processes its task starts (a `torchrun` rank group, an SGLang server, an Engine
with its scheduler processes) write to the same two streams. The worker, the ranks, the
processes of a server and the scheduler processes of an Engine write a line when it is
complete (`simopus.utils.streams.write_whole_lines`), so a line that one of them prints
or logs stays whole among the lines of the others. The exception is the last line of a
`print` of several lines and, up to Python 3.12, the last line of a message of several
lines of an uncaught exception: Python writes it before its line end, and what another
process writes in between follows it on the same line. A line of more than 4096 bytes
is an exception too: a pipe keeps a write whole up to that size.

The two output streams of a worker are pipes. A thread of the session moves what is
written to them into memory as it arrives, so a worker does not wait for the session,
also when nobody reads what the session writes, and no file holds the text. A session
that is killed stores nothing of the workers it was following: what they had written
is where the session wrote it. What a process that outlives its worker writes once
the session has seen that the worker ended is neither passed on nor stored. The
session kills such a process when the workers that ran together have ended: the
processes that write to their pipes then are the ones a worker left running
([ending early](../architecture/collector.md#ending-early)). Nobody reads the pipes
after that: a later write to one fails.

The session writes what its workers write to its own standard output and standard error
while they run: one worker alone is passed on as it writes, of parallel workers only
complete lines (a line of more than 1 MiB in pieces). It stores the same text in
`stdout` and `stderr` of the run when the workers it started together have ended, also
after an error or an interruption: the lines of a worker under a line that names the
worker. Calls that collect into one run at the same time each add the text of their
workers as one part. Passing the text on ends no collection: a stream of the session's
process that takes no text (none, a closed one, a pipe nobody reads any more) is
skipped, and a pipe nobody reads is pointed at the null device, so that the process
ends with the status of its work. An interrupt of the session (Ctrl-C, and SIGTERM
for the collect command) tells the workers to end, kills those that have not ended
5 seconds later and stores what they wrote, none of it twice; the stream of the
process can miss the part that was being written to it. An interrupt that arrives
while the session stores the text leaves the run without it. The runbook describes
[the two texts](../runbooks/standard-collection.md#logs-and-run-files) and the name of
a worker.

A worker that fails ends its Collection with a `RuntimeError` that names the worker, its
exit status and the run that holds the output; the failures of several workers are joined
by `; `:

```text
generic/calibration: the worker failed (1); what the workers wrote is in stdout and stderr of run 7
```

The task of a worker writes its
[working files](../architecture/collector.md#working-files) below
`run_directory(run_id)`, in the scratch directory, where they stay. Before it
imports a GPU library, a worker takes its private directory there, with its
temporary directory, and names the cache directories of the software it runs
(`simopus.sdk.collector.execution.parallel.worker_directories`); the runbook
describes the
[scratch and cache directories](../runbooks/standard-collection.md#scratch-and-cache-directories).

A [dry run](../architecture/collector.md#dry-run) starts no worker: it ends with the
assessment that precedes the run.

## Native DSpark segment projection

`simopus.sdk.estimator.operations.compute.segment.assets.NativeSegmentSourcePolicy` holds
the TP size, the GPU, the acceptance law and the CPU-mirror fact of the rows a projection
is priced on; `load_native_segment_assets` builds it from the runs of that TP size in the
PerfDB. `project_native_segment_query` consumes this policy, the
capture profile of the server,
ordered `ExtendRequestShape` work, complete normalized
sampling, request metadata and explicit reference CPU/buffer inputs. It derives
the pinned non-ring SWA128 nominal read extent and returns `NativeSegmentQuery`
schema2, or schema3 for a batch above eight or a padded decode, for ordinary
UMD/CollectPlan preparation. This extent does not prove
semantic KV validity. Legacy schema1 history bytes remain readable without
conversion; see the source constraints below.
Every input argument is required, including nullable known-absence values.
The domain is TP1, TP2, TP4 and TP8 attention-DP1 B1–B64; source recognition and CPU
query parity do not establish cost or performance qualification. See the
[native segment contract](../architecture/deepseek-v41.md#coarse-native-worker-segments)
for ownership, exact source constraints and remaining evidence requirements.
