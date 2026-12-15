# SimOpus SDK developer guide

Develop one SDK component while preserving its public contracts. For application
usage see the [public API](../user/reference/api.md). For the overall dependency
rules see the [architecture overview](architecture/overview.md).

## Choose the component

| Change | Owner and next step |
| --- | --- |
| Model geometry, graph, operation costs or prediction | Estimator; [model extension](#adding-a-new-static-model) or [operation extension](#adding-a-new-operation-and-its-perfdb-rows) |
| A collection adapter, a Collection, its reduction to rows, a task, a timer, a locator or collection records | Collector; [collection development](#collector-development) |
| Row class, schema, calibration entry, source fact or the runs a prediction reads | PerfDB; [database development](#perfdb-development) |
| A shared request, identity or result field | `sdk/contracts/`; check every producer and consumer |
| Logging and diagnostics | Python's standard `logging`; a diagnostic lives with the component it inspects, as the fallback summary and the decode trace do in `sdk/estimator/operations/` |

Application code imports names from `simopus.sdk`. Component implementation
imports its owner modules directly. CLI task orchestration stays outside the SDK.
Preserve public signatures, defaults, fields, units and errors during internal
changes; add consumer migration explicitly when a public contract must change.

## Adding a new static model

Start with a fixed upstream checkpoint and a written target: framework release,
GPU, numerical formats, parallel layout, execution modes and workload. Use the
following sequence to decide the work.

| Step | Reuse or develop? | Deliverable and verification |
| --- | --- | --- |
| 1. Inspect the upstream configuration and native model | Reuse a family only when layer order, attention, FFN, sharding, gating and numerical formats agree | Pinned HF configuration and a native-to-UMD operation map. Read the native implementation; a matching architecture string alone is insufficient |
| 2. Describe model work | Reuse the config loader and graph executor. Add a family or extend a shared structural implementation when composition differs | Config/manifest, geometry and both phase graphs; independently check per-rank dimensions and operation counts |
| 3. Supply operation costs | Reuse an operation and measure only when their execution boundaries and identity fields agree | `OpSpec`, dispatch, cost query and Collection where missing. Every required operation routes to a Collection; core-only timing is not a whole-module cost |
| 4. Describe resources and PD state | Reuse tensor/cache inventory and existing assessment. Add missing storage or transfer terms to their owner | Source-derived weight, KV and recurrent-state inventory. Check bytes independently, including replication and per-rank versus total volume |
| 5. Plan and collect | Generate work from UMD; do not maintain a second hand-authored operator grid | Collect jobs (`schema_version: 3`), a dry run without a blocker and completed runs in a user-owned PerfDB. A dry run supplies no prediction cost |
| 6. Estimate and compare | Use public runtime inputs and the existing result format | Explicit SDK call, recipe and matched native results. Compare forward with forward, serving with serving, using the same deployed GPU count |
| 7. Publish the supported scope | Loading, planning, collection and accuracy are separate conclusions | Reproducible example and documented limits. An experiment need not become Official |

Record an unsupported operation or a missing row at its actual boundary. A new
model ID can need only configuration; a missing table can need only measurement;
an omitted computation needs model or operation development. None is repaired by
reading the data of another configuration, timing a different mode or copying another model's cost.

Choose the smaller change first:

| Change | What to implement |
| --- | --- |
| A checkpoint whose architecture and execution match an existing family | Model configuration and provenance, then its registry entry |
| A new execution structure | Geometry extraction, operation graph and composition, and family registration |

Sharing an HF architecture name is a starting point. Confirm attention, layer
layout, quantization and execution semantics before reusing a family.

### Reproduce the integration

For your own model:

- Keep the editable inputs and short public-SDK calls in the directory of an example
  under `docs/examples/`, reusable model, collection and storage behavior in the
  owning SDK component, and run output, generated plans, databases and measurements
  in ignored `results/` or retained storage. The example must work without those
  files being present.
- Begin in a clean Linux Python environment. Record the source commit, model
  commit, image digest and software stack. Fetch
  the HF configuration explicitly and use the returned file for description,
  planning and prediction; an offline lookup does not pick up a file because it
  is in the download cache. Only native execution needs the trained checkpoint.
- Assess each job with a dry run before collecting real data, and collect into a
  PerfDB directory you own.
- Keep execution batch, client concurrency and observed native batches separate.
  If an estimate uses concurrency as a batch approximation, declare it before
  the comparison. Preserve the server's normal scheduling.
- Check that required shapes survived planning limits and that queries resolve
  to the intended precision and execution mode. Report missing and approximate
  costs; do not fill them from another workload.
- Replay from no generated outputs and an empty user-owned PerfDB. Show the
  command and SDK arguments, the file edited, the output and how the reader
  checks it. Use fixed token counts for performance workloads. Report CPU
  checks, GPU execution and matched accuracy results separately, and command
  reproducibility separately from numerical variation across hardware.

### First exercise: load a checkpoint through an existing family

After [installation](../user/built-in-estimator-setup.md), run the
[model-description example](../examples/estimator/model-description/README.md) from the
repository root. It needs no GPU, model weights or network download, and reads
no measured data, only the operation registry of the PerfDB:

```bash
python docs/examples/estimator/model-description/run.py
```

The program copies the bundled Kimi-K3 configuration to a local tutorial alias,
`tutorial/Kimi-K3-copy`, and reuses its registered family. The installed
configuration and `DEFAULT_REGISTRY` remain unchanged.

Read the program in this order:

1. Copy the configuration using the model ID's filename convention.
2. Select the copied configuration through `SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR`.
3. Build the model description and resolve an operation trace with explicit
   B1, S4096, G4096, TP8 and EP1 inputs.
4. Generate an MI350X / SGLang 0.5.19 CollectPlan through a process-local
   `SupportRegistry`.

Inspect `model-description.json`, `op-trace.json` and the `collect-plan/`
files under `results/examples/model-description/` (`--output-dir` selects
another directory). They describe model work. The exercise proves loading and
planning only: it executes no model, produces no measurement, and its support
registration ends with the process.

### Turn the exercise into a real checkpoint contribution

| File | Change |
| --- | --- |
| `src/simopus/sdk/estimator/models/configs/<stem>_config.json` | Add the actual checkpoint's configuration; do not edit an existing snapshot to impersonate a different checkpoint |
| [Model manifest](../../src/simopus/sdk/estimator/models/configs/manifest.json) | Record the model ID, filename, architecture, family, source URL and revision |
| [Architecture mapping](../../src/simopus/sdk/estimator/models/families.py) | Add a mapping only if its architecture name is new and the existing family's semantics fit |
| [Support registry](../../src/simopus/sdk/estimator/models/umd/support_registry.py) | Add a `SupportEntry` with the model ID, family, intended capabilities and exact version constraints |
| `src/simopus/sdk/collector/adapters/` | Add the model's collection adapter class; a model without one fails with `CollectionError`. See [collector development](#collector-development) |

Use the [model configuration convention](architecture/model-config.md) for the
filename and provenance fields. Do not extend the user-facing support table
until the required data and validation are available.

After those changes, use a fresh process for `simopus collector --list --model <model-id>`
and generate the plan through the SDK:

```python
from simopus.sdk import generate_collect_plan, write_collect_plan

plan = generate_collect_plan(
    "<capability-key>", version="<exact-version>", models=["<model-id>"]
)
write_collect_plan(plan, "results/new-model-plan")
```

`scan_grid` and `model_scan_grids` take the planner's axes, which the
[SDK reference](../user/reference/api.md#collection-configuration) lists; the
`grid` of a model entry of a collect job names the same axes as the
[collect job reference](../user/reference/collect-jobs.md#model-grid) lists
them. For independent PD grids, call the planner with `phases=("prefill",)`
and `phases=("decode",)` separately, each with its own grid; in a job, the
prefill and decode axes of one grid are independent. Without `phases` the
plan covers both.
Collecting the plan requires a matching GPU/framework environment; latency
prediction requires the resulting rows of completed runs.

### When a new family is necessary

Implement and connect these owners in order:

1. Add the architecture-to-family mapping in
   [families.py](../../src/simopus/sdk/estimator/models/families.py).
2. Add a module under
   [UMD templates](../../src/simopus/sdk/estimator/models/umd/templates/), with geometry
   loaded from the canonical HF configuration. Declare both prefill and decode
   graphs; use composition nodes for overlap, repetition or selected paths.
3. Register its `FamilySpec` with `register_family`. Reuse operation adapters and
   runtime binding; add a phase engine (`FamilySpec.build_phase_model`) only when
   the family must bind runtime axes of its own. It evaluates the composition the
   op graph declares and holds no cost formula and no row reader
   ([rule 1](design-rules.md#uniform-model-integration)). Do not add
   model-name branches to the prediction backend.
4. **Import the new module in
   [templates/__init__.py](../../src/simopus/sdk/estimator/models/umd/templates/__init__.py).**
   Registration happens at import time; adding a file alone is insufficient.
5. Add the family's default grid in
   [scan_grids.py](../../src/simopus/sdk/estimator/models/umd/scan_grids.py), then the model's
   resource/manifest and `SupportEntry`. Keep version and platform declarations
   within the implementation's actual scope.
6. Check geometry, graph and composition, trace and CollectPlan independently.
   Repeat description and plan generation in a fresh process to catch a
   missing registration import.
7. Add the model's collection adapter class (see [collector development](#collector-development)),
   collect the plan on the actual target and validate predictions before advertising
   maintained support. Add a Collection or a dispatch row only when a new operation or
   realization requires it.

[llama.py](../../src/simopus/sdk/estimator/models/umd/templates/llama.py) demonstrates a
declarative dense graph; [deepseek.py](../../src/simopus/sdk/estimator/models/umd/templates/deepseek.py)
and the [UMD architecture](architecture/umd.md) cover MLA/MoE and composition.

## Adding a new operation and its PerfDB rows

Start with the operation's `OpSpec`, a row of the operation registry of the PerfDB
([change the registry](architecture/perfdb.md#change-the-registry-or-the-dispatch-rows)).
Its `kernel_source_kind` says what `kernel_source` names:

| Kind | `kernel_source` | Requirements |
| --- | --- | --- |
| `operator_library` (default) | An operator library | None |
| `framework_module` | `sglang`, `sglang_chat` or `sglang_generate`, with backend `sglang` | The operation has an applicable dispatch row; a missing one is an error where the operation is planned or predicted. An operation that states why it has no dispatch row (`dispatch_exempt_reason`) is planned on the kernel source each of its shapes names, as `server_prompt` is |
| `profiler_component` | `rocprof` or `cuda_event`, with backend `sglang` | The operation is collected, has no dispatch row, states why (`dispatch_exempt_reason`) and names the row class of its rows (`OpSpec.row_name`); the database refuses anything else. The Kimi-K3 decode component uses it |

`validate_kernel_source` checks these values wherever operation and backend
context are available; explicit query and CollectPlan sources must pass it.
Declaring a kind does not authorize a collector, module execution or prediction
support.

1. Define the operation in `sdk/estimator/operations/` (see existing `GEMM`, `AttnPrefill`, `FusedMoe`).
   An operation that is one library call states the
   [work of the call](architecture/perfdb.md#the-estimate-of-an-operation) in `work()`,
   and an operation of several calls states its steps in `steps()`, from which it is
   estimated; it holds no formula of its own.
2. Add the operation and its dispatch rows to the initialization data,
   `sdk/perfdb/schema/initial_data.sql`, the one place they are authored, and store them in
   an existing PerfDB with `store.put_operation` and `store.put_dispatch`
   ([how](architecture/perfdb.md#change-the-registry-or-the-dispatch-rows)).
3. Add a Collection that supplies the operation to the collection adapter that owns it (`generic` for
   an operation that depends on no model), with its builder under
   `src/simopus/sdk/collector/sglang/`. A collected operation must be supplied
   by a Collection, and a supplied operation must have a collected `OpSpec`.
4. Give the operation a row class and name it in `OpSpec.row_name`
   ([add a row class](architecture/perfdb.md#add-a-row-class)); the operation reads its
   rows with `PerfDB.read_rows`.

## KV transfer (PD)

`sdk/estimator/disagg/kv_transfer.py` models prefill→decode KV movement:

- DeepSeek MLA bytes: `pd_kv_bytes_deepseek_mla(batch_size, isl, num_layers, …)`
- Dense GQA bytes: `pd_kv_bytes_dense_gqa(…)`
- Each byte helper above counts one rank's local pages. The transfer reports the
  sum over senders, including replicated pages. With `kv_transfer_tp_parallel`
  (the default), the timer uses the largest share per link. Serial transfer uses
  the total. Latency in ms is `(fixed_ms + bytes_per_link / bytes_per_second * 1000) * kv_transfer_latency_factor`.

`kv_transfer_fixed_ms` and `kv_transfer_bandwidth_bps` in
`sdk/estimator/disagg/runtime_config.py` supply measured values for the backend
and the active rank pairs. The default bandwidth comes from the GPU description.
Its published xGMI peak gives a lower bound for the bandwidth term.
`kv_transfer_ms_override` replaces the byte/bandwidth estimate.

## Diagnostics

Set `SIMOPUS_ESTIMATOR_DECODE_TRACE=1` for verbose decode perf-row lookup logs. For
compact diagnostics and attribution, consume `PredictionResult.nodes`.

## Collector development

A **collection adapter** says how one model is collected: there is exactly one
collection adapter class per model, plus the model-free `generic` collection
adapter. A **Collection** of a collection adapter names the operations it
supplies, one task, one timer, its regions and its pass sequence. Tasks, timers
and locators are shared across models. `list_collections()` returns
the catalog; the [Collector design](architecture/collector.md) explains the
entities, and the [development constraints](native-implementation-details.md)
own the rules a change must keep.

| Change | Where |
| --- | --- |
| A model whose operations existing Collections supply | One collection adapter class under `src/simopus/sdk/collector/adapters/` with `name` and `model`, in a module that exports `ADAPTERS` and is listed in `_MODULES` of `adapters/catalog.py`. Subclass a shared base such as `MlaModules` when the model belongs to its group; a model that needs only `generic` operations has a collection adapter without Collections |
| A new Collection | A `Collection` in the collection adapter that owns it: `ops`, a task (`SimpleTask`, `TorchrunTask`, `ServerTask`, `EngineTask`), a timer (`SimpleTimer(clock)`, `ProfilerTimer`, `RocprofTimer`), `regions`, optional `observations`, `passes`, `schedule` and `points`; `reduce`, the function that turns what the Collection collected into the rows it stores |
| How the records of a Collection become rows | A reduction in the collection adapter module, from `Collected` to `Reduction(rows, calibration)`: row objects of the PerfDB row classes, built with `collected.row(op, identity, latency_ms=...)` or from a row class directly, and calibration entries by name. The shared helpers are in `src/simopus/sdk/collector/reduce.py`. A Collection without a reduction cannot be collected |
| What a Collection stores | A row class under `src/simopus/sdk/perfdb/schema/`; see [add a row class](architecture/perfdb.md#add-a-row-class) |
| What a run point executes (`simple` and `torchrun` tasks) | A builder `"package.module:function"` under `src/simopus/sdk/collector/sglang/`, called as `builder(inputs, fixture)` and returning a `Prepared` target; a fixture is built once when the task starts. A `server` task takes a request function and an `engine` task drives the requests the run-point inputs give |
| Model-specific code | Methods of the collection adapter class: `inputs`, `run_points`, `build_config`, `after_load` and the hooks its fixture asks for. Keep it out of tasks and timers |
| A new way to start, drive or time a target | A task under `src/simopus/sdk/collector/tasks/` or a timer under `src/simopus/sdk/collector/timers/`, stating the deliveries it offers or needs and the locator kinds it can reach or mark |

1. Define the work through the shared `OpSpec` and the UMD CollectPlan. A plan work item
   whose shape names `model_path` is routed to that model's collection adapter. Any other item goes to
   `generic` when it supplies the operation, otherwise to the one plan model whose collection adapter
   does.
2. Declare the Collection and its reduction. `check_collection` raises
   `CollectionError` for an inconsistent Collection when the catalog loads,
   before anything runs.
3. Keep job loading, GPU checks and result printing under `cli/collector/`; expose
   reusable capabilities through `simopus.sdk`. Collection runs inside the
   [SimOpus image](../../docker/README.md), and each Collection executes in a
   worker process of `simopus collector --run`
   (`python -m simopus.sdk.collector.worker`).
4. A dry run
   (`simopus collector --run --config JOB --dry-run`) routes and assesses a job and
   executes nothing; a changed builder,
   task, timer or reduction also needs the
   matching GPU environment and scoped validation before claiming measured support.

The [measurement reference](reference/collector-measurements.md) lists what
each Collection times and what its rows hold.

## PerfDB development

1. Keep plan identities in the operation registry of the PerfDB (`op_field` rows) and
   normalization in `sdk/perfdb/row_schema.py`; update both producers and readers together.
2. Declare what is stored as row classes under `sdk/perfdb/schema/` and regenerate
   `schema/schema.sql` with `python -m simopus.sdk.perfdb.schema.ddl`
   ([add a row class](architecture/perfdb.md#add-a-row-class)). The schema version is
   `SCHEMA_VERSION` in `sdk/perfdb/schema/types.py`; a connection refuses a file of
   another version. Collection stores rows with `store.insert` and calibration entries
   with `store.put_calibration`; which of the runs a prediction names answers a point
   is decided in `store.prediction_rows`.
3. Read and write through `sdk/perfdb/store.py` and the engine of the process
   (`sdk/perfdb/engine.py`). Do not pass connections between functions, and keep
   `sqlite3` out of every module but `engine.py`.
4. Preserve stored identities, units and existing values. A layout refactor does
   not reinterpret stored data or change a prediction.

See [PerfDB design](architecture/perfdb.md) and [schemas](reference/schemas.md).
Initializing a PerfDB, adding collection runs and reading are separate operations.
