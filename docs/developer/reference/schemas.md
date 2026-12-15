# Versioned contract schemas

A persisted SimOpus contract carries an integer `schema_version`. The versions below are what
the current code accepts; the [compatibility policy](#compatibility-policy) states what a
version promises.

## Current versions

| Contract | Version | Owner | Reader |
| --- | ---: | --- | --- |
| UMD model | 2 | `sdk/estimator/models/umd/description.py` | `ModelDescription.from_dict` |
| UMD expression | 1 | `sdk/estimator/models/umd/expr.py` | `validate_expr` |
| UMD composition | 1 | `sdk/estimator/models/umd/composition.py` | `validate_composition_contract` |
| Runtime | 1 | `sdk/contracts/runtime/contract.py` | `sdk/estimator/runtime.py::runtime_config_from_dict` |
| CollectPlan | 2 | `sdk/perfdb/collect_plan.py` | `CollectPlan.from_dict` |
| Error | 1 | `schema.py` | `ErrorPayload.from_dict` |
| Trace | 4 | `sdk/estimator/models/umd/trace.py` | `OpTrace.from_dict` |
| PredictionResult | 2 | `sdk/estimator/results/prediction.py` | `PredictionResult.from_dict` |
| Model resources and nested storage/placement values | 1 | `sdk/estimator/resources/contracts.py` | `ModelResources.from_dict` |
| Memory budget policy and estimate | 1 | `sdk/estimator/resources/contracts.py` | `MemoryBudgetEstimate.from_dict(..., resources=...)` |
| Memory calibration profiles | 1 | `sdk/estimator/resources/calibration.py` | `read_memory_calibration_document` / `load_memory_calibration` |
| Runtime memory parameters | 1 | `sdk/estimator/resources/parameters.py` | `read_memory_parameters_document` / `load_memory_parameters` |
| Support matrix view | 4 | `sdk/estimator/models/umd/support_registry.py` | write-only view |
| Collect job | 3 | `cli/collector/jobs/config.py` | `parse_command` |
| Complete plan | 4 | `cli/collector/jobs/planning.py` | `CompletePlan.from_dict` |
| Run identity | 2 | `sdk/contracts/run_identity.py` | `RunIdentity.from_dict` |
| Benchmark Recipe | 1 | `sdk/estimator/recipes.py` | `BenchmarkRecipe.from_dict` |
| Recipe comparison contract | 1 | `sdk/estimator/recipes.py` | `BenchmarkRecipe.comparison_contract_dict` |
| Expanded cases | 1 | `sdk/estimator/recipes.py` | `ExpandedCaseSet.from_dict` |
| Prediction run | 2 | `sdk/contracts/benchmark.py` | `PredictionRunManifest.from_dict` |
| Real run | 2 | `sdk/contracts/benchmark.py` | `RealRunManifest.from_dict` |
| Metrics | 1 | `sdk/contracts/benchmark.py` | `PerformanceMetrics.from_dict` |
| Performance point | 1 | `sdk/contracts/benchmark.py` | `PerformancePoint.from_dict` |
| Prediction evidence | 1 | `sdk/estimator/batch.py` | `PredictionPointEvidence.from_dict` |
| Prediction input binding (optional) | 1 | `sdk/estimator/batch.py` | `build_prediction_release` |
| Estimator calibration | 2 | `sdk/perfdb/calibration.py` | `load_estimator_calibration_meta` |
| PerfDB SQLite schema (supporting) | 23 | The declarations in `sdk/perfdb/schema/`; `sdk/perfdb/schema/schema.sql` is generated from them | `sdk/perfdb/engine.py` (checks the version on connect), `sdk/perfdb/store.py`, `sdk/perfdb/database.py::PerfDB` |

Owner paths start at `src/simopus/`.
`simopus.schema.SCHEMA_REGISTRY` and its named constants hold the versions of the registered
UMD, runtime, result, recipe and release contracts; their writers use the constants, not number
literals. The registry and the validation errors name the recipe and release contracts with
the prefix `dashboard.`, such as `dashboard.benchmark_recipe`. The other contracts keep their
version in the owner module listed above: model resources and memory budgets, runtime memory
parameters, the collect job, the complete plan, the prediction input binding, estimator
calibration and the PerfDB.

The operation registry and the dispatch rows have no version of their own: they are
tables of the PerfDB ([operation registry and dispatch tables](#operation-registry-and-dispatch-tables)).

### Memory parameters and diagnostic profiles

`memory_parameters.json` has the closed envelope `{"schema_version": 1,
"parameter_sets": [...]}`. Each set contains `parameter_set_id`, `formula_id`,
`runtime_identity`, `applicability`, `parameters` and `evidence`. `parameter_set_id` is the name
its producer gives the set and is unique within the document. Duplicate IDs/JSON keys, unknown
fields, nonfinite values and invalid bytes fail.

- Runtime identity has exactly `gpu_sku`, `backend` (`sglang`), `backend_version` and
  `operator_stack`. Source runs must match the GPU SKU, runtime version and operator stack.
- Applicability declares `model_family`, `execution_mode`, `tp_sizes`, activation/KV dtypes,
  `cache_page_size`, forward/logit/context/request/state upper bounds and graph capture bounds.
  Requests supply one TP size, actual state slots and sorted unique `graph_capture_batches`.
  The loader checks these supplied bounds and the policy's effective forward/logit bounds, not an
  inventory or unrepresented EP/PP, cache-layout and backend options. Callers enforce those limits.
- Parameters are nonnegative integer `framework_overhead_bytes`,
  `communication_overhead_bytes`, `extra_overhead_bytes` and `cache_auxiliary_bytes_per_token`.
  Nonzero slope requires `decoder_runtime_v2`; zero slope uses `decoder_runtime_v1`.
- Evidence contains passed `source_runs` (each a [`RunIdentity`](#run-identity-v2)), nonempty
  disjoint `fit_run_indexes` and `holdout_run_indexes` naming runs by their position in
  `source_runs`, `validation_status="passed"` and finite JSON `metrics`.
  Referenced run GPU counts must belong to `tp_sizes`. These structural checks do not evaluate
  metric thresholds or prove applicability beyond the reviewed measurements.

Budget policy and estimate schema 1 carry the optional slope and the derived
`cache_auxiliary_bytes`; zero values are omitted from the serialized form.
`memory_calibration.json` schema 1 is a separate diagnostic contract, bound to a checkpoint,
runtime and measured domain; it rejects a nonzero slope. Neither file is selected
automatically. [Model resources and memory budgets](resource-budget.md) shows the loaders;
the [resource model](../architecture/resource-model.md) owns the rules.

### Stack metadata

A run records the software stack it measured as one row of the PerfDB table `stack`:
`framework`, `framework_build`, `rocm`, `pytorch`, `aiter`, `composable_kernel`,
`hipblaslt`, `rccl` and `amd_driver`. `probe_stack(framework=..., framework_build=...,
operator_libs=...)` returns these values as a flat mapping; a version it does not
know is the text `"unrecorded"`, and `pytorch` and `amd_driver` may be `None`.
`PerfDB.stack` is that mapping for the run a prediction reads that ended last.
Predictions record the run IDs used for lookup.

### Estimator calibration v2

Calibration is stored as entries of the PerfDB table `calibration`, one name per producer:
`<kind>/<run_id>[/<model>]` (see
[calibration entries](#calibration-entries)). The `generic/calibration` Collection,
which supplies the companion operation `predictor_calibration`, stores no row; its reduction
returns a `layer_overhead` entry for every probed model and the `pipeline_bubble` entry of
the run ([collector measurements](collector-measurements.md#generic)).

`load_estimator_calibration_meta` (from `simopus.sdk`) joins the `layer_overhead` and
`runtime_fit` entries of one model with the `pipeline_bubble` entry of the runs a
prediction reads, adds the
model's `decode_forward` entry as `decode_forward_runtime_calibrations`, and returns one
mapping with `schema_version: 2`, `model_id` and `gpu_sku`. It returns `None` for a model
without a `layer_overhead` entry and raises when the GPU or the probed hidden size differs
from the caller's.
A `runtime_fit` entry may contain `decode_runtime_calibrations`, `prefill_runtime_calibrations`,
`ragged_runtime_calibrations`, and `prefix_extend_runtime_calibrations`. Ragged profiles are keyed by exact TP/EP/PP/execution mode and apply
only when the exact non-homogeneous ragged MLA path is active. Their v1 component model preserves
the exact MLA table and applies an affine correction to the remaining FFN/MoE/all-reduce residual;
homogeneous and ordinary P=0 prefill predictions do not consume it.

V3 prefix-extend profiles are keyed by exact TP/EP/PP/execution mode. Each entry records the
`ExtendExecutionProfile` of its fit data as `execution_profile` and applies only to a runtime
whose profile equals it. Their `exact_mla_plus_bounded_residual_v2` component model applies
an affine correction only to the non-MLA residual for both homogeneous and ragged positive-prefix
forwards. A CUDA-graph entry may also declare a token-bounded non-negative residual floor. Every
entry declares a closed batch/token/per-request domain and carries the complete execution profile
in provenance; missing or out-of-domain profiles fail closed.

### Run identity v2

`RunIdentity` is the provenance contract of a measured run. A memory parameter set names its
source runs with it, and a memory calibration profile its source run
([memory parameters and diagnostic profiles](#memory-parameters-and-diagnostic-profiles)).
Its closed fields are:

| Field | Content |
| --- | --- |
| `kind`, `image`, `runtime`, `operator_stack` | Nonempty text |
| `simopus_commit` | Full lowercase commit of the SimOpus source |
| `gpu` | `sku`, `count` (positive), `topology` |
| `started_at`, `finished_at` | UTC timestamps; the finish is not before the start |
| `pre_checks`, `post_checks` | Lists of `name` (unique) and `status`: `passed`, `failed` or `skipped` |
| `logs`, `artifacts` | Lists of `path` (safe relative POSIX path, unique) and `size_bytes` |
| `status` | `passed`, `failed` or `cancelled` |

It holds no hostname, username, SSH endpoint or repository transport detail.

A collection run of the PerfDB does not use this contract: the
`run` and `stack` tables record it, and the `invocation` table holds the command that
started it.

### Recipe and release contracts

Shared release and performance-point contracts live under `sdk/contracts/` and recipe execution
under `sdk/estimator/`. Release, recipe and case IDs hold no GitHub Release URL, workflow
URL, local path or hostname. An ID also names files, so it is a portable file name: lowercase
letters, digits, `.`, `_` and `-`, at most 128 characters, starting with a letter or digit, with
no `..`, no final dot and no Windows device name such as `con` or `aux`.

These contracts have one current format; their payloads carry the `schema_version` listed above.
Run identity, prediction run, and real run version 2 use the `simopus_commit` field.
Convert the JSON manifest of an older release, or a memory parameter or calibration
document with older run identities, from an installed source checkout:

```bash
python scripts/migrate_run_provenance.py original.json converted.json
```

The converter writes a new file and preserves the source commit, case IDs, metrics, and
artifact paths. For a release, give the converted file the original manifest name in a
copy of the release directory so the relative paths still resolve. Use that directory
to export AIPerf summaries.

All fixed records reject unknown fields, with one exception: a release written before recipes
stopped naming a container image still records it, as `image` in a framework identity.
Readers accept and ignore
that field; an authored recipe that names an image is refused. Timestamps carry an explicit UTC
offset, Git commits are full 40- or 64-character lowercase identities, and artifact paths are safe
POSIX paths relative to their bundle.

#### Benchmark Recipe and expanded cases

`BenchmarkRecipe` records one full immutable model Git commit, requested GPU capability, exact
framework release, PerfDB release ID, scenarios, precision choices, task/trigger policy, and
separate static/disaggregated search spaces. Search fields map directly to
`StaticRuntimeConfig` and `DisaggRuntimeConfig`; workflow names, runner labels, and hostnames are not
recipe fields.

`perfdb.collected_at` names the collections a prediction of the recipe reads. It is
required: a non-empty list of unique UTC minutes written `YYYY-MM-DDTHH:MMZ`, such as
`["2026-10-20T04:35Z"]`. For every named minute of `run.started_at`, the recipe
opens all completed runs matching `platform.gpu`, `framework.name` and the release
`framework.version` of the recorded build. An empty minute and a minute with
completed runs but no match raise `PerfDataNotAvailableError`.
`simopus collector --run` prints the minute of a completed run as
`collected_at`.

The optional top-level `model_config` names a JSON description bundled in
`sdk/estimator/models/configs/` by file name, not by path. Prediction passes that
description to the SDK. The comparison contract and every expanded case include the field
when it is set. Checkpoint identity remains the model ID and revision.

Published recipes from before run selection record a PerfDB release and, optionally,
a `slice_version` instead of collection minutes. `load_prediction_release` and
AIPerf export preserve that identity. Such a recipe cannot execute a new prediction;
the author must select the collections.

Canonical recipe JSON sorts scenarios, precisions, and search dimensions. Expansion
uses the Cartesian product of each explicitly declared search space and emits complete Runtime v1
envelopes. Cases are numbered in expansion order: scenarios and precisions by ID, static points
before disaggregated ones, and each search dimension in ascending order with the last one varying
first. A case ID is `case-` plus that six-digit number (`case-000000`), so it names a case within
one recipe; two recipes both have a `case-000000`. `expanded-cases.json` lists the expanded cases in order.

The comparison contract of a recipe (`comparison_contract_dict`) holds its measurement
conditions: the recipe ID, model, platform, framework and its release, scenarios, precisions,
search space, metrics-schema version, and aggregation policy. The prediction PerfDB release
(`perfdb.release_id`, which every case also carries) and the collections the recipe reads
(`perfdb.collected_at`) are excluded from it, so measured results can be
reused after an estimator update. It also excludes owner,
enabled/task/schedule fields, timeout, warmup count, repetition count, and visibility: those fields
control orchestration or evidence quality but do not change case identity or metric meaning.

Runtime tuning fields not exposed by the Recipe contract keep the runtime dataclass defaults
and are still serialized into each expanded case.

Both search spaces accept independent `prefill_exec_mode` and
`decode_exec_mode` lists, defaulting to `[eager]` and `[cuda_graph]`.
Runtime v1 payloads store both scalar modes; both participate in
case and comparison identity. Neither dimension may contain null or an unknown
mode. The shared `exec_mode` search dimension, whose values may be null for the family
default, cannot be combined with the phase fields; a recipe that uses it expands to
different cases than one that uses the phase fields.

Static and PD summaries expose `to_dict()` for JSON-ready metrics and public
runtime fields. Their nested runtime mappings exclude internal reader state;
immutable prediction bundles continue to use the complete Runtime envelope.

#### Prediction and real-run manifests

Both result manifests bind one recipe ID, exact case IDs, one
SimOpus commit, the current metrics schema, visibility, status, and relative artifact paths, sizes and media types.
`visibility` is `internal` or `public`: a recipe declares it as `policy.visibility`, which
is required, and a prediction run records the value of its recipe.

- Prediction runs have measurement type `model_forward` and bind the PerfDB release
  (`perfdb_release_id`). Their `simopus_commit` is a full commit, or `null` when the
  SimOpus that made the prediction has no revision and none is declared.
- Real runs have measurement type `real_serving` and bind observed model/platform/framework
  identity, the runtime stack (`runtime_stack`, a mapping), `workflow_run_url` (an HTTPS URL
  or `null`), warmup, repetitions, and aggregation.

The prediction CLI can write a release that binds a copy of the recipe to the data it read.
Such a release holds `authored-recipe.json`, a Benchmark Recipe, and `input-binding.json`;
only the PerfDB release may differ between the authored and the executed recipe.
The binding has exactly `schema_version`, `authored_perfdb_release_id`, `perfdb_revision`
and `simopus_revision`, and each revision has exactly `revision` and `source`:

| Revision | `source` | `revision` |
| --- | --- | --- |
| `perfdb_revision` | `unknown` | `null` for local data |
| | `declared` (`--perfdb-commit`) or `git` | A full commit |
| `simopus_revision` | `resolved` or `declared` (`--simopus-commit`) | A full commit |
| | `unknown` | `null`: the SimOpus has no revision and `--simopus-commit` declares none |

The executed recipe uses `perfdb-<commit>` for a declared data revision and `perfdb-local` otherwise.
`build_prediction_release` checks the authored release ID and both revisions against the
executed release.
A declared revision records caller-supplied provenance, not independent proof.

The optional `summary.csv` is a projection of expanded runtime cases and stored
performance points. It is listed as `text/csv` in the same artifact manifest.
Export does not rerun prediction or change metric formulas.

`PerformancePoint` is the compact record of one case; `prediction-points.jsonl` of a
prediction release holds one per line. It carries one case ID, result-release ID,
measurement type, source, exact/interpolated/extrapolated/nearest/SOL/fallback/delegated resolution
classifications, evidence path, and nonnegative TTFT, TPOT, request throughput, token/s/GPU, and
token/s/user metrics. Real-serving points require measured source/resolution; model-forward points
preserve SimOpus's silicon/empirical/SOL/mixed source and query resolutions.
`PredictionPointEvidence` is the standalone per-case audit payload in a prediction release. It
binds the canonical expanded case and backend summary to ordered UMD prefill and decode-sequence
`PredictionResult` objects. Reading it requires both results to name the model of the case
and the backend summary to hold the runtime of the case and the values the compact metrics
are derived from.

## Compatibility policy

- `schema_version` is an integer and is mandatory at the top level; a collect job file
  that omits it is read as version 3.
- A reader accepts the current version only. Readers of `SCHEMA_REGISTRY` contracts reject a
  missing or different `schema_version` with `SchemaVersionError`, with these exceptions:
  `RunIdentity.from_dict` raises `ValueError`, the memory calibration loaders raise
  `ResourceError`, and a version that another contract carries (`expression_schema_version`
  and `composition_schema_version` of a UMD model, `metrics_schema_version` of a result
  manifest) is rejected with `SchemaValidationError`. `build_prediction_release` rejects a
  prediction input binding of another version with `SchemaVersionError` too. The other
  loaders raise the error of their own module (`ResourceError` for memory documents,
  `ValueError` for a collect job, `PerfDBFileError` for the PerfDB).
- A schema number identifies a format; it is not a backward-compatibility commitment. A
  change that breaks stored artifacts must name them and say whether to regenerate them or
  run a one-time conversion.
- Top-level and fixed record fields are closed: unknown fields are rejected.
- Deliberately extensible mappings such as model `geometry`, op `shape`, query keys/row metadata,
  and error `details` may add keys without changing their enclosing schema.

## UMD model v2

The model envelope contains `schema_version`, the nested `expression_schema_version` and
`composition_schema_version`, model identity, geometry, runtime variables, the complete op graph,
and `extra`. `ModelDescription` is data-only. Executable builders and runtime binders are selected
by `family` from `FamilySpec` and are never serialized.

Each op node records its stable `id`, op family, symbolic shape, count, condition, and layer group.
Each graph records prefill/decode nodes, layer multiplicities, and both compositions. Loading
revalidates expression grammar, node identity, layer groups, and exact graph/composition coverage.


### Serialized model example

This abbreviated record illustrates the data shape; it is not a complete runnable model.

```json
{
  "schema_version": 2,
  "expression_schema_version": 1,
  "composition_schema_version": 1,
  "model": "deepseek-ai/DeepSeek-R1",
  "architecture": "DeepseekV3ForCausalLM",
  "family": "DEEPSEEK",
  "backend": "sglang",
  "geometry": {
    "num_layers": 61,
    "num_dense_layers": 3,
    "hidden_size": 7168
  },
  "runtime_vars": ["B", "S", "E", "P", "T", "G", "tp", "attention_dp_size", "ep",
                   "moe_tp_size", "pp",
                   "exec_mode", "attn_dtype", "kv_cache_dtype", "moe_distribution",
                   "prefix_attention_correction_scale",
                   "seq_imbalance_correction_scale", "prefill_attention_scale",
                   "use_ragged_mla", "use_prefix_extend_calibration",
                   "ragged_forward_mode", "ragged_request_shape_json",
                   "prefix_total_tokens", "max_extend_len", "max_prefix_len",
                   "execution_profile_json", "strict_exec_mode"],
  "op_graph": {
    "prefill": [
      {"id": "mla_prefill", "op": "mla_prefill_module",
       "shape": {"batch_size": "B", "extend_len": ["sub", "S", "P"], "num_tokens": "T",
                 "num_heads": ["div", "num_mla_heads", "tp"], "tp_size": "tp",
                 "...": "..."},
       "count": 1, "cond": ["and", ["eq", "P", 0], ["not", "use_ragged_mla"]],
       "layer_group": "all"},
      "... more OpNode records ..."
    ],
    "decode": ["... complete OpNode records ..."],
    "layer_repeat": {"all": 61, "dense": 3, "moe": 58, "step": 1},
    "prefill_composition": ["..."],
    "decode_composition": ["..."]
  },
  "extra": {}
}
```

Notes:
- `shape` values and `cond` are expression trees, not strings: see
  [the grammar below](#shape-expression-trees).
- `op` names are the plan names of the shared operation registry (the PerfDB table
  `op`, read through `sdk/perfdb/op_registry.py`); CollectPlan generation
  validates them.
- **Layer groups:** the first 3 layers of this model are dense (group `dense`) and the other
  58 are MoE (group `moe`). `layer_repeat` records the counts, and the composition repeats
  each group's expression by its count.

### Shape expression trees

```text
Expr   := Leaf | Node
Leaf   := <var-name:string>            # resolved from geometry ∪ runtime vars
        | <number>                     # integer / float literal
Node   := [ Fn, Expr, Expr, … ]        # prefix (Lisp-style); first element is the function
Fn     := "add" | "sub" | "mul" | "div" | "floor_div"    # arithmetic (add/mul variadic)
        | "ceil_div" | "min" | "max"                      # helpers
        | "dtype_bytes"                                   # quant/dtype → bytes
        | "gt" | "ge" | "lt" | "le" | "eq" | "ne"        # comparisons
        | "and" | "or" | "not"                            # boolean operators
        | "lit"                                            # one JSON-scalar literal
```

Rules:
- A leaf may also be a boolean. A categorical variable such as `"gemm_quant"` or
  `"kv_cache_dtype"` is a leaf that evaluates to its bound value.
- Evaluation binds each variable from geometry and from the runtime and scan variables of the
  [UMD binding rules](../architecture/umd.md#shape-variables-and-binding-rules), then folds the tree.
- `div` of two integers must divide exactly (`NonIntegralShapeError` otherwise); use
  `floor_div` or `ceil_div` for a rounded quotient.
- `sub`, `div`, `floor_div`, `ceil_div` and the comparisons take two arguments, `not` and
  `dtype_bytes` one, and `add`, `mul`, `min`, `max`, `and`, `or` at least one.
- An unknown function or a wrong argument count fails when the model is loaded
  (`validate_expr`); an unbound variable fails when the tree is evaluated. Both raise
  `UmdExprError`.
- Module-level operations (`mla_prefill_module`, `kda_prefill_module`,
  `dsv4_c128_prefill_module`, …) stand in for the `gemm` and attention-kernel decomposition
  of the families that have them.

## Runtime v1

The runtime envelope contains:

```json
{"schema_version": 1, "kind": "static|disagg", "payload": {}}
```

The discriminated payload holds the fields of the corresponding runtime dataclass, with
either the shared `exec_mode` or the two phase modes. A static payload omits
`chunked_prefill_size`, `max_prefill_tokens`, `prefill_max_requests` and `mean_acceptance`
when they are null and `prefix_len` when it is 0. Loading takes the mode fields and these
static fields as optional, rejects any other missing field and every unknown field, and
reruns dataclass validation. Runtime binding precedence is:

1. explicit non-null runtime values;
2. model geometry;
3. family defaults.

## CollectPlan v2

`load_collect_plan` reads a JSON plan, or a YAML plan with the suffix `.yaml` or `.yml`,
through `CollectPlan.from_dict`. The closed payload has these fields:

| Field | Content |
| --- | --- |
| `models` | List of distinct model IDs. It is empty for a plan of operations collected without a model; a plan with a companion operation names at least one model |
| `op_kernel_sources` | For every operation, the sorted union of the kernel sources of its tasks; it must equal that union exactly |
| `tasks` | Task groups of exactly `op`, `quant` (text or null), `kernel_source` (nonempty list of distinct kernel sources) and `shapes` (nonempty list of mappings) |
| `companion_ops` | Distinct registry names of operations that are no graph task, such as `predictor_calibration` |
| `provenance` | A mapping |

A plan needs at least one task or companion operation. A collect job authors the grid that
a generated plan expands ([collect job](#collect-job-v3)). Known shape fields are type-checked
and completed through `OpSpec.plan_fields`; other shape keys are kept as written. A task's
`quant`, when not null, must equal the quantization of every one of its shapes. The kernel
sources of a task must be among the dispatch sources of its operation, quantization and
execution mode.

The executable identity of a plan work item is `(op, kernel_source, plan identity of the
shape)`. `exec_mode` is part of the plan identity, so one shape may appear once as eager and
once as graph work. A duplicate identity, and two tasks with the same operation,
quantization and kernel sources, are errors.

Collection turns a plan into work items, one per operation, normalized shape and kernel
source, and routes each to the Collection that supplies its operation; a companion operation
goes to the `generic` Collection that lists it. A plan names no GPU and no framework version:
the run records the GPU it is collected on and the framework build it finds. See the
[collection flow](../architecture/collector.md#the-collection-flow).

### Serialized plan example

This plan loads as written; generate plans from UMD rather than authoring them by hand.

```yaml
schema_version: 2
models: [deepseek-ai/DeepSeek-R1]
op_kernel_sources:
  fused_moe: [aiter]
tasks:
  - op: fused_moe
    quant: fp8_block
    kernel_source: [aiter]
    shapes:
      - {quant: fp8_block, num_tokens: 512, hidden_size: 7168, moe_intermediate_size: 2048,
         num_experts_per_tok: 8, num_experts: 256, moe_tp_size: 8, moe_ep_size: 1,
         distribution: balanced}
companion_ops: [predictor_calibration]
provenance: {generated_from: "UMD op-graph x scan grid"}
```

## Collect job v3

`parse_command` (`simopus.cli.collector.jobs.config`) reads a job: a YAML or JSON mapping
with `schema_version: 3`, merged with the options of the command line. The
[collect job reference](../../user/reference/collect-jobs.md) owns the parameters, the
entries, the grid axes and the command-line options. Reading a job loads no collector and
inspects no GPU. Beyond what that page states, the loader enforces:

| Rule | Detail |
| --- | --- |
| One declaration | The models `Job`, `Entry` and `ModelGrid` declare the file and, through `pydantic-settings`, the options of the command; an error names each problem by the path of its parameter, such as `collect.r1.grid.batch_size` |
| Closed mappings | Unknown fields of the job, of an entry and of a model grid are rejected |
| File | The shared strict reader: `.yaml`, `.yml` or `.json`; a key given twice, a YAML alias and a file over 16 MiB are refused |
| Command line | Every `--collect` and `--engine-arguments` is a JSON mapping merged into the file key by key, in the order given; `--config`, `--plan`, `--write-plan`, `--perfdb-dir`, `--framework-build` and `--image` may be given once; `schema_version` is no option. A command line that is not valid exits 2 |
| Paths | A relative `checkpoint` starts at the directory of the job file (of the file a link names), or at the working directory without a file |
| Credentials | A credential-shaped key anywhere in `engine_arguments` and a credential-shaped flag in `server_arguments` are refused by path, never by value |
| Something to collect | A command without `--plan` needs at least one entry, from the file or from `--collect` |
| Entry | Exactly one of `model` and `op`, and a `grid`. An `op` entry takes a grid and nothing else. `collections` names no Collection twice |
| Values | `parallel_workers` and the values of `batch_size`, `prefill_extend_len`, `tp_size`, `attention_dp_size` and `moe_ep_size` are positive integers; the prefix lengths are not negative; `timeout` is a positive number; `acceptance_law` is `dspark_match_expected_351_v1` or `natural`; an axis of a model grid is a nonempty list |
| `--plan` | Job parameters and plan generation are refused. The [CLI reference](../../user/reference/cli.md#collector---run) lists the local execution options |

Planning, which needs the platform and the PerfDB, enforces the rest: the model and its
Collections, the parallel layout of a model grid, the plan fields of an `op` entry (an
operation whose rows belong to a model
and a field the operation does not have are refused; `allreduce` takes `rccl` only), one
`checkpoint` per model, a launch
parameter that a Collection of the job reads, and a `checkpoint` directory for a model
whose Collections read its checkpoint. A job names no GPU, no framework
version and no PerfDB directory: the command observes the GPU and the installed framework
build, and collects into a directory that already holds `perfdb.sqlite`. A Collection
without a reduction is refused before any run starts.

### Complete plan v4

`--write-plan` writes and `--plan` reads the complete plan
(`simopus.cli.collector.jobs.planning.CompletePlan`), and the `invocation` table stores it.
The [collect job reference](../../user/reference/collect-jobs.md#complete-plan) owns the
document. `CompletePlan.from_dict` requires exactly the fields `schema_version` (4),
`platform`, `runs`, `launch` and `source`, and the six launch fields: `checkpoint`,
`parallel_workers`, `timeout`, `server_arguments`, `engine_arguments` and
`acceptance_law`, which is `null` for a job that names none. `platform` holds
`gpu`, `framework` and `framework_build` as text; `runs` is a nonempty list, and a run
holds its `model` and the [CollectPlan](#collectplan-v2) of the run, whose models
it names (`null` for operations without a model). The launch values are checked as job parameters, `launch.checkpoint`
maps models to absolute directories and `source` is a mapping. A plan is refused on a
machine whose GPU or framework release differs from those of the plan, and is not
collected where no GPU is visible.

### Collection result

A collection of `simopus collector --run` prints one JSON object when it ends. The object
is one line, the last line of standard output: the lines before it are what the workers of
the collection wrote to standard output.

| Field | Content |
| --- | --- |
| `status` | `collection_complete` |
| `database` | Path of the PerfDB file |
| `invocation_id` | Key of the `invocation` row of the command |
| `runs` | One entry per run |

The object is printed only when every Collection ended; a failed Collection prints its error
instead. Each entry of `runs` has `run_id`, `model` (null for a run that belongs
to no model), `collections` (the `<collection_adapter>/<collection>` names the run executed),
`status` (`completed`) and `rows` (the number of rows the run stored). What the workers of
a run wrote is `stdout` and `stderr` of its `run` row ([core tables](#core-tables)). A dry
run prints the [assessment of the collection](api.md#collection-assessment-details) instead.

## Error v1

Machine-readable failures contain:

```json
{
  "schema_version": 1,
  "code": "stable_snake_case_code",
  "message": "human-readable context",
  "details": {}
}
```

`SimOpusError` is the Python base class, and its `to_payload()` returns this record.
Specialized exceptions also derive from a built-in class such as `ValueError` or
`RuntimeError`.

## Trace v4

Trace v4 is the structural resolved-op contract. It stores model identity (`model`,
`architecture`, `family`, `backend`), `runtime_input`, `runtime_resolved`, ordered `prefill`
and `decode` entries, and `prefill_composition` and `decode_composition` (a mapping
or null). Every entry has exactly `node_id`, `phase` (`prefill` or `decode`),
`layer_group`, `repeat` (the multiplicity of the layer group), `op`, the concrete `shape`
and `count`.

Latency, row source, interpolation and provenance are prediction evidence: they belong to
[`PredictionResult`](#predictionresult-v2).

## PredictionResult v2

`PredictionResult` is the output of an evidence-enabled UMD prediction. Its closed fields are:

| Field | Content |
| --- | --- |
| `operation` | `prefill`, `decode_forward` or `decode_sequence` |
| `model`, `architecture`, `family`, `backend` | Model and backend identity |
| `runtime_input`, `runtime_resolved` | The caller's and the resolved runtime values (extensible mappings) |
| `database` | `system`, `profile`, `backend` and `version` (the framework and release of the stack), `database_mode`, and `run_ids` (the PerfDB runs read by the prediction, earliest end time first) |
| `latency_ms`, `energy_mj`, `source` | Authoritative totals; `source` is `silicon`, `empirical`, `sol` or `mixed` |
| `composition` | The annotated composition tree; its totals equal the three fields above |
| `nodes` | Sampled `NodeEvidence` records |
| `sampling` | `policy` (`single`, `first_last` or `all`), `total_steps`, `recorded_steps` |
| `calibration` | Null, or `values` when the stored calibration changed canonical model geometry: the applied numeric values. Such a result has source `empirical` or `mixed` |

A result embeds no `OpTrace` and holds no local path.

Every result records `database.run_ids`. A result written before run selection, which
lacks them, or one that still carries operator-library fingerprints and a stack digest is
not readable; regenerate it from its recipe.

Every node is identified by `(phase, step, node_id)`. Each query records requested and representative
resolved keys, `kernel_source` and `exec_mode`, source, resolution, interpolation axes, substitutions,
and optional row metadata. `resolved_key` identifies a representative row or low interpolation corner; the
ordered `axes` list is authoritative for the complete interpolation. Query `role` distinguishes
leaf perf-table lookups from aggregate fallback-branch evidence so consumers do not double-count
aggregate latency. Aggregate primary-branch evidence uses `delegated` resolution because the child
leaf queries carry the actual exact/interpolated/SOL resolution.
Nested interpolation records one axis per actual bracket. For example, a GEMM blended across two
M slabs records `m`, each `n@m=...` bracket, and every contributing `k@m=...,n=...` bracket; a
single representative `resolved_key` is not a substitute for those slab-specific axes.

An unknown source is rejected when it is recorded. A query resolution is `exact`,
`interpolated`, `extrapolated`, `nearest`, `sol`, `fallback` or `delegated`. An
`extrapolated` query has a linear axis whose `requested` value lies outside `lower` and
`upper`: the method `linear_clamped` then answered from the one measured point
`lower == upper`, and `linear_extrapolated` continued the end slope. Inside the bracket
`linear_clamped` is an ordinary linear interpolation.

Single predictions record step 0. Decode sequences use `first_last` sampling by default and retain
exactly the first and last node/query details (with the natural zero/one-step reductions); `all` is
explicit and may produce large artifacts.
Top-level latency, energy, and source always cover every executed decode step, independently of
node-detail sampling.

Diagnostic breakdowns consume this contract directly: annotated `repeat` children own per-layer
totals, `NodeEvidence` owns operation attribution, and decode step communication remains outside
layer rows. Query aggregate and leaf roles must not be summed together.

Strict loading recomputes every sampled composition subtree. Node leaves must reference the matching
`NodeEvidence`; sum, max/winner, repeat, scale, and select latency/energy/source annotations must
agree recursively. Decode-sequence top-level totals are intentionally not reconstructed by summing
sampled steps: they continue to cover all executed steps, including unsampled ones.

## SGLang Simulator provider

The [SGLang Simulator provider](sglang-simulator-provider.md) is an in-process integration
contract, not a persisted schema.

Prefix-aware and chunked prefill forwards have `PredictionResult.operation == "prefill"`.
Their `runtime_input` and `runtime_resolved` mappings carry the extend length, prefix length, and
imbalance-correction identity.

## V4.1 native segment queries

A `dsv41_dspark_segment_module` query names its work with `module_variant`, a closed
JSON document (`NativeSegmentQuery` in `sdk/perfdb/dspark_segment.py`). The
[native-segment cost reference](native-segment-costs.md#causal-query-identity) owns its
fields and the domains of schemas 1 and 2.

Native segment `module_variant` schema 3 keeps schema 2's closed fields and derived
`draft_read_extent_tokens`, extending only uniform graph geometry to B1–B64.
It is used for B greater than eight or padded decode; small unpadded keys retain
schema 2. Logical `batch_size` and ordered input P/Q are unchanged. The
`decode_proposal`/`decode_target` flat `num_tokens` fields derive from their
capture key sizes times five/six. The same CollectPlan and OpSpec identity fields
remain authoritative.

## PerfDB SQLite schema

The PerfDB is one SQLite file with `PRAGMA application_id = 0x53494D50` and
`PRAGMA user_version = 23`. The schema is declared as SQLAlchemy classes in
`sdk/perfdb/schema/`, and `sdk/perfdb/schema/schema.sql` is the SQL text generated from
them (`python -m simopus.sdk.perfdb.schema.ddl`). `simopus collector --run` adds runs to
the file. The
[PerfDB architecture](../architecture/perfdb.md) explains the design; this section lists
what is stored and the calls that read and write it.

Every table is `STRICT`. JSON values are `TEXT` checked with `json_valid()`. Times are UTC
text, `YYYY-MM-DDTHH:MM:SS.ffffffZ`. No table of performance data has an UPDATE or DELETE
trigger; the triggers of the registry tables are listed
[below](#operation-registry-and-dispatch-tables). A run is
identified by its `run_id`, a row by its primary key and a calibration entry by its name.

### SQLite requirements

Every new connection checks the SQLite library the Python interpreter links, and the
file:

| Requirement | Reason | Failure |
| --- | --- | --- |
| SQLite 3.37.0 or later | `STRICT` tables | `PerfDBEngineError` |
| The JSON functions | JSON columns, vectors in views and triggers | `PerfDBEngineError` |
| `PRAGMA application_id` is `0x53494D50` | The file is a SimOpus PerfDB | `PerfDBFileError` |
| `PRAGMA user_version` is 23 | The file has the schema this SimOpus reads | `PerfDBFileError` |

The two file checks are skipped for a file that is being created (`create=True`) and has
no schema yet (`user_version` 0). The connection also turns foreign keys on.

### Engine calls

`sdk/perfdb/engine.py` holds the one database connection of a process
([the engine of the process](../architecture/perfdb.md#the-engine-of-the-process)):

| Call | Effect |
| --- | --- |
| `configure(location=None, *, writable=False, create=False)` | Makes `location` (a PerfDB directory or the file) the active PerfDB and returns its file. `None` finds it the usual way. Naming the active one again is free; naming another closes the current engine |
| `session()` | A new SQLAlchemy session on the active PerfDB; use it as a context manager |
| `use_database(location, *, writable=False, create=False)` | Context manager: makes `location` active inside the block, then restores the previous one. For tools that work on two files in turn |
| `close()` | Closes the engine; the next use finds the PerfDB the usual way |

### Core tables

| Table | Columns | Constraints |
| --- | --- | --- |
| `gpu` | `name`, `description` (JSON: a `gpu` and a `node` section) | Primary key `name` |
| `stack` | `stack_id`, `framework`, `framework_build`, `rocm`, `pytorch`, `aiter`, `composable_kernel`, `hipblaslt`, `rccl`, `amd_driver` | `pytorch` and `amd_driver` may be NULL; an unknown version of another column is the text `unrecorded` |
| `invocation` | `invocation_id`, `started_at`, `command` (JSON list), `plan` (JSON: the [complete plan](#complete-plan-v4)), `image`, `source_revision` | Primary key `invocation_id`; `plan`, `image` and `source_revision` may be NULL |
| `run` | `run_id`, `gpu`, `status`, `started_at`, `ended_at`, `stack_id`, `invocation_id`, `num_starts`, `stdout`, `stderr` | `gpu` references `gpu`; `status` is `running`, `completed` or `failed`; `ended_at` is NULL exactly while the run is `running`; a `completed` run has a `stack_id`, which references `stack`; `invocation_id` references `invocation` and is NULL for a run stored without a collect command; `num_starts` (default 0) counts the starts of a target the run has given a place (`store.allocate_starts`); `stdout` and `stderr` may be NULL |
| `run_model` | `run_id`, `model_path` (the HuggingFace repository id) | Primary key `run_id`; references `run` |
| `run_gpu_check` | `run_id`, `position`, `command` (JSON list), `exit_status`, `num_gpus`, `gpus_idle`, `error`, `output` | Primary key `(run_id, position)`; references `run`; `exit_status`, `num_gpus`, `gpus_idle` and `error` may be NULL; `num_gpus` and `gpus_idle` are NULL together; `gpus_idle` is 0 or 1 |
| `run_worker` | `run_id`, `position`, `spec` (JSON: the unit specification of the worker) | Primary key `(run_id, position)`; references `run` |
| `calibration` | `name`, `value` (JSON) | Primary key `name` |

`gpu` and the [registry tables](#operation-registry-and-dispatch-tables)
are the metadata, filled at initialization from
`src/simopus/sdk/perfdb/schema/initial_data.sql`. The other
tables hold performance data; of it, no prediction reads `invocation`, `run_gpu_check`,
`run_worker` and the columns `stdout` and `stderr` of `run`, which are
[what a run records about itself](../architecture/perfdb.md#what-a-run-records-about-itself).
A `run` is one collection: `gpu` is the GPU it ran
on and `started_at` the time it was registered, which names the run outside the
database. An `invocation` is one collect command, and the runs it collected name it in
`invocation_id`. `stack.framework` is the serving framework and `stack.framework_build` its
build; the framework release is the release part of the build and is not stored. Every
run references the `stack` row it measured, and runs with the same stack share the row.

What a run records about itself, column by column:

| Column | Meaning |
| --- | --- |
| `invocation.image` | The runtime image the command measured in. `--image IMAGE` supplies its identifier. By default the SimOpus image records its SGLang base image (`docker.io/lmsysorg/sglang-rocm@sha256:...`), and an ordinary host installation records NULL |
| `invocation.source_revision` | The Git commit of the SimOpus that ran the command (`simopus.__revision__`). NULL when SimOpus has no source revision, as in a SimOpus image built without `SIMOPUS_IMAGE_SOURCE_COMMIT` |
| `run.stdout`, `run.stderr` | What the worker processes of the run wrote to standard output and to standard error, each as one text; for a Collection that executed in the process of the session, what the rank group or the server its task started wrote (the scheduler processes of an Engine write to the streams of that process themselves, and nothing of that is stored). The lines of a worker follow a line `==> <worker name> <==`; the runbook describes [the two texts](../runbooks/standard-collection.md#logs-and-run-files). A byte that is not UTF-8 text and a NUL character are stored as U+FFFD. NULL when no such process of the run wrote to the stream: what a unit that executes in the calling process writes itself is not stored. SQLite holds at most 1,000,000,000 bytes in one text: storing more for one stream of a run fails |
| `run_gpu_check.position` | The place of the check among the checks of its run, 0 for the first. `simopus collector --run` checks the GPUs before the first Collection of a run and after every Collection (after each start of a Collection that starts its target more than once), so check `p` precedes the start with position `p` of the run (`server_run.position`, `trace_run.position`) and the last check follows the last Collection |
| `run_gpu_check.command` | The check command, by default `rocm-smi --showproductname --showtopo --showpids` |
| `run_gpu_check.exit_status` | The exit status of the command; NULL when the command could not be started |
| `run_gpu_check.num_gpus`, `run_gpu_check.gpus_idle` | How many GPUs the output names, and whether no process used a GPU (1) or one did (0). Both are NULL when the command failed or its output could not be read |
| `run_gpu_check.error` | Why the command could not be started or its output not read; NULL otherwise |
| `run_gpu_check.output` | What the command wrote to standard output and standard error together; empty when the command could not be started |
| `run_worker.position` | The place of the worker among the worker processes of its run, 0 for the first. The collect session stores the rows of the workers of a Collection before the first of them starts (of each kernel source in turn when every source runs in workers of its own), GPU by GPU and the workers of one GPU in the order it starts them, so a row does not say that its worker started. A Collection that executed in the process of the session has no row |
| `run_worker.spec` | What the worker executes, a JSON object: `gpu`, `perfdb_dir` (the PerfDB directory as the session named it), `backend` (the framework), `run_id`, `collection_adapter`, `collection`, `points` (the run points, each with `index`, `op` and `inputs`), `options` (the launch parameters of the job), `environment` (the variables the collection adds to the environment of the worker: those of `CollectConfig.environment` and those the collection adapter of the model declares; what the worker inherits from the collect process is not stored), `shard_index` and `num_shards` (the worker executes the run points whose place in `points` modulo `num_shards` is `shard_index`: all of them for 0 and 1), `device` (the device given to a parallel worker or to the worker of one kernel source; null otherwise), `position` (the place of this start of the target in the run: `server_run.position`, `trace_run.position`), `kernel_source` with `source_environment` for a worker bound to one kernel source, and `framework_build` and `operator_libs` (the framework build and the operator-library versions declared for the collection: null and empty when none is declared). The session stores the row before it starts the worker (`python -m simopus.sdk.collector.worker`) and gives the worker the same object on standard input |

### Operation registry and dispatch tables

The operations, their plan fields, the kernel sources and the dispatch rows are metadata
(`sdk/perfdb/schema/registry.py`). The
[PerfDB architecture](../architecture/perfdb.md#operation-registry-and-dispatch) says who
owns them, which database a process reads and how they are changed;
[dispatch](coverage.md#dispatch) says how a dispatch row is selected.

| Table | Columns | Constraints |
| --- | --- | --- |
| `op` | `name`, `graph_op`, `plan_op`, `collected`, `row_name`, `kernel_source_kind`, `dispatch_exempt_reason`, `dispatch_quant` | Primary key `name`; `graph_op` and `plan_op` are each `UNIQUE` and may be NULL; `collected` is 0 or 1; `kernel_source_kind` is `operator_library`, `framework_module` or `profiler_component`; an operation with a `row_name` is collected; a profiler component is collected, has a `row_name` and a `dispatch_exempt_reason` |
| `op_field` | `op`, `position`, `name`, `value_type`, `required`, `default_value` (JSON), `override_value` (JSON), `in_query_key`, `in_identity`, `in_token_count` | Primary key `(op, position)`; `UNIQUE (op, name)`; `value_type` is `int`, `float` or `str`; a required field has no default; a query key identifies the point; references `op` |
| `op_exec_mode` | `op`, `position`, `exec_mode` | Primary key `(op, position)`; `UNIQUE (op, exec_mode)`; `exec_mode` is `eager` or `cuda_graph` |
| `op_quant_alias` | `op`, `quant`, `position`, `dispatch_quant` | Primary key `(op, quant)` |
| `op_fixed_field` | `op`, `role`, `position`, `name`, `value` (JSON) | Primary key `(op, role, position)`; `UNIQUE (op, role, name)`; `role` is `filter` or `constant` |
| `kernel_source` | `name`, `kind`, `env` (JSON object) | Primary key `name`; `kind` as `kernel_source_kind`; `env` is NULL for a source dispatch cannot select, and always for a profiler label |
| `dispatch` | `dispatch_id`, `op`, `quant`, `exec_mode`, `default_kernel_source` | Unique index `ux_dispatch_identity (op, quant, coalesce(exec_mode, ''))`; `exec_mode` is `eager`, `cuda_graph` or NULL; references `op`; `(dispatch_id, default_kernel_source)` references `dispatch_source`, checked when the transaction commits |
| `dispatch_source` | `dispatch_id`, `position`, `kernel_source` | Primary key `(dispatch_id, position)`; `UNIQUE (dispatch_id, kernel_source)`; references `dispatch` and `kernel_source` |

What the columns mean:

| Column | Meaning |
| --- | --- |
| `op.name` | The name the collector knows the operation by: a Collection lists it among the operations it supplies |
| `op.graph_op`, `op.plan_op` | The name of the operation's node in a UMD op-graph, and its name in a CollectPlan and in a dispatch lookup |
| `op.row_name` | The row class that holds the operation's points. `op_fixed_field` rows with the role `filter` select its rows in a shared row class; rows with the role `constant` are fields every row has and does not store |
| `op.dispatch_exempt_reason` | Why a collected operation has no dispatch row. A framework module that states a reason needs none: a plan names the kernel source of each of its shapes |
| `op.dispatch_quant`, `op_quant_alias` | The one quantization the operation's dispatch rows are keyed by, or the names dispatch treats as another name |
| `op_field.in_query_key`, `op_field.in_identity`, `op_field.in_token_count` | Whether a prediction keys its lookup on the field, whether the field identifies a measured point, and whether it multiplies into the token count of a shape |
| `op_field.default_value`, `op_field.override_value` | The value of an absent optional field, and a value the plan always carries |
| `kernel_source.env` | The environment that routes SGLang to the source during collection; `{}` when nothing is set |

An operation is dispatch-routed when it has a dispatch row; no column stores that.
A dispatch row is keyed by operation, quantization and execution mode: it names no GPU
and no framework version.

Five triggers say what a foreign key cannot: a `dispatch_source` row is refused, on
insert and on update, when its kernel source has no `env` or is of another kind than
the operation of its dispatch row; and a kernel source that a dispatch row selects, or
an operation that has dispatch rows, cannot be changed to break that (`kernel_source`,
`op` and `dispatch` update triggers). A refusal raises `PerfDBWriteError` from
the store calls.

`simopus.sdk.perfdb.store` writes the tables (`put_operation`, `delete_operation`,
`put_dispatch`, `delete_dispatch`, `put_kernel_source`), and
`describe_registry(path)` returns
them as plain data: `kernel_sources`, `operations` with their `plan_fields`, and
`dispatch`.

### Calibration entries

`calibration` holds parameter sets by name. The database checks only that a value is
JSON. The name convention (`sdk/perfdb/calibration.py::calibration_name`) is

```text
<kind>/<run_id>[/<model>]
layer_overhead/72/amd/GLM-5.2-MXFP4
pipeline_bubble/72
pd_ttft/85/deepseek-ai/DeepSeek-R1
```

An entry belongs to a run. A prediction reads the entries of the runs it names
(`PerfDB.calibration`): it asks the run that ended last first and takes the first entry
it finds.

| Kind | One entry per | Written by | Content |
| --- | --- | --- | --- |
| `layer_overhead` | Run and model | Collection `generic/calibration` | The micro overhead probe of the model ([fields](collector-measurements.md#generic)) |
| `pipeline_bubble` | Run | Collection `generic/calibration`, from the `Allreduce` rows of the same run | The bubble per extra pipeline rank and how it was derived ([fields](collector-measurements.md#generic)) |
| `runtime_fit` | Run and model | An offline fit | Decode, prefill and ragged runtime fits ([estimator calibration](#estimator-calibration-v2)) |
| `decode_forward` | Run and model | An offline fit of whole-forward measurements | Decode-forward anchors |
| `serving_overlay` | Run and model | An offline fit; experimental | Serving-level corrections. Default prediction does not load it |
| `pd_ttft` | Run and model | `put_pd_ttft_fit`, with constants from an offline fit of PD serving measurements | `offset_ms`, `scale_ms`, `exponent`, `created_at`, `provenance` |

`calibrated_models(run_ids)` lists the models that have a `layer_overhead` entry of one
of the runs.

#### Fixed PD TTFT parameter sets

A `pd_ttft` entry holds one fixed parameter set for a model and a run
(`sdk/perfdb/pd_ttft.py`). The
[PerfDB design](../architecture/perfdb.md#fixed-pd-serving-ttft-parameters) explains
why the set is supplied and how it is named.

| Call | Effect |
| --- | --- |
| `PDTTFTFit(model_path, run_id, offset_ms, scale_ms, exponent, created_at="", provenance=None)` | One parameter set. `model_path` is non-empty text and `run_id` is the id of the run whose measurements the parameters go with; `offset_ms` and `scale_ms` are finite and not negative, `exponent` is finite and positive; `provenance` is a JSON mapping or `None` |
| `put_pd_ttft_fit(fit)` | Stores a set in the active PerfDB. A set without `created_at` gets the current time. The run must be registered in the PerfDB, and a set is never replaced: a second set of the same name raises `PerfDBWriteError` |
| `stored_pd_ttft_fit(model_path, run_id)` | The stored set, or `None` |
| `PerfDB.pd_ttft_fit(model_path)` | The set of one of the runs the prediction reads, the run that ended last first, or `None`. A `PerfDB` that was open when a set was added must be reopened |

`provenance` should state the reference workload and the applicable domain without
embedding raw logs.

### Row tables and views

Each row class of `sdk/perfdb/schema/rows.py` declares one stored shape and derives:

| Object | Columns |
| --- | --- |
| Table `<row>` | `run_id`, or `<run table>_id` for a class with run-level columns; the key columns; the value columns. Primary key: that first column plus the key columns; `WITHOUT ROWID`. Value columns are `NOT NULL` with `CHECK (<column> >= 0)`. The first column references the run-level table when there is one, else `run_model` for a class with a model, else `run` |
| Table `<run table>` (only for a class with run-level columns) | `<run table>_id` (primary key), `run_id`, `position`, the run-level columns, all `NOT NULL`; `UNIQUE (run_id, position)`. `run_id` references `run_model` for a class with a model, else `run`. Every start of the target is one row, and two starts with the same run-level values are two rows. `position` is the place of the start among the starts of its run, 0 for the first: every start a `collect` call makes (a Collection, or each launch of its rank group) takes the next place (`run.num_starts`), so it is unique within the run across several calls |
| View `collection_<row>` | `run_id`, `model_path` (class with a model), `position` and the run-level columns (class with run-level columns), the key columns, the value columns. An `INSTEAD OF INSERT` trigger stores a row in the tables above and aborts when the model differs within one run or the run-level values differ within one start of the target |
| `prediction_columns` and `prediction_key` of the class | What a prediction reads through `collection_<row>`: `model_path` (class with a model), the run-level columns, the key columns, the value columns. Rows of the `completed` runs the prediction names; for one model, run-level values and key (`prediction_key`), the row of the run with the latest `ended_at`, then the highest `run_id`, then the highest `position`, which a prediction does not read |

Column names are CollectPlan field names, and each column is marked `key()`, `value()`,
`start()`, `run_level()` or `model()`
([declare a row](../architecture/perfdb.md#declare-a-row)). [Row classes](#row-classes)
lists every class with its Collections and columns. Class attributes of a row class:

| Attribute | Meaning |
| --- | --- |
| `__row__` | Name of the row table; the view is named after it |
| `__run_table__` | Name of the run-level table; required exactly when the class has `run_level()` columns, and such a class has the column `position`, marked `start()`. Row classes of one Collection may share it when their run-level columns are the same |
| `__collections__` | The `<collection_adapter>/<collection>` names that produce the row (documentation of the class) |
| `__derive__` | `False` for a class whose tables, views and trigger are written by hand |

Row classes that carry a vector are written by hand in `sdk/perfdb/schema/vectors.py`:

| Table | Columns |
| --- | --- |
| `mla_ragged_extend` | `run_id`, `point`, `kernel_source`, `kv_cache_dtype`, `exec_mode`, `num_heads`, `forward_mode` (`EXTEND` or `MIXED`), `latency_ms`; primary key `(run_id, point)` |
| `mla_ragged_extend_request` | `run_id`, `point`, `position`, `prefix_len`, `extend_len`; one row per request of the point |
| `dspark_run` | `run_id`, `tp_size`, `request_pool_capacity`, `sampler_capacity`, `padding_disabled`, `has_cpu_seq_lens`, `acceptance_law`, `supports_source_work`; the three flags are 0 or 1, and `acceptance_law` is the law the Engine of the run ran under, `dspark_match_expected_351_v1` or `natural` |
| `dspark_run_capture` | `run_id`, `capture_size`: one row per batch size the engine captured graphs for |
| `dspark_work` | `run_id`, `point`, `phase` (`prefill` or `decode`): one work of the DSpark worker. A work is what a call of the worker had to do: its requests and, for a decode call, its decode facts. The calls of a run that have the same work are one point |
| `dspark_work_decode` | `run_id`, `point`, `target_seq_len_upper_bound`, `buffer_capacity`, `buffer_device_matches` (0 or 1), `capture_size`, `target_attention_variant`, `verify_plan_cpu_max_seq_len` (NULL when the scheduler keeps no host copy of the sequence lengths): the facts only a decode work has |
| `dspark_work_request` | `run_id`, `point`, `position`, `prefix_len`, `extend_len`, `max_new_tokens` |
| `dspark_work_segment` | `run_id`, `point`, `segment_kind`, `latency_ms`: one of the disjoint segments of one work |

Their views show a vector as a JSON array: `requests` is `[[prefix_len, extend_len], ...]`
in `collection_mla_ragged_extend`, and `[[prefix_len, extend_len, max_new_tokens], ...]`
with `capture_sizes` in `collection_dspark_segment_prefill` and
`collection_dspark_segment_decode`. Their triggers abort when the captured sizes differ
within one run, or the requests or decode facts differ within one work.
A prediction reads `run_id` and `point` of these classes. Of `MlaRaggedExtend` it reads,
for one model, `kernel_source`, `kv_cache_dtype`, `exec_mode`, `num_heads`,
`forward_mode` and `requests` vector, the row of the named run that ended last. Of
`DsparkSegmentPrefill` and `DsparkSegmentDecode` it reads every row of every named run; the
worker-segment operation decides which run answers a work that several runs measured.

The [Qwen3.8-27B tutorial](../../examples/model-support/qwen38/README.md) supplies optional module row declarations as patches; they are not part of the default SDK schema, and the patches set their own schema version.

### Row classes

The row classes are `ROW_CLASSES` of `sdk/perfdb/schema/`. Every class has `run_id`. A
class with a model also has `model_path`: every class except the five that the `generic`
Collections store. The row name is the class name in snake case (`FfnBlock` is
`ffn_block`). The value column is `latency_ms`.

A class with the key column `phase` holds the prefill and the decode rows of one subject;
`phase` is `prefill` or `decode`. `prefix_len` is the number of tokens of one request in the
KV cache before the forward and `extend_len` the number the forward adds: 1 in a decode row.
A prefill row of `Attn` or `ServerAttnModule` has `prefix_len` 0. `seq_len` of a
`ServerPrompt` row is the length of the prompt in tokens. The
[naming rules](../architecture/perfdb.md#names-of-tables-and-columns) define the words the names are built from.

| Row class | Stored by | Run-level columns | Key columns |
| --- | --- | --- | --- |
| `Gemm` | `generic/gemm` | - | `kernel_source`, `quant`, `exec_mode`, `m`, `n`, `k` |
| `FfnBlock` | `generic/ffn_block` | - | `kernel_source`, `quant`, `exec_mode`, `hidden_size`, `intermediate_size`, `tp_size`, `num_tokens` |
| `Attn` | `generic/attn_prefill`, `generic/attn_decode` | - | `kernel_source`, `attn_dtype`, `kv_cache_dtype`, `exec_mode`, `num_heads`, `num_kv_heads`, `head_dim`, `phase`, `batch_size`, `prefix_len`, `extend_len` |
| `FusedMoe` | `generic/fused_moe` | - | `kernel_source`, `quant`, `exec_mode`, `num_experts`, `num_experts_per_tok`, `hidden_size`, `moe_intermediate_size`, `moe_tp_size`, `moe_ep_size`, `distribution`, `num_tokens` |
| `Allreduce` | `generic/allreduce` | - | `tensor_dtype`, `tp_size`, `size_bytes` |
| `MlaModule` | `mla_prefill` and `mla_decode` of `deepseek-r1`, `deepseek-r1-0528-mxfp4`, `deepseek-v3.2`, `glm-5.2`, `glm-5.2-mxfp4`, `glm-5.3`, `kimi-k3`, `glm-5.3-flash` | - | `kernel_source`, `kv_cache_dtype`, `exec_mode`, `num_heads`, `phase`, `batch_size`, `prefix_len`, `extend_len` |
| `MlaExtend` | `deepseek-r1/mla_extend` | - | `kernel_source`, `kv_cache_dtype`, `exec_mode`, `num_heads`, `batch_size`, `prefix_len`, `extend_len` |
| `MlaRaggedExtend` | `deepseek-r1/mla_ragged_extend` | - | `point`; each point also stores the other columns of the table `mla_ragged_extend` and the vector `requests` ([vector tables](#row-tables-and-views)) |
| `KdaModule` | `kda_prefill` and `kda_decode` of `kimi-k3`, `glm-5.3-flash` | - | `exec_mode`, `num_heads`, `phase`, `batch_size`, `extend_len` |
| `TraceDecode` | `kimi-k3/trace_decode` | `exec_mode`, `tp_size`, `moe_ep_size` (table `trace_run`, key `trace_run_id`, one row per start at `position`) | `component`, `batch_size` |
| `ServerAttnModule` | `deepseek-v4-pro/server_modules`, `qwen3.8-flash-next/server_modules` | `attn_dtype`, `kv_cache_dtype`, `exec_mode`, `tp_size`, `attention_dp_size` (table `server_run`, key `server_run_id`, one row per start at `position`) | `layer_group`, `phase`, `batch_size`, `prefix_len`, `extend_len` |
| `ServerPrompt` | `deepseek-v4.1-flash/server_prompt` | - | `kernel_source`, `batch_size`, `seq_len` |
| `MoeModule` | `deepseek-v4-pro/server_modules`, `qwen3.8-flash-next/server_modules`, `kimi-k3/latent_moe` | - | `exec_mode`, `moe_tp_size`, `moe_ep_size`, `phase`, `distribution`, `num_tokens` |
| `DsparkSegmentPrefill` | `deepseek-v4.1-flash/dspark_segments` | The columns of the table `dspark_run` and the vector `capture_sizes` | `point`, `segment_kind`; each point also stores the vector `requests` |
| `DsparkSegmentDecode` | `deepseek-v4.1-flash/dspark_segments` | The same as `DsparkSegmentPrefill` | The same; each point also stores the columns of the table `dspark_work_decode` |

A `ServerPrompt` row is the time a server process needs for a prompt before its
scheduler sees the request, while `batch_size` prompts are in handling at once.
`kernel_source` says how the prompt reaches the server: as a chat message
(`sglang_chat`) or as token ids (`sglang_generate`). The row holds no time of a
forward and nothing of the admission of the scheduler. It depends on no fact of a
server start, so it has no run-level table: the table `server_prompt` references
`run_model`, and the model of the run names the tokenizer.

`generic/calibration` stores no row; it returns
[calibration entries](#calibration-entries). The
[collector measurements](collector-measurements.md#catalog) list the Collections and
state the statistic each row holds.

### DeepSeek V4.1 native runs

A completed run that holds `deepseek-v4.1-flash/dspark_segments` rows is a native run.
A prediction names none: the `dspark_segments` rows of every run it reads answer a query.

`sdk/perfdb/dspark.py` reads the runs back. `read_table` reads the rows of a stack of
SGLang at a release in `>=0.5.21,<0.6`, development builds included, and refuses any
other stack (`require_native_runtime_stack`). For every stored segment it builds the
query the contract builds for the same work (`NativeSegmentQuery`), from the segment and
the work the columns of its row hold (the TP size of its run, its requests and, for a
decode row, its decode facts), and returns it with the `run_id` of the row; the model,
`exec_mode`, `target_attention_variant`, `tp_size`, `phase`, `batch_size`, `prefix_len`
and `num_tokens` are derived from the `segment_kind` and the `module_variant` of that
query.
`source_facts(database, tp_size)` returns the `acceptance_law` (`None` for `unrecorded`)
and `has_cpu_seq_lens` of the runs of a TP size that hold rows, and raises `ValueError`
naming the runs when they recorded different values. Besides `tp_size`, a prediction reads
no other column of `dspark_run` and no row of `dspark_run_capture`.

The captured graph sizes and whether a batch pads to one come from the capture profile of
the caller (`DecodeExecutionProfile`). This path does not read its required
`runtime_compatibility_id`; the DeepSeek-V4.1-Flash server configurations under
`docs/examples/simulator/` name `deepseek-v4.1-flash`.

### SQLite read view

`PerfDB` is what a prediction reads: the completed runs it names. It reads through the
engine of the process (`sdk/perfdb/engine.py`), which opens the file read-only
(`mode=ro`) with one short-lived connection per use.
[How a prediction reads](../architecture/perfdb.md#how-a-prediction-reads) explains the
design; `db` below is a `PerfDB`:

| Call | Returns | Read from |
| --- | --- | --- |
| `open_runs(run_ids, *, perfdb_dir=None, database_mode=None)` | A `PerfDB` on the completed runs `run_ids`. `FileNotFoundError` when an id is not a completed run; `ValueError` when no id is given or the runs ran on several GPUs | The `run`, `stack` and `gpu` tables |
| `PerfDB(system, *, backend=..., version=..., perfdb_dir=None, database_mode=None)` | The entry of the SGLang Simulator: a `PerfDB` on every completed run on the GPU `system` whose stack is `backend` at the framework release `version` (`runs_of_release`). `FileNotFoundError` when there is none | The same |
| `list_runs(perfdb_dir=None, *, tail=None)` | Every run, oldest first by end time (a running run by its start time): `run_id`, `gpu`, `status`, `started_at`, `ended_at`, `ops`, `models`, `rows` and the stack fields of each | The `run`, `stack`, `run_model` and `calibration` tables, the operation registry and the row tables |
| `db.read_rows(op, *, model=None)` | The stored rows of one operation as dicts under plan field names, or `None` when the runs have none. `op` is the operation's plan name or its registry name | The `collection_<row>` views |
| `db.model_rows(model, fill)` | The runs restricted to the rows of one model. Its `read_rows(op)` adds every `fill` field a row does not have | The `collection_<row>` views |
| `db.rows(source, **equals)` | The rows of one row class, given as the class or its row name, with the columns of `prediction_columns` | The `collection_<row>` views |
| `db.calibration(kind, *, model=None)` | The [calibration entry](#calibration-entries) `<kind>/<run_id>[/<model>]` of one of the runs, the run that ended last first, or `None` | The `calibration` table |
| `db.pd_ttft_fit(model_path)` | The [fixed PD TTFT parameter set](#fixed-pd-ttft-parameter-sets) of a model, as a `PDTTFTFit`, or `None` | The `calibration` table |
| `load_estimator_calibration_meta`, `stored_serving_calibration_overlay` | The [estimator calibration](#estimator-calibration-v2) of a model; its `serving_overlay` entry | The `calibration` table |
| `db.run_ids`, `db.system` | The runs, the one that ended first first, and the GPU they ran on | The `run` table |
| `db.stack` | The stack of the run that ended last, as a flat mapping ([stack metadata](#stack-metadata)) | The `stack` row of that run |
| `db.framework_version` | The framework release of that stack, `0.5.17` for the build `0.5.17.dev36+gcb05a44f3`; `None` when the run recorded no build | `stack.framework_build` of that run |
| `db.system_spec` | The hardware description of the GPU, as a `SystemSpec` | The `gpu` table |
| DeepSeek V4.1 worker segments and `load_native_segment_assets` | See [native runs](#deepseek-v41-native-runs) | The rows of the native runs and their acceptance law |

`read_rows` finds the rows through the operation's `OpSpec`, a row of the
[operation registry](#operation-registry-and-dispatch-tables):

| `OpSpec` field | Use |
| --- | --- |
| `row_name` | Name of the row class that holds the operation's points (`"gemm"`). `None` means the operation has no rows of its own, and `read_rows` returns `None` |
| `row_filter` | `(column, value)` pairs that select the operation's rows in a row class several operations share; the filter columns are removed from the returned rows, except `model_path` |
| `row_constants` | `(field, value)` pairs added to every returned row, because the Collection never varies them (`("kernel_source", "triton")`) |
| `kernel_source_kind` | The operation gets the rows of kernel sources of this kind; the rows an operation of another kind stores in the same table are not returned |

For example `dsv4_c128_prefill_module` reads the `server_attn_module` rows
where `layer_group = 'c128'`, `phase = 'prefill'` and `prefix_len = 0`, and gets
`kernel_source = "aiter"` on every row.

Values have the stored SQLite types and JSON vectors come back as Python lists. A file that
is not a SimOpus PerfDB or has another schema version raises `PerfDBFileError`, an unsupported SQLite library raises
`PerfDBEngineError`, as does a lock held for longer than `engine.LOCK_WAIT_SEC` or an error of
the disk that the first statement of a connection meets (an SQLite that reads the file for that
statement, 3.48 and newer), and a database that cannot be read after that raises
`PerfTableReadError` with its cause; none
of them is a `PerfDataNotAvailableError`, so code that falls back on missing rows cannot
hide them.

An open `PerfDB` keeps a token of the file (inode, modification time and size). When the
file changed after the runs were opened, `cache_key()` and `pd_ttft_fit()` raise
`PerfDataNotAvailableError` "PerfDB revision changed; reopen the database": open the
runs again.

### Row and plan identity

A stored row holds what its Collection varies, under plan field names. Fields the model
determines are not stored: the operation that reads the rows of its own model passes them
as `fill`. Fields a Collection never varies are declared once as `OpSpec.row_constants`
(`kernel_source` of the KDA, server-attention, MoE-module and Kimi-K3 component rows). A field a point
did not record is the text `unrecorded`. `allreduce` rows have no `kernel_source` column;
`row_kernel_source` returns `rccl` for them.

Op-specific identity fields are declared once as typed `PlanField` rows of the
operation (table `op_field`). A field has one name in the plan, in the row
object and in the table column.

`sdk/perfdb/row_schema.py` is the only scalar normalization and row-identity
path. A missing or non-numeric `latency_ms` is invalid. A runtime lookup cache may key on a
subset of the row identity; the subset is marked on the same `PlanField` (`in_query_key`) and
is contained in the plan identity. Operation loaders consume `row_query_identity`. The
dispatch-selected `kernel_source` stays a cache dimension, so rows from different sources
cannot overwrite one another.

For MLA decode rows, `prefix_len` is the KV history length. Exact grid histories hit
exact rows; histories between grid points use the operation's interpolation path.

`sdk/perfdb/op_rows.py::op_row` turns a measured point of an operation into the row object
of its row class; `Collected.row` calls it from a reduction.

## Installed simulator delivery and results

The [image workflow](../../user/sglang-simulator-cli.md) runs `simopus simulator`, which writes
working files of one serving simulation. They carry no `schema_version` of their own and
do not reuse model-forward release schemas; the command verifies no source or revision.

| File | Writer | Content |
| --- | --- | --- |
| `server-config.*`, `workload-config.*` | `simopus simulator --run` (`cli/simulator/runtime/session.py`) | The two configurations as given. The server configuration holds `server_args`, `simulation` and, optionally, `env`, the environment variables of the server process as strings |
| `server-args.json`, `simulation.json` | `simopus simulator --run` | The `server_args` the server read, with its host and port, and the `simulation` section of the server configuration: `platform`, `predictor` and `scheduler`. A DeepSeek-V4.1-Flash predictor names the model ID and revision, the progress kind, `repeated_points: "mean"`, and how the client sends its prompts as `prompt_kernel_source` (`sglang_generate` for a fixed-length workload, `sglang_chat` for AgentX): the simulated server holds a request by the `server_prompt` row of that path before its scheduler sees it. It holds the parameter document of the analytic model as `native_analytic_model` (`collective_latency_ms`, `launch_latency_ms`, `policy`, `calibration`, `tp_size` and `schema_version: 2`; the hardware rates are those of the `gpu` description of the PerfDB) and the capture profile as `native_capture_profile` (exactly `component_realization`, `decode_graph_backend`, `fallback_policy`, `full_forward_realization`, `graph_batch_policy`, `graph_capture_batches`, `kv_page_size`, `runtime_compatibility_id` and `schema_version`) |
| `result/request-timings.jsonl`, `result/result.json` | `simopus simulator --run` with a `fixed_length` workload (`cli/simulator/runtime/fixed_length.py`) | One row per request, with its `phase` (`warmup`, `prepare` or `formal`) and the timing snapshot of the server; the summary of each phase, whose `formal` section holds the metrics of the run |
| `result/resolved-workload.json` and the Harness exports | `simopus simulator --run` with a Harness workload (`cli/simulator/runtime/harness.py`) | The workload after native loading and local endpoint binding; the files the Harness writes, such as `profile_export.jsonl`, `profile_export_aiperf.json`, `phase_windows.json` and `simulation_events.jsonl`, in the formats of the Harness |
| `run.json` | `simopus simulator --run` | `server_command`, `client_command`, `sdk_revision`, the SimOpus revision of the run or null when the SDK has none, `perfdb`, the PerfDB file the server read, and `wall_seconds` |

Reported latency and throughput are virtual serving metrics. A completed run is not a
numerical qualification or a statement of silicon accuracy.
See the [delivery contract](../../user/sglang-simulator-cli.md) for use and scope.
