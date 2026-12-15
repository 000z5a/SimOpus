# Unified Model Description (UMD)

UMD describes a model's work once: its geometry, operations, shapes and how
their costs combine. Collection expands that description over a grid;
estimation binds it to one runtime point. Both use the same work identities.

## Architecture overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/simopus-umd-flow-dark.svg">
  <img alt="UMD shares model work between GPU collection and CPU estimation, with compatible PerfDB costs joining the two paths." src="../../assets/simopus-umd-flow.svg">
</picture>

The GPU path collects measurement rows. The CPU path queries compatible costs and
composes an estimate. UMD connects the two without owning GPU execution or
database storage.

## Model work

A description combines two inputs:

- **Model geometry:** a version-controlled configuration, including layer counts,
  hidden dimensions, attention heads and experts.
- **A family template:** the operations and composition shared by models with
  the same execution structure.

An operation node has a stable identity, symbolic shape, condition and layer
group. Runtime binding supplies workload lengths, batch dimensions, precision
and placement. The composition declares which nodes run, how layer groups
repeat, and where costs are summed or combined.

The [model-configuration design](model-config.md) owns geometry loading and
its documented exceptions. Fitted latency corrections belong to calibration
entries of the PerfDB; the bundled Qwen3-32B-FP8 configuration still carries
two, which that design documents.

## Collection and estimation

| Path | Bind the description to | Produce |
| --- | --- | --- |
| Collection planning | An authored scan grid and exact target platform | A CollectPlan of concrete operation identities and shapes |
| Estimation | One workload and runtime configuration | Compatible cost queries, latency and throughput |

The collector expands a plan into work items, one per operation, shape and
kernel source, and routes each to the Collection that supplies its operation. The
Collections that receive the work of one model share one new PerfDB run, and each
stores the rows of its reduction. See the
[collection flow](collector.md#the-collection-flow). Changing a model
configuration does not make costs from another GPU, framework release or
execution profile interchangeable.

Without a grid, `generate_collect_plan` plans the default envelope of the model
family. An explicit `scan_grid` starts from no family default: the plan holds the
work of the product of the axes it names, with the `server_prompt` shapes of its
prefill points for a family whose prompt handling is collected, and a phase whose
work uses an axis the grid does not name is refused. A collect job always authors its grid. Grid
coverage is requested work, not measured support. See the
[model grid](../../user/reference/collect-jobs.md#model-grid)
and the [default grids](../../../src/simopus/sdk/estimator/models/umd/scan_grids.py).

The public planner's optional `phases` selects prefill, decode or both (the
default). Independent PD pools can therefore use independent grids without
collecting the other phase's Cartesian product. Phase selection precedes
shape expansion; it does not filter or relabel collected measurements.
A collect job selects the phases by the axes of an entry: `prefill_extend_len`
collects prefill and `decode_prefix_len` collects decode. Use separate entries
with their own grids for independent prefill and decode requirements.

## Runtime binding

Binding resolves values in this order:

1. Explicit runtime inputs.
2. Model geometry.
3. Family defaults.

A forward call on a model that names no `exec_mode` can enter binding with the default
mode of its phase as an explicit input; the
[rows of the runs](perfdb.md#rows-without-a-recorded-execution-mode) decide.

Both numeric and structured APIs use the same field constraints and family
engine. Every family declares prefill and decode compositions; it does not
provide a separate hidden latency sum. Shape expressions resolve without `eval`,
and graph construction checks node, layer-group and composition agreement.

An operation trace describes the bound graph and concrete query shapes.
`PredictionResult` adds numerical costs, selected measurements, substitutions
and provenance. Keeping them separate lets a reader distinguish required work
from the data used to price it.

See the [runtime and composition contracts](../reference/api.md#umd-runtime-and-graph-contracts)
for defaults, phase policies, ragged calibration and trace fields. Static/PD
serving approximations belong to the backend; they do not change UMD model work.

## Artifacts and interfaces

| Artifact | Contents | Entry point or reference |
| --- | --- | --- |
| Model description | Geometry, operation graph and both phase compositions | `build_model_description`; [model schema](../reference/schemas.md#umd-model-v2) |
| Runtime configuration | Concrete static or disaggregated inputs | [Runtime schema](../reference/schemas.md#runtime-v1) |
| CollectPlan | Models, operations, shapes and kernel sources | `generate_collect_plan`; [plan schema](../reference/schemas.md#collectplan-v2) |
| Operation trace | Bound work and composition without selected costs | `resolve_op_trace`; CLI `collector --list --model ID --view trace` |
| Prediction result | Costs, query evidence and source identities | [Public result API](../../user/reference/api.md#prediction-result-types) |

The [expression grammar](../reference/schemas.md#shape-expression-trees) defines
symbolic shape functions. Collector consumes a plan through
`simopus collector --run`, which generates the plans of a job's model entries and
holds them in its [complete plan](../../user/reference/collect-jobs.md#complete-plan);
application calls use the [public SDK](../../user/reference/api.md).

## Family templates

SimOpus maps a checkpoint's Hugging Face architecture to a registered family.
A family is a reusable execution structure, not a performance-data namespace.
Examples from the featured models are:

| Model | Family | Work represented |
| --- | --- | --- |
| DeepSeek-R1 | `DEEPSEEK` | MLA modules, MoE and shared-expert work |
| GLM-5.2 | `DEEPSEEKV32` | DSA module queries with model-specific geometry and indexer identity |
| Kimi-K3 | `KIMIK3` | KDA and Gated MLA layer groups with LatentMoE |
| DeepSeek-V4.1-Flash | `DEEPSEEKV41` | The segments of the DSpark worker call |

The [family registry](../../../src/simopus/sdk/estimator/models/families.py)
owns the complete mapping. The support registry selects model/platform
capabilities and scan overrides; `simopus collector --list`
shows registrations. Maintained measurement and accuracy scope belongs to the
[support matrices](../../user/README.md#select-a-supported-configuration).

Fused modules may be coarse graph nodes when they match the measured boundary.
Backend differences must stay visible in graph construction and query identity,
without a second model-specific cost path. The
[V4.1 worker segments](deepseek-v41.md#coarse-native-worker-segments)
are such nodes.

## Shape variables and binding rules

`B` binds model batch, `E` new prefill work, `P` cached prefix and `G` decode
history. Uniform prefill points use `S=E+P`; ordered ragged requests retain
their full work and execution-profile identities rather than replacing them
with a mean. Parallel widths, dtypes and operation realizations must match the
selected graph and target.

Collection, stored rows and queries interpret shapes through the shared
`OpSpec` contract. UMD declares identities; registered adapters at each layer
provide executable behavior. The SDK does not import the CLI or a Simulator
adapter to construct model work. The [binding reference](../reference/api.md#shape-variables-and-binding-rules)
owns exact variables, divisibility rules and runtime-only adapter options.

## Explicit prepared graphs

`FamilySpec.prepare_forward` translates ordered request facts and an explicit
execution profile into a prepared model description. It preserves model identity
and does not query costs. Estimation and `generate_prepared_collect_plan`
materialize the same graph. A prepared plan of DeepSeek V4.1 native operations
lists the coordinates of the works prediction looks up. The
[run points](collector-v41.md#run-points) of the Collection that supplies those
operations come from the grid of a job, like those of every Collection.

Partial module/composition plans describe only their declared work; they are
not complete model estimates or replacements for a full plan. The
[prepared-graph contract](../reference/api.md#prepared-model-graphs) defines
accepted compositions, source/profile requirements and unsupported cases.
