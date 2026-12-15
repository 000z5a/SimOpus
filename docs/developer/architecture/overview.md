# SimOpus architecture

SimOpus connects target-GPU measurements to CPU estimation and serving
simulation through a shared model-work description. The Built-in Estimator
composes costs with a simplified system model. SGLang Simulator combines these
costs with native scheduling and cache behavior on a virtual clock.

These components support lower-cost deployment and optimization studies for LLM
systems, especially agentic applications. The
[project purpose and direction](../../roadmap/product-direction.md) guides
architectural choices; this page describes the implemented boundaries.

## System at a glance

[Play the architecture walkthrough](../../assets/simopus-architecture.html)
to follow the shared model work, GPU collection, CPU estimation and serving
simulation. Use Previous and Next to inspect a step, or Play for the full flow.
Motion illustrates the connections, not execution time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/simopus-architecture-dark.svg">
  <img alt="The public SDK connects Collector, PerfDB and Estimator; its costs support the Built-in Estimator and the Framework Simulator." src="../../assets/simopus-architecture.svg">
</picture>

The Unified Model Description (UMD) describes the work: model operations, their
shapes and how they combine. It supplies two related flows:

| Flow | Input and steps | Output |
| --- | --- | --- |
| Collect on the target GPU | Derive a CollectPlan from UMD, route its work to the Collections that supply it, and execute them into one new collection run of the PerfDB | The rows of the run, reduced from what its Collections collected, with the GPU and software stack of the run; calibration entries where a Collection derives them |
| Predict on the CPU | Bind UMD to the requested workload and layout, look up compatible costs, then combine them | Latency, throughput and a component trace explaining the estimate |

CollectPlan is the list of measurements the model requires. PerfDB stores the
collection runs, the rows of each run and the calibration entries. A
prediction reads the rows of the completed runs it names; it does not
launch GPU collection when a row is missing.

For example, a change to input length or tensor parallelism changes the bound
work and its cost queries. It does not make measurements from a different GPU or
framework release interchangeable. A missing or incompatible input remains
visible in the result or error of the selected API.

SGLang Simulator adds request scheduling, batching, cache state and a virtual
clock around these costs. The provider prices the selected forward pass and the
time a server needs for a prompt before its scheduler sees the request; the
simulator owns request progress and scheduling. A model-forward estimate alone
[does not include the complete serving system](../../user/results.md#comparison-scope-and-accuracy).

## Current layers

The SDK has three domain components: **Collector**, **PerfDB** and **Estimator**,
with shared contracts beside them. UMD, backend composition and memory budgets
belong to Estimator. CLI tasks call these components through the public SDK.

| Part | Responsibility and boundary | Read more |
| --- | --- | --- |
| UMD | Describe geometry, graphs and composition; bind runtime inputs and derive plans. It neither measures kernels nor chooses storage. | [UMD](umd.md) |
| Collector | Route planned work to Collections, execute them on the target stack and store what they measured in one new collection run: the rows their reductions return. It composes no model cost. | [Collector](collector.md) |
| PerfDB | Own the schema, collection runs, calibration entries and the views that store rows. A prediction reads the completed runs it names. Interpolation, fallback and model composition stay with the prediction. | [PerfDB](perfdb.md) |
| Estimator | Resolve graph costs and compose static or prefill/decode-disaggregated estimates, with explicit topology, transfers and source evidence. | [Public API](../../user/reference/api.md), [SDK guide](../sdk.md) |
| Resource model | Estimate declared tensor storage and KV budgets without PerfDB or a serving runtime. Capacity is not measured allocation or an OOM guarantee. | [Resource model](resource-model.md) |
| Simulator integration | Translate native forward requests, and the prompts of arriving requests, into public SDK calls. The simulator owns scheduling, request progress and virtual time; the provider owns costs. | [SGLang integration](sglang-simulator-integration.md) |

The outer CLI owns arguments, job orchestration and presentation. For example,
`simopus.cli.collector` manages a job's lifecycle while `sdk/collector/` performs
the measurements. The SDK never imports the CLI or repository tools.

### Public integration boundary

External consumers import `simopus.sdk`, including its supported request, result,
error and source types. Internal moves preserve public imports, signatures,
defaults, units and errors. SDK implementations import their owning contracts
directly; they do not import the facade or a Simulator adapter. Adapters do not
inspect private bindings or patch cost/database methods.

Static and PD estimation select phase execution modes independently. Forward
and Simulator calls follow their own lookup policies. The
[PerfDB mode-selection rules](perfdb.md#rows-without-a-recorded-execution-mode)
define defaults, compatible rows and reported substitutions. Capture-bucket
choice and first-capture time are outside steady-state component estimates.

Prediction results retain component costs, lookup decisions and source identity.
Real-serving results have a separate contract; comparing them requires matching
workloads and metric scope.

## Correctness invariants

SimOpus uses two complementary invariants:

1. **Collect covers predict.** The UMD-derived collection plan and the queries of a
   prediction use the same operation identities and shape fields. The plan samples the
   configured ranges, and an operation can interpolate a prediction that falls between
   measured points. The rows do not prove that the underlying kernel matches serving.
2. **Collect equals serve.** Dispatch, runtime binding, and the kernel source and execution mode
   a row records ensure the measured realization represents the serving path. Stack and execution-mode mismatches fail closed; they
   are not repaired with nearest-version substitution.

Model-level validation is an additional gate. Passing both invariants establishes data-path
consistency, not end-to-end accuracy.

A change to a shared measurement or a model-forward cost follows the
[accuracy and generalization rules](../design-rules.md#accuracy-changes-and-generalization).

### Empirical PD serving TTFT

When a run a prediction reads has fixed `pd_ttft` parameters for the model,
Estimator reports mean PD TTFT from a three-parameter
empirical formula. Only the reported mean TTFT and its derived E2E metrics
use it; phase costs, capacity throughput, TPOT, static estimates and
low-level Forward or Simulator calls retain their calculations.
[Prefill cost and serving TTFT](../notes/prefill-ttft.md#with-fixed-parameters)
owns the formula and its batch approximation; the
[PerfDB contract](perfdb.md#fixed-pd-serving-ttft-parameters) owns storage
and lookup.

## Shared contracts

The following concepts cross layers and must have one owner:

- model and runtime configuration;
- operation, shape, dispatch, and performance-table identity;
- UMD graph, trace, and collection plan;
- PerfDB collection run and stack;
- prediction result, component trace, error, and provenance;
- benchmark recipe, expanded case, real-run result, and comparison contract; and
- simulator provider request and response.

Runtime interfaces evolve in place and do not expose numbered method, configuration, filename, or
policy alternatives. Persisted contracts use strict readers and may carry an integer
`schema_version`; that value describes a file shape and does not select runtime behavior or promise
indefinite backward compatibility in this pre-1.0 project.

## Dependency rules

- Domain packages do not import CLI or repository scripts.
- Shared contracts do not import collectors, prediction backends, workflows, or user interfaces.
  Importing one, or the recipe module (`simopus.sdk.estimator.recipes`), loads no prediction
  execution: not `simopus.sdk.estimator.batch`, `SglangRocmBackend`, `UMDStaticModel` or
  the cost implementation of an operation.
- UMD may declare required work but does not execute silicon collection. Deriving a plan
  reads the operation registry and the dispatch rows of the PerfDB, never its performance data.
- Collectors consume plans and shared identities but do not import prediction implementations.
- PerfDB storage does not contain model-specific composition policy, interpolation or
  the read policy of a missing cost: those are the Estimator's. It reads its own operation
  registry, validates CollectPlans against it (`sdk/perfdb/collect_plan.py`) and names the
  work of the DeepSeek V4.1 DSpark rows (`sdk/perfdb/dspark_segment.py`, `sdk/perfdb/dspark.py`).
  It imports the shared contracts; the contracts import no SDK component.
- Backends consume UMD and performance-query contracts; they do not bypass them with family-specific
  latency paths.
- Tools and workflows compose domain interfaces. Generated data and publication policy remain
  outside the SDK hot path.
- New frameworks, platforms, operators, model families, and simulators use explicit registries or
  adapters rather than unrelated central branches.

The relations between the operation registry and the dispatch rows are
constraints of the PerfDB.

[Design rules](../design-rules.md) owns the rules for placing behavior
([cohesion and interface review](../design-rules.md#cohesion-and-interface-review))
and for integrating a model for both the Built-in Estimator and the Simulator
([uniform model integration](../design-rules.md#uniform-model-integration)).
See [simulator integration](sglang-simulator-integration.md) for request
translation, cost calls and clock updates.

## Extension points

| Change | Primary extension points | Required evidence |
| --- | --- | --- |
| Model or family | version-controlled model configuration, UMD family/graph, support registry, the model's collection adapter class | geometry, graph, collect-plan and prediction checks |
| Operation | its row in the operation registry of the PerfDB, a Collection that supplies it, its row class, query identity, prediction adapter | dispatch rows where dispatch selects its kernel, completed collection of its plan, silicon rows where claimed |
| GPU or framework version | the hardware description in the PerfDB, support registry, stack contract, collection runs of their own | exact environment identity and validation |
| Prediction backend | runtime configuration and backend interface | component trace, fail-closed cases, reference comparison |
| Simulator | provider contract and adapter | unit/metric conformance and unsupported behavior |

An extension is complete only when code, data, support matrices and documentation agree. Registration
alone does not create a support or accuracy claim.

## Evolution

Broader coverage of models and inference techniques, more inference engines and
frameworks, more efficient capability onboarding, distributed-system modeling,
optimization guidance, RL and training are described
in the [roadmap](../../roadmap/README.md). They are directions, not current
support claims; the [support matrices](../../user/README.md#select-a-supported-configuration)
record maintained capability.
