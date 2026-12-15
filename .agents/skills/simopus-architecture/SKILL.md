---
name: simopus-architecture
description: Reason about SimOpus layers, ownership, dependencies, extension points and product direction. Use when reviewing a design, deciding where behavior belongs, or adding a model, operation, framework or resource formula.
---

# Skill: SimOpus architecture lens

Use this skill when deciding ownership, dependencies, extension points or product
direction. The [architecture overview](../../../docs/developer/architecture/overview.md)
owns the current design; [Develop](../simopus-develop/SKILL.md) owns implementation and
verification. A directory move alone does not reduce coupling.

## Positioning

The [project purpose and direction](../../../docs/roadmap/product-direction.md)
guides all work: help users study LLM deployment and optimization choices at
lower experiment cost, especially for agentic workloads.

- **Implemented within documented scope:** UMD model work and CollectPlans,
  Collector, SQLite PerfDB, static and PD estimation, structured result evidence,
  analytical memory/KV budgets, and SGLang serving simulation through native
  scheduling logic. Existing HYBRID/SOL policies permit implemented analytical
  alternatives; inspect each operation's actual source and limits.
- **Further development:** broader model, quantization, parallelism and engine
  coverage; more efficient capability onboarding; stronger distributed-system
  and optimization-potential modeling; expansion toward RL and training.

The [roadmap](../../../docs/roadmap/README.md) owns intended directions. The
[support matrices](../../../docs/user/README.md) own maintained capability;
[validation](../../../docs/developer/validation.md) owns evidence. Do not classify
an existing partial capability as wholly future work, or imply that a roadmap
goal or support registration has been validated.

## Current architecture

| Owner | Responsibility | Boundary |
| --- | --- | --- |
| Estimator / UMD | Model configuration, family graphs, runtime binding and model-derived CollectPlans | No GPU measurement or storage policy in model graphs |
| Collector | Collection adapters, tasks, timers, records and reduction into stored rows | Shared execution mechanisms name no model/operation; model decisions stay in its adapter |
| PerfDB | Schema, hardware/operation/dispatch metadata, runs, row views and calibration | No model composition, interpolation or cost fallback inside storage |
| Estimator / costs | Query compatible measurements, interpolate or use implemented alternatives, compose forward/static/PD costs | No collection or publication side effects |
| Estimator / resources | Structural storage and KV budgets with declared runtime allowances | Independent of PerfDB, Torch, SGLang and measured allocation |
| CLI and integrations | Input translation, task orchestration and presentation through `simopus.sdk` | No copied formulas, private-binding inspection or SDK dependency on adapters |
| SGLang Simulator and Harness | Native scheduling/cache/virtual time, and native client workload causality respectively | SDK supplies costs; it schedules neither client arrivals nor serving requests |

Shared public values belong to `sdk/contracts/`, which imports no SDK component;
the PerfDB imports neither the Collector nor the Estimator. SDK implementations depend
on their domain owners, not the facade or CLI. Use the
[repository map](../../../docs/developer/repository-layout.md) for module locations.

### Collection and data ownership

A model has one collection adapter, plus shared operations from `generic`.
A Collection declares work, task, timer, regions, passes and reduction. Tasks,
timers, locators and the session provide reusable mechanisms. The
[Collector architecture](../../../docs/developer/architecture/collector.md) owns
their lifecycle and the boundary between SDK collection and CLI job orchestration.

PerfDB metadata has one authored copy in `initial_data.sql`. Every new invocation
adds runs; row objects are stored through `collection_<row>` views. Predictions
read named completed runs, and the last-ended selected run answers a shared
point. Calibration is a named JSON value tied to a run. The
[PerfDB design](../../../docs/developer/architecture/perfdb.md) owns access, row
selection and [names](../../../docs/developer/architecture/perfdb.md#names-of-tables-and-columns).
Keep registries, readers and source checks with their existing owners; do not
add model-specific tables.

## Design review decisions

Follow the [cohesion rules](../../../docs/developer/design-rules.md#cohesion-and-interface-review).
For a proposed change, identify the producer, consumers, mutable state, resource
lifetime and dependency direction before choosing files or abstractions.

1. Keep behavior with the component that owns its decisions. Justify a new
   abstraction through actual reuse or a domain boundary; do not add one for an
   anticipated use.
2. Trace both Built-in Estimator and Simulator consumers of shared costs. Keep
   public imports, defaults, units, errors and persisted identities stable in a
   refactor; deliberate contract changes need explicit review.
3. Keep requested settings distinct from observed execution: phase, logical and
   padded work, rank scope, precision and Graph realization must agree. Missing
   metadata is not a reason to infer a compatible identity.
4. Keep one implementation. Removing a path also removes its unused aliases
   and wrappers; it does not add a compatibility registry.

## Correctness and comparison scope

- **Collect covers predict:** UMD plan and query identities agree over the
  authored workload. Interpolation between measured points is an operation's
  policy, not extra collection or a guarantee of accuracy.
- **Collect equals serve:** dispatch, runtime binding and recorded realization
  represent the serving work. A stored row, runtime flag or successful CPU plan
  alone does not establish which kernel executed.
- **Model forward and serving differ:** the client owns submissions and closed-loop
  replacement; the framework owns admission, batches and progress; the provider
  prices that work. Whole-request elapsed time is not isolated forward time.

PD models independent pools and rate-matches their capacities. Supplied
[PD TTFT parameters](../../../docs/developer/architecture/overview.md#empirical-pd-serving-ttft)
are a separate empirical serving policy; they do not change phase, Forward or
Simulator costs or introduce a training API.

For accuracy changes, follow the
[generalization contract](../../../docs/developer/design-rules.md#accuracy-changes-and-generalization).
Locate the error at the smallest meaningful layer: metric identity, conditioned
forward cost, event/time accounting, then closed-loop behavior. Preserve full
affected-case comparisons, independent holdouts and supplied progress assumptions.
Never absorb an unexplained serving residual into a model-forward coefficient.
Preparation, numerical repeatability and hardware accuracy remain separate.

## Extension model

| Extension | Required path |
| --- | --- |
| Model or family | Pinned configuration, UMD work, operation adapters, support registration, derived plan, collection adapter, data coverage and validation; follow the [SDK guide](../../../docs/developer/sdk.md#adding-a-new-static-model) |
| Operation or stored shape | Registry, row class/query contract, Collection/reduction, cost operation, UMD use and dispatch or stated exemption; follow [operation integration](../../../docs/developer/sdk.md#adding-a-new-operation-and-its-perfdb-rows) |
| Framework, GPU or Simulator adapter | Explicit configuration/realization and its own measurements/validation, using the [public integration boundary](../../../docs/developer/architecture/sglang-simulator-integration.md#stable-boundary) |
| Resource formula or parameter | Attributable tensor/runtime term and independent validation under the [resource owner](../../../docs/developer/architecture/resource-model.md#measurements-improve-formulas-and-system-parameters) |

DeepSeek V4.1 follows the same family, operation, plan, collection and storage
boundaries; the [module-first contract](../../../docs/developer/architecture/deepseek-v41.md)
defines its native work. A whole-worker alternative does not fill missing module
measurements. Keep calibration domains and progress semantics explicit.

Authored simulations take server YAML and native Harness workload YAML. Reuse
shared startup/readiness/process ownership while preserving Fixed's raw-token
adapter and AgentX workload behavior. A new workload needs no case ID in core
code. Memory profiles remain optional diagnostic inputs, not a requirement for
every analytical budget or deployment.

## Review checklist

Before accepting the design, check that it has one owner per behavior, inward
dependencies, explicit supported and unsupported outcomes, and public-interface
verification at each changed boundary. Review retained data and projections under
their existing owners; never rewrite evidence to make a new design appear valid.
Update the affected architecture, interface, usage and skill documents together.
The result must be understandable without private environment or chat history.
