# Project purpose and direction

SimOpus provides system performance modeling, prediction and simulation for
large language model systems, with particular attention to agentic applications.
It combines target-hardware measurements with execution models to evaluate how
models, workloads, software implementations, deployment configurations and
hardware affect performance. The aim is to guide hardware selection, deployment
planning and system optimization at a lower cost of experimentation.

This document guides product planning, architecture, development, refactoring,
validation, documentation and communication across the project. The
[architecture](../developer/architecture/overview.md) describes implementation
boundaries; the [support matrices](../user/README.md) define current capability.
The development directions below are goals, not additional support claims.

## What users should gain

The current focus is inference on AMD GPUs, especially agentic workloads with
long contexts, multiple turns, parallel calls and changing load. Users can reuse
existing performance data to compare candidates on CPU, then concentrate costly
GPU experiments on the candidates worth validating.

Performance behavior includes latency, throughput and resource needs for a given
configuration, and how those results change with arrivals, growing context,
prefix reuse, batching, communication and resource contention. The useful
outcome is a clearer deployment choice or optimization direction, with enough
explanation to decide what to test on hardware.

| Users | Decisions SimOpus should help them make |
| --- | --- |
| AI infrastructure and inference-service teams | Compare changing agentic loads, concurrency, batching, cache and prefill/decode configurations to guide deployment and tuning. |
| Inference-framework and engine developers | Explore scheduling and execution alternatives at lower cost, then prioritize GPU validation of promising changes. |
| Hardware buyers and solution architects | Compare platforms, GPU counts and configurations before acquiring the target GPUs, using available target-platform data and performance objectives. |
| Model, operator and runtime developers | Inspect component costs to prioritize operator, fusion and communication work by its potential system benefit. |
| Performance and systems researchers | Compare the current implementation, optimization potential under practical constraints and idealized performance references. |

## A shared modeling foundation

The Unified Model Description (UMD) describes model work and derives its
CollectPlan. Collector measures the corresponding execution, PerfDB stores
compatible costs and their identities, and Estimator composes those costs for
the selected work and configuration.

Measurements may cover an operator, a fused module or an explicitly defined
framework execution stage. Collection and prediction share the model-work
description, while measurements retain their hardware, software implementation,
precision, execution mode and parallel layout. Reliability depends on matching
the modeled work and data to the target execution, stating approximations and
validating the resulting estimates against hardware within their declared
scope. Component breakdowns and data provenance help users understand a result.

UMD, CollectPlan and the collection workflow provide a foundation for reducing
the effort of adding models, configurations and techniques. Better measurement
reuse, selection of necessary collection work and lower integration cost remain
research and development goals. They must preserve prediction reliability as
coverage grows.

## Two ways to study performance

**Built-in Estimator** uses a simplified system model for quick configuration
studies. It combines model-execution costs for input/output lengths, fixed
batches and parallel layouts, including colocated prefill/decode and separate
prefill/decode pools. Some paths include explicit system or queueing
approximations. It supports scans, cost analysis and initial deployment
estimates; improving execution and scheduling models remains part of the
direction.

**Framework Simulator** reuses the target framework's native control
logic to study dynamic workloads. The workload driver supplies requests,
arrivals and dependencies. The framework owns scheduling, batch construction,
cache state and request progress. SimOpus supplies forward or execution-stage
costs, and the simulation advances virtual time. Reusing native logic reduces
the behavioral drift of reimplementing an engine. A new framework version still
needs the corresponding adapter, compatible data and validation.

The paths can be combined: screen configurations, study dynamic behavior, then
validate selected candidates on hardware. Upper-layer applications can organize
parallel experiments, searches and workload-dependent configuration choices
through these interfaces. A cost estimate alone does not implement an automatic
optimizer or deployment controller. See the
[examples](../examples/README.md) for current usage and the
[Simulator design](../developer/architecture/sglang-simulator-integration.md)
for integration ownership.

## Performance goals for optimization

| Reference | Question |
| --- | --- |
| Current implementation | What performance does the existing framework logic deliver with compatible execution costs? |
| Optimization potential under practical constraints | With the current hardware and operator implementations, how much could better scheduling, execution, communication or overlap improve performance? |
| Idealized performance reference | Under explicit operator, resource and execution assumptions, where are the throughput upper bound or latency lower bound? |

The second reference is an engineering goal: combine measured native-operation
costs with execution dependencies, capacity, communication, contention and
overlap constraints to identify useful performance targets. A credible attainable
target requires a suitable system model and validation; adding measured
operation costs alone does not establish it.

A framework-independent system model should express execution dependencies and
resource limits explicitly, with scheduling policies that can be replaced and
compared. This would support studies of both concrete engines and more ideal
execution arrangements.

## Development directions

1. **More models, frameworks and complex agentic workloads.** Broaden coverage
   of frontier models, quantization and parallel mechanisms, including measured
   pipeline parallelism (PP) and decode context parallelism (DCP). Add Framework
   Simulator integrations for vLLM, ATOM and other engines. Address multi-turn
   conversations, tool calls, parallel branches, context reuse and changing load.
2. **RSI and optimization agent interfaces.** Extend the public SDK to help
   agents query performance data, scan configurations, inspect component costs
   and compare candidates. Use simulation to guide hardware experiments in
   recursive self-improvement (RSI) loops.
3. **Distributed inference at scale.** Model scale-up and scale-out systems,
   including GPU supernodes and multi-node clusters. Describe compute, memory,
   communication, placement, contention and execution overlap together.
4. **SOTA guide for new AMD platforms.** Use hardware specifications to project
   state-of-the-art (SOTA) inference performance on new AMD platforms, including
   MI450 and MI455. Guide early platform and deployment choices, then validate
   projections as target-platform measurements become available.
5. **Guidance for system optimization.** Develop execution and scheduling
   models for existing hardware and operator implementations. Separate practical
   optimization targets from bounds under explicit idealized assumptions.

More efficient model integration, measurement reuse and collection selection
remain research goals. Longer-term work extends beyond inference to reinforcement
learning (RL) and training, with their own execution, communication and scheduling
models. The [roadmap](README.md) expands the near-term priorities.

## Interpreting current capability

- CPU prediction reuses available data; new hardware and execution paths still
  need an appropriate data or modeling foundation.
- Support depends on the model, hardware, software implementation,
  configuration and data coverage together.
- Built-in point estimates and means do not establish tail-latency service-level
  agreements. Serving-simulation metrics also depend on the workload, included
  request population and measurement interval.
- Analytical costs, hybrid sources and resource budgets each have their own
  scope. Complete system optimization bounds, RL and training remain goals.

See the [roadmap](README.md) for development directions and the
[support matrices](../user/README.md) for implemented and measured capability.
