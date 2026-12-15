# Roadmap

SimOpus's next priorities are guided by the
[project purpose and direction](product-direction.md). These are future goals;
the [support matrices](../user/README.md) describe what is available today.

## More models, frameworks and complex agentic workloads

Extend coverage of frontier models and techniques such as quantization, pipeline
parallelism (PP) and decode context parallelism (DCP). Add Framework Simulator
integrations for vLLM, ATOM and other inference frameworks. Address the
performance demands of multi-turn conversations, tool calls, parallel branches,
context reuse and rapidly changing load.

## RSI and optimization agent interfaces

Extend the public SDK so agents can query performance data, scan workloads and
configurations, inspect cost breakdowns and compare candidates. Use simulation
to guide hardware experiments in recursive self-improvement (RSI) loops.

## Distributed inference at scale

Model scale-up and scale-out systems, including GPU supernodes and multi-node
clusters. Capture compute, memory, communication, placement, contention and
execution overlap across these topologies.

## SOTA guide for new AMD platforms

Use compute, memory and interconnect specifications to project the performance
of state-of-the-art (SOTA) inference on platforms such as AMD Instinct MI450 and
MI455. Compare model, precision and parallelism choices to guide early platform
and deployment planning, then validate projections as target-platform
measurements become available.

## Guidance for system optimization

Improve execution and scheduling models for existing hardware and operator
implementations. Study bottlenecks, communication and execution overlap to guide
engine optimizations, distinguishing practical optimization targets from
performance bounds under idealized assumptions.

Longer-term research includes more efficient model integration and measurement
reuse, and extending system models to reinforcement learning and training.
