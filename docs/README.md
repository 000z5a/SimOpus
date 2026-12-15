# SimOpus documentation

SimOpus models, predicts and simulates LLM system performance, especially for
agentic applications. Choose an entrance below; the website and repository
share the same maintained guides.

## Overview

[Project purpose and direction](roadmap/product-direction.md) explains who
SimOpus serves, its modeling foundation and long-term goals.
[Roadmap](roadmap/README.md) describes the five development directions.

## Guides

[Choose a workflow](user/README.md), install its environment and use its
features. The support pages linked there define maintained configurations.
[Concepts and terms](user/concepts.md) defines the abbreviations and SimOpus names.
Use the [CLI reference](user/reference/cli.md), [Python API](user/reference/api.md),
[results guide](user/results.md) and [troubleshooting](user/troubleshooting.md)
when you need to look something up.

## Architecture

The [architecture overview](developer/architecture/overview.md) connects the
shared model work, Collector, PerfDB, Estimator and Simulator integration.
It links to individual component designs and their technical contracts.

## Examples

[Examples](examples/README.md) contains the setup-to-Pareto video and complete
runnable exercises. Each exercise states its level, inputs and expected outputs.
For a first run, choose [Kimi-K3 estimation](examples/estimator/first-prediction/README.md) or
[serving simulation](examples/simulator/first-simulation/README.md). Both run on CPU in
the SimOpus image.

## Contribute

[The developer entrance](developer/README.md) helps you find the component to
change; the [SDK developer guide](developer/sdk.md) and the
[design rules](developer/design-rules.md) guide the change.
[CONTRIBUTING](../CONTRIBUTING.md) owns development and review requirements.

Use [Support](../SUPPORT.md) for questions and bug reports, follow the
[code of conduct](../CODE_OF_CONDUCT.md), and use the
[security policy](../SECURITY.md) for vulnerability reports.
