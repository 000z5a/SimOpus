# Contribute to SimOpus

Start with one task, find its owner and run the checks for that boundary.
[Guides](../user/README.md) owns user setup and public interfaces; this entrance
explains how to change and review the implementation.

## Make a first contribution

1. Read [CONTRIBUTING](../../CONTRIBUTING.md), create a focused branch and use an
   issue when design or coordination is needed.
2. Find the owner below and read its contract before changing shared behavior.
3. Make one reviewable change, update its documentation and run local checks.
   [Documentation changes](../../CONTRIBUTING.md#documentation) have a short path.
4. Open a PR with commands, actual results and remaining limitations. Merge only
   when GitHub can merge it into `main` without conflicts.

| Change | Start here | First local checks |
| --- | --- | --- |
| Improve a guide or diagram | [Writing and publication](documentation.md) | Links of the changed pages, the rendered page, navigation and diagrams |
| Add a model or operation | [First model-extension exercise](sdk.md#first-exercise-load-a-checkpoint-through-an-existing-family), [SDK extensions](sdk.md), [UMD design](architecture/umd.md) | Data coverage of the model or operation |
| Add or change a collection adapter, a Collection, a task or a timer | [Collector development](sdk.md#collector-development), [Collector design](architecture/collector.md), [development constraints](native-implementation-details.md) | A dry run of an affected job; matching GPU validation for changed measurement behavior |
| Change measured lookup or dispatch | [PerfDB](architecture/perfdb.md), [dispatch and data inventory](reference/coverage.md) | Predictions of the affected recipes before and after the change |
| Change a CLI command | [Change a command](repository-layout.md#change-a-command) | The help text and the affected commands |
| Extend a simulator adapter | [Simulator integration boundary](architecture/sglang-simulator-integration.md#stable-boundary) | Identified execution cases |

The full requirements remain in CONTRIBUTING. CPU software checks do
not replace GPU measurements or source-qualified validation.

## Find your way

Use the [architecture overview](architecture/overview.md) for component
boundaries, the [repository layout](repository-layout.md) to locate code and
the [SDK guide](sdk.md) to extend it. Before changing a shared cost, moving
behavior between components or integrating a model, read the
[design rules](design-rules.md). Documentation has its own
[writing and publication guide](documentation.md).

For Simulator changes,
[run a local comparison](architecture/sglang-simulator-environment.md#run-a-local-comparison).
[AGENTS.md](../../AGENTS.md) routes repository automation.

<details>
<summary>Component designs and internal references</summary>

### Architecture

- [Overview](architecture/overview.md)
- [UMD graphs and composition](architecture/umd.md)
- [Collector](architecture/collector.md)
- [DeepSeek V4.1 Flash collection](architecture/collector-v41.md)
- [PerfDB](architecture/perfdb.md)
- [Resource model](architecture/resource-model.md)
- [Model configuration](architecture/model-config.md)
- [MLA module and kernel paths](architecture/mla-dual-path.md)
- [Prefix reuse and chunked forwards](architecture/prefix-chunk-forward.md)
- [DeepSeek V4](architecture/deepseek-v4.md) and [DeepSeek V4.1](architecture/deepseek-v41.md)
- [SGLang Simulator integration](architecture/sglang-simulator-integration.md)
- [SGLang Simulator environment](architecture/sglang-simulator-environment.md)

### Internal references

- [Persisted schemas](reference/schemas.md)
- [Dispatch and data inventory](reference/coverage.md)
- [Collector measurements](reference/collector-measurements.md)
- [Simulator provider](reference/sglang-simulator-provider.md)
- [Native-segment costs](reference/native-segment-costs.md)
- [Prepared native-segment API](reference/native-segment-prepared.md)
- [Public Python API](../user/reference/api.md)
- [Internal API and tooling contracts](reference/api.md)
- [Public command-line reference](../user/reference/cli.md)
- [Resource and memory contracts](reference/resource-budget.md)
- [Environment variables](reference/environment-variables.md)
- [Simulation and serving comparison metrics](reference/simulation-metrics.md)

</details>

## Maintenance

Use the [maintainer workflows](runbooks/README.md) for collection, Simulator maintenance,
native segment inputs, measurement policy and calibration.

- [Validation scope and retained sources](validation.md)
- [Modeling notes](notes/README.md)
