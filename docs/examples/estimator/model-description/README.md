# Describe a model through an existing family

**Level: Advanced**

Copy the bundled Kimi-K3 configuration to a local tutorial name, then inspect
how the existing [UMD family](../../../developer/architecture/umd.md) turns it into
operations and a [CollectPlan](../../collector/missing-data/README.md).
Work in the [SimOpus image](../../../user/built-in-estimator-setup.md#4-enter-the-image-and-check-simopus).
No network, GPU devices or weights are used, and no measured data is read: the
CollectPlan reads the operation registry of the PerfDB at `/perfdb` of the
container.

Read [the complete program](run.py).
From the repository root:

```bash
python docs/examples/estimator/model-description/run.py \
  --output-dir results/examples/model-description
```

The program prints the model name and family, `layers=93 hidden_size=7168`
and the output directory. A rerun overwrites the files in that directory.

## What the program changes

It copies the configuration of `moonshotai/Kimi-K3` to
`tutorial/Kimi-K3-copy` under the output directory. The process
selects that local configuration directory and constructs a `SupportRegistry`
containing the tutorial name and the existing `KIMIK3` family.

The registry and environment selection last only for this program. The bundled
configuration, installed registry and published support matrix are unchanged.
The copied name does not identify a newly trained checkpoint.

## Follow the generated work

The program targets MI350X with B1, input/history 4096, TP8/EP1 and SGLang 0.5.19. These inputs
are explicit in its `resolve_op_trace` and `generate_collect_plan` calls.

| Output | What to inspect |
| --- | --- |
| `model-configs/tutorial--Kimi-K3-copy_config.json` | The copied model configuration |
| `model-description.json` | Family, geometry, layers and symbolic operations |
| `op-trace.json` | Resolved `runtime_input`/`runtime_resolved`, prefill and decode operations |
| `collect-plan/collect_plan_summary.md` | Proposed operation groups, kernel sources and shapes |
| `collect-plan/collect_plan.json`, `collect_plan.yaml` | Exact collection requirements and companion operations |

In the trace, inspect a node's `shape` and `repeat`: a repeated model
layer does not require a separate Python implementation for each copy.
`runtime_resolved` shows derived settings such as the MoE TP width.

The CollectPlan targets the tutorial name and contains no measured latencies.
It does not establish native collection, complete cost coverage or performance
accuracy for that name.

For a real checkpoint, check whether the existing family's geometry and
operators match it, then follow the
[model extension guide](../../../developer/sdk.md#adding-a-new-static-model).
A new architecture needs an implementation and validation beyond this
configuration-only exercise.
