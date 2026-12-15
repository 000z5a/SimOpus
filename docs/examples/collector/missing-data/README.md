# Derive collection requirements from a model

**Level: Advanced**

Derive the operations that one Kimi-K3 workload needs collected before choosing
a GPU runtime. Work in the [SimOpus image](../../../user/built-in-estimator-setup.md#4-enter-the-image-and-check-simopus)
and run from the repository root.
Planning needs no GPU devices or model weights and reads no measured data:
it reads the operation registry and the dispatch rows of the PerfDB at `/perfdb`. Every
PerfDB holds them, so the PerfDB of the image serves as well as a mounted one. The dry run
at the end reads the same PerfDB and stores no row in it.

## Describe the workload

[grid.yaml](grid.yaml) supplies the
dimensions directly:

| Field | Value | Meaning |
| --- | --- | --- |
| `B` | 1 | Batch size |
| `S` | 4096 | Prefill input length |
| `G` | 4096 | Decode history length |
| `tp` / `ep` | 8 / 1 | Model parallel placement |

This is a collection grid, not a Built-in Estimator request recipe. In particular,
`G` names the decode history, not an output length.

```bash
python docs/examples/collector/missing-data/generate_plan.py \
  --version 0.5.22 --out results/examples/kimi-collection-plan
```

[generate_plan.py](generate_plan.py)
reads the grid and generates the CollectPlan through the public SDK:

```python
from simopus.sdk import generate_collect_plan, write_collect_plan

plan = generate_collect_plan(
    "mi350x_sglang_framework",
    version="0.5.22",
    models=["moonshotai/Kimi-K3"],
    scan_grid=grid,  # the `grid` mapping of grid.yaml
)
write_collect_plan(plan, "results/examples/kimi-collection-plan")
```

The capability `mi350x_sglang_framework` selects MI350X framework-integrated
SGLang collection, and `--version 0.5.22` names the SGLang release the plan is
generated for, that of the SimOpus image. The model description and these dimensions determine the
operation identities and shapes. The program prints its inputs and the paths
of the three files it wrote.
`--capability`, `--model` and `--grid-config` change the other inputs.

## Inspect the plan

Open the generated files:

| File | Contents |
| --- | --- |
| `collect_plan_summary.md` | Models, operations, kernel sources and shape counts |
| `collect_plan.json` | Full typed plan, exact shape fields and companion requirements |
| `collect_plan.yaml` | The same plan in YAML |

The summary lists attention modules, MoE components, GEMMs, collectives and
full-model decode components. Its estimated task count, 31 for this grid,
multiplies shapes by selected kernel sources; it is not a count of Collections,
finished measurements or complete model predictions. GEMM and fused-MoE shapes
include both eager and CUDA Graph modes unless the grid restricts `exec_mode`.

Read `companion_ops` as well as `tasks`. Kimi's plan includes
`predictor_calibration`, which is required by the Built-in Estimator and is collected
by the `generic/calibration` Collection rather than from an ordinary graph shape.
Collecting a handful of GEMMs does not supply all the costs required by the
model.

## Use the plan in a collection

A collect job generates its plan the same way when it runs: a `model` entry
with a `grid` takes the place of `models` and `scan_grid`, the GPU is the one
the command observes and the release is that of the framework build installed
where the job runs. The
[TP8 job](../kimi-k3-tp8/kimi-k3-tp8.yaml) of the next exercise declares this
model and grid under the
[axis names of a job](../../../user/reference/collect-jobs.md#model-grid), so it
collects this workload without being given the file. See
[plan generation](../../../user/reference/cli.md#plan-generation).

Collection routes every work item of the plan to the Collection that
supplies its operation, and the Collections that receive work store their rows
in one collection run. A dry run checks the job on CPU. It registers no run
and stores no row, so it reads the PerfDB at `/perfdb` as it is:

```bash
simopus collector --run --config docs/examples/collector/kimi-k3-tp8/kimi-k3-tp8.yaml --dry-run
```

```text
The job is valid as far as it was checked.
[not checked] no GPU is visible: kernel sources, the run points of grids, launch parameters against the Collections, weights, devices and memory were not checked
```

On this host the command exits 2: the format of the job and its model were
checked against the support registry, and nothing that needs a GPU or a
framework was. It does not route the plan, check GPU memory, load weights or
execute kernels. In the collector container the same dry run, given the
`checkpoint` of the model entry, plans the job and reports one
`[collection] <collection_adapter>/<collection>: <n> run point(s)` line per
Collection: eleven Collections, five of the `generic` collection adapter and
six of the `kimi-k3` collection adapter, including `generic/calibration` for
the companion operation. A plan with an operation that no Collection supplies
is refused before the report, with exit status 1. Use the job and
its real checkpoint for the GPU step on the next page.

## Next

A generated plan describes requirements. It is not compared with the content
of any PerfDB, and it does not prove that a runtime can produce them.
Continue with [the collection walkthrough](../kimi-k3-tp8/README.md), which builds the
SimOpus image and collects the plan on eight GPUs. Its
[dry run](../kimi-k3-tp8/README.md#dry-run-of-the-job) names the Collection of every
operation.

The job collects with SGLang 0.5.22 on MI350X or MI355X. Use the run it produces
for that GPU and framework release. Earlier Kimi-K3 measurements on SGLang
0.5.17 or 0.5.19 are different data sources. A run does
not answer a prediction for another GPU or framework release.
