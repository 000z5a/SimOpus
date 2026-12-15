# Add a model: Qwen3.8-27B BF16

**Advanced · develop an integration, collect costs, make local estimates.**

This course shows the code and configuration needed to add one checkpoint to
the Built-in Estimator. You inspect the native model, decide which components
can be reused, apply or write the missing implementation, and collect into your
own SQLite. You finish with local results and an estimate-only trade-off plot.

The starting SDK does not include this checkpoint's adaptation.
The [source patches](patches/README.md)
hold the reference implementation. Each development chapter explains the edit
and links its complete patch; you can write the changes yourself or apply the
reference.

| Step | What you produce |
| --- | --- |
| [1. Prepare and inspect](01-target.md) | Linux environment, pinned config, reuse/development decisions |
| [2. Describe the computation](02-model.md) | Dense hybrid UMD and a readable model description |
| [3. Connect the costs](03-costs.md) | Operation definitions, queries and storage for the missing modules |
| [4. Implement collection and state](04-collector.md) | Native Collections, resource arithmetic and PD state description |
| [5. Collect into an empty database](05-collect.md) | Generated plans and measured costs in your SQLite |
| [6. Make the first estimate](06-estimate.md) | One result whose inputs and component costs you can explain |
| [7. Change and expand the workload](07-expand.md) | Batch/length/TP/PD results and local plots |

## Start small

The first exercise is **MI355X / SGLang 0.5.22, BF16, Aggregate TP1,
ISL2048, OSL512, batch2**, with eager prefill and CUDA Graph decode. Its
module collection needs one allocated GPU. Configuration work and estimates run
on CPU; no trained weights are downloaded.

The expansion covers Aggregate TP1/2/4/8 and equal-TP PD pools at TP1/2/4;
ISL2048/4096, OSL512/1024 and batch2/4/8/16/32/64. EP, PP and DP stay at one.
Two PD TP8 pools exceed the eight-GPU single-node scope. Batch is an execution
approximation, not an observed serving-scheduler batch.

Start at [step 1](01-target.md); keep generated data under `results/qwen38/`.

The files of the course are beside this page:

| File | Role |
| --- | --- |
| [`patches/`](patches/README.md) | Ordered source changes; inspect them before applying |
| [`inputs.yaml`](inputs.yaml) | First exercise: Aggregate TP1, ISL2048, OSL512, batch2 |
| [`matrix.yaml`](matrix.yaml) | Optional single-node Aggregate/PD and batch/length expansion |
| [`prepare_model.py`](prepare_model.py) | Fetch the pinned config; `--describe` exercises the implemented graph |
| [`register_operations.py`](register_operations.py) | Store the five operations and their dispatch rows in your own PerfDB |
| [`generate_plans.py`](generate_plans.py) | Read the selected YAML and derive the complete plan of each phase |
| [`estimate.py`](estimate.py) | One visible public-SDK call with explicit runtime arguments |
| [`estimate_matrix.py`](estimate_matrix.py) | Repeat that call over the selected YAML |
| [`plot_estimates.py`](plot_estimates.py) | Plot local estimates, without real-run data |

## Scope and limits

This is local development, not Official support.
The course teaches execution and interpretation, without an accuracy target or
real-run comparison. Measured costs and final numbers vary with the hardware
and runtime. A working local estimate does not establish serving-system accuracy.
