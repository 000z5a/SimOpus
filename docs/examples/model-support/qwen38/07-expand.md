# 7. Expand the workload and plot estimates


## Change one input first

Copy `inputs.yaml` to `$WORK/batch-scan.yaml` and change concurrency from `[2]`
to `[2, 4, 8, 16, 32, 64]`. Here that axis supplies an execution-batch approximation.
Keep TP1 and the single length pair. Changing batch can require new measured
shapes; always derive and collect the requirements before estimating them.

```bash
python docs/examples/model-support/qwen38/generate_plans.py \
  --config "$WORK/batch-scan.yaml" --model-config-dir "$WORK/models" \
  --out "$WORK/plans"
```

Start the patched Collector container with the same mount and device settings
as step 5. Inside it, collect both phase plans:

```bash
simopus collector --run --plan /work/plans/prefill-2048/plan.json --dry-run
simopus collector --run --plan /work/plans/prefill-2048/plan.json
simopus collector --run --plan /work/plans/decode/plan.json
exit
```

Each plan is a new run of your database; the runs of step 5 stay as they are.
The plans of the two new runs cover every batch of the scan, so the estimates
name those two runs. A point that several named runs hold is answered by the
run that ended last, so naming the runs of step 5 as well gives the same
estimates. Replace `3` and `4` with the ids the two collections printed. Then on CPU:

```bash
python docs/examples/model-support/qwen38/estimate_matrix.py \
  --config "$WORK/batch-scan.yaml" --work "$WORK" --run-id 3 --run-id 4
python docs/examples/model-support/qwen38/plot_estimates.py \
  --results "$WORK/estimates" --out "$WORK/plots"
```

You should get six result JSON files under `$WORK/estimates/aggregate-tp1/` and
`$WORK/plots/aggregate-tp1-isl2048-osl512.png`. The plot shows your estimated
interactivity versus per-GPU output throughput, with batch labels.

## Use the complete single-node input matrix

`docs/examples/model-support/qwen38/matrix.yaml` adds the other length pairs,
Aggregate TP2/4/8 and equal-TP PD TP1/2/4. It contains 168 configurations.
Read its axes before using it. Generate its requirements into a new plan folder:

```bash
python docs/examples/model-support/qwen38/generate_plans.py \
  --config docs/examples/model-support/qwen38/matrix.yaml \
  --model-config-dir "$WORK/models" --out "$WORK/matrix-plans"
```

The plans are prefill-2048, prefill-4096 and decode. Mount eight allocated MI355X
devices for its TP8 communication and collect all three plans into your local
database. Use one container to retain its native compile cache. The planner's
histories cover the longer decode sequences, not only their first step.
Restart the step 5 container with
`GPUS=0,1,2,3,4,5,6,7` (replace these with your allocated device indices).
Inside it:

```bash
for PHASE in prefill-2048 prefill-4096 decode; do
  simopus collector --run --plan "/work/matrix-plans/$PHASE/plan.json" --dry-run
  simopus collector --run --plan "/work/matrix-plans/$PHASE/plan.json"
done
exit
```

Resolve assessment blockers before collecting, as in step 5. The three plans are
three more runs. Return to the CPU environment and name them for estimation,
replacing `5`, `6` and `7` with the ids the collections printed:

```bash
python docs/examples/model-support/qwen38/estimate_matrix.py \
  --config docs/examples/model-support/qwen38/matrix.yaml --work "$WORK" \
  --run-id 5 --run-id 6 --run-id 7
python docs/examples/model-support/qwen38/plot_estimates.py \
  --results "$WORK/estimates" --out "$WORK/plots"
```

In a PD result, TP is the width **of each pool**: TP4 means four prefill plus
four decode GPUs. The denominator is eight deployed GPUs. Source collection
measures local modules and communication; it does not require a trained
eight-GPU serving deployment. No live PD server is started by the Built-in Estimator.

## Apply the method to another model

Return to the config/native comparison table in step 1. Reuse an existing family
when its computation and sharding agree. Extend UMD for omitted computation;
add an operation only when its native measurement boundary is missing, and a
table only when no existing row has the key columns of its measurement. Supply
a collection adapter for the model, then derive, collect and estimate from your own database.
Keep changes with their component owners. A missing measurement calls for
collection; an absent implementation calls for development. Neither calls for
a copied benchmark case or a fitted workload-specific multiplier.

Your deliverable is source/configuration plus repeatable commands. Keep generated
SQLite files, measurements, plots and logs local; the
[course scope](README.md#scope-and-limits) still applies.


[Previous: Make and read the first estimate](06-estimate.md) · [Course overview](README.md)
