# 5. Collect into your own SQLite


## Generate the first plans on CPU

```bash
python docs/examples/model-support/qwen38/generate_plans.py \
  --config docs/examples/model-support/qwen38/inputs.yaml \
  --model-config-dir "$WORK/models" --out "$WORK/plans"
```

Inspect `$WORK/plans/prefill-2048/collect_plan_summary.md` and the decode
summary. Beside each is `plan.json`, the
[complete plan](../../../user/reference/collect-jobs.md#complete-plan) of the
phase for MI355X and SGLang 0.5.22, which holds the generated CollectPlan. The first input
contains only TP1, batch 2, ISL2048/OSL512; no eight-rank collective is required.
The decode history measurements bracket the sequence, so lookup can interpolate
within covered history lengths. These plans come from the UMD, not a separate
hand-authored list of model operators.

A dry run of each plan shows the Collections it reaches. It registers no
run and stores no row, and it reads the database of
[step 3](03-costs.md#create-your-database-and-register-the-operations), which
`SIMOPUS_PERFDB_DIR` names:

```bash
for PHASE in prefill-2048 decode; do
  simopus collector --run --plan "$WORK/plans/$PHASE/plan.json" --dry-run
done
```

Each report lists five Collections with their run points: four module or GEMM
Collections and `generic/calibration`. A collection of the plan stores their rows
in one run of the model. On this host the assessment is `blocked` and the command exits 1,
because it sees no collection runtime and no GPU; the next section repeats the
dry run in the container.
The database holds metadata only until the collection below supplies its measurements.

## Build and run the standard Collector

Build the SimOpus image from your patched checkout.

```bash
docker build -f docker/Dockerfile -t simopus-qwen38-collector \
  --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .
GPUS=0  # Replace with the allocated idle MI355X index.
docker run --rm -it --name simopus-qwen38-collect \
  --device /dev/kfd --device /dev/dri --shm-size 16g \
  --cpus 32 --memory 256g --memory-swap 256g \
  -e HIP_VISIBLE_DEVICES="$GPUS" -e SIMOPUS_PERFDB_DIR=/work/perfdb \
  -e SGLANG_USE_AITER=1 -e MAX_JOBS=8 \
  -v "$WORK":/work --workdir /work simopus-qwen38-collector bash
```

The displayed CPU/RAM limits are the container budget for this procedure, not
the Built-in Estimator's requirements. Reserve them or adjust to your allocation.
Inside the container:

```bash
simopus collector --run --plan /work/plans/prefill-2048/plan.json --dry-run
simopus collector --run --plan /work/plans/prefill-2048/plan.json
simopus collector --run --plan /work/plans/decode/plan.json
exit
```

The dry run exits 1 for a known blocker; resolve it before collecting. Exit 2
means some allocations are unknown; inspect those terms rather than assuming
zero memory. A collection makes the same assessment before it registers its run.

Each plan is one run of your database. Its JSON result should list one run of
the model with the status `completed`, its five Collections and its rows, and
the command prints the run on stderr when it completes:

```text
run_id=1 collected_at=2026-11-27T09:14Z
```

Note the `run_id` of both plans: the estimate of [step 6](06-estimate.md) names
the runs it reads. A Collection that fails stops the command and the run ends
`failed`. Read what the failed worker wrote, which precedes the error and is
stored in `stderr` of the run the message names, before proceeding; a failed
run supplies no usable costs.

The PerfDB persists in `$WORK/perfdb/` after the container exits. Confirm its GPU
contexts have gone. Return to the host CPU environment; if Docker created
root-owned output, restore ownership for this owned results directory as
described in the [SimOpus image guide](../../../../docker/README.md#run-a-collection).


[Previous: Implement collection and model state](04-collector.md) · [Next: Make and read the first estimate](06-estimate.md)
