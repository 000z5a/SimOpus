# Handle unsupported inputs

**Level: Intermediate**

A missing model input, an invalid parallel layout and a missing measurement
need different fixes. After [the first estimation](../first-prediction/README.md), run:

```bash
python docs/examples/estimator/unsupported-inputs/run.py \
  --perfdb-dir "<path of perfDB>" --run-id <run_id>
```

The [program](run.py) makes
three explicit public-SDK calls and prints their expected errors. It finishes
normally after demonstrating those failures; it has not produced a prediction.
Give it the PerfDB directory and the runs of the first estimation.

| Input | Actual failure | Next action |
| --- | --- | --- |
| `tutorial/unregistered-model` | `FileNotFoundError`: its local model configuration is absent | Supply a real configuration and use an implemented family; see [UMD design](../../../developer/architecture/umd.md) |
| Kimi TP5 | `NonIntegralShapeError`: 96 attention heads cannot be divided evenly across five ranks | Choose a layout consistent with model geometry and available costs |
| Run id 0 | `FileNotFoundError`: the PerfDB has no completed collection run of that id | Name runs the PerfDB holds (`simopus perfdb --list` lists them), or collect a supported missing configuration |

The unknown ID is local: the call does not download a checkpoint. A local
configuration alone adds no family implementation or support claim.

TP5 fails on geometry. A TP value that divides the head count, such as TP3,
is not invalid; it still needs matching data and execution support.

A run the PerfDB does not hold is an error: no other run is read in its place.
Collection can add measurements for an implemented layout; it cannot make an
unimplemented architecture or invalid sharding valid. Use
[the support matrix](../../../user/built-in-estimator-support.md)
for maintained configurations.
