# Collection examples

Use these examples to connect model work to collected measurements. Planning runs
on CPU; the Kimi TP8 job requires eight allocated MI350X or MI355X GPUs.

| Task | Example | Result |
| --- | --- | --- |
| Derive model requirements | [Kimi CollectPlan](missing-data/README.md) | Model-derived operation shapes and required companions |
| Run a job | [Kimi-K3 TP8 collection](kimi-k3-tp8/README.md) | One completed collection run of eleven Collections, with the rows of ten of them and the calibration entries of `generic/calibration`, in a SQLite PerfDB you own |

For a first
collection on one GPU without a checkpoint, start with the
[collection guide](../../user/collector-guide.md#first-collection).

A prediction reads the rows of a run once the run is `completed` and the
prediction names it; see
[from collection to prediction](../../user/collector-guide.md#from-collection-to-prediction).
Add `--dry-run` to a collection command to assess it without collecting; the
dry run of the Kimi TP8 job still needs the `checkpoint` of its model entry,
mounted in the container. A dry run registers no run and stores no row, so
the PerfDB holds the same runs as before.

Use [the collection guide](../../user/collector-guide.md) for runtime setup,
repeated collection and failed runs, and the
[collect job reference](../../user/reference/collect-jobs.md) to write a
different job. Each example keeps its runnable inputs in its own directory,
beside its page.
