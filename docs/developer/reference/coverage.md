# Dispatch and data inventory

Dispatch selects the execution path of an operation; the inventory lists the
runs of a PerfDB with their status, rows, models and software stack. Neither
measures model accuracy.

## Dispatch

The kernel sources and the dispatch rows are metadata of the PerfDB: the tables
`kernel_source`, `dispatch` and `dispatch_source`
([schema reference](schemas.md#operation-registry-and-dispatch-tables)). The
initialization data, `sdk/perfdb/schema/initial_data.sql`, is the one place they are
authored, every new PerfDB is filled from it, and a process reads those of the PerfDB
it works with
([PerfDB architecture](../architecture/perfdb.md#operation-registry-and-dispatch)).
`simopus.sdk.perfdb.dispatch` holds the lookups.

A `kernel_source` row is one value of the `kernel_source` field: its `kind` says
whether the name stands for an operator library, a framework module or the label of
a profiler component, and `env` is the environment that routes SGLang to it during
collection. A source without `env` cannot be selected by dispatch.

Each dispatch row identifies an operation and a quantization, and may name an
execution mode (`exec_mode`). It names no GPU and no framework version. Its
`collect_kernel_sources` are the kernel sources a CollectPlan task may name;
`default_kernel_source` selects the prediction path unless the caller overrides it.
An operation that has dispatch rows is dispatch-routed (`OpSpec.dispatch_routed`).

For one query, the entry with the queried execution mode answers, and otherwise the
entry without a mode. For example, FP4 `dsv41_dspark_segment_module` has one eager and
one CUDA-graph entry, and `gemm` has one entry per quantization that answers both
modes. Prediction looks entries up when the stack of the runs it reads is SGLang
(`PerfDB.stack["framework"]`); a framework module requires that.

A UMD static prediction call reuses its dispatch selections
(`prediction_dispatch_scope`): repeated queries with the same database, operation,
quantization and execution mode reuse their selected entry within that call, and
nested forwards share the selections. The next call resolves the entries again.
Standalone dispatch calls and collection look entries up without this reuse.

### What the database guarantees

No command checks the dispatch rows against the operation registry: the relations
are constraints of the tables, so a row that would break one cannot be stored.

| Rule | Kept by |
| --- | --- |
| A dispatch row names a registered operation, and its sources are listed kernel sources | Foreign keys |
| The default source is one of the sources the row sweeps, and a row sweeps at least one | Foreign key from `dispatch` to `dispatch_source`, checked at commit |
| One row per operation, quantization and execution mode | Unique index `ux_dispatch_identity` |
| `exec_mode` is `eager`, `cuda_graph` or absent | `CHECK` |
| A row selects only sources of the operation's kind that have an environment | Triggers on `dispatch_source`, `kernel_source`, `op` and `dispatch` |

The database does not know which quantizations a model needs. A
missing row for one of them is reported where it is needed: CollectPlan generation and
prediction raise `DispatchConfigError` naming the operation and the
quantization. A framework module (`kernel_source_kind = "framework_module"`) needs
its row unless it states why it has none (`op.dispatch_exempt_reason`): the plan of
such an operation names the kernel source of every shape. An operator-library
operation without any dispatch row is not routed and its tasks name no kernel source.

### See and change the rows

```python
import json
from simopus.sdk import describe_registry

print(json.dumps(describe_registry("/path/to/perfdb-dir/perfdb.sqlite"), indent=2, sort_keys=True))
```

`describe_registry` returns the kernel sources, the operations with their plan fields
and the dispatch rows of a PerfDB as plain data; the example reads the
[released PerfDB](api.md#perfdb-catalog-and-writing) (`perfdb.sqlite`, published with a
SimOpus release and not part of the checkout), kept in the PerfDB directory
`/path/to/perfdb-dir`. `perfdb.sqlite` is a binary file, so
compare this output of the two versions to review a change. A SQLite
client reads the same tables, for example
`sqlite3 -readonly /path/to/perfdb-dir/perfdb.sqlite "SELECT * FROM dispatch WHERE op = 'gemm'"`.

A row is added or changed in `initial_data.sql`, and in an existing PerfDB through
`simopus.sdk.perfdb.store`: `put_dispatch`, `delete_dispatch` and `put_kernel_source` (see
[change the registry](../architecture/perfdb.md#change-the-registry-or-the-dispatch-rows)).

## Inventory

`simopus.sdk.list_runs(perfdb_dir)` returns the runs of a PerfDB, oldest first by end
time (a running run by its start time), each with its status, GPU, start and end time,
operations, models, row count and software stack:

```python
from simopus.sdk import list_runs

for run in list_runs("<path of perfDB>"):
    print(run["run_id"], run["status"], run["gpu"], run["started_at"], run["rows"], run["models"])
```

The row count of a run covers every row class and includes rows that a later run
supersedes for a prediction that names both; calibration entries are not counted.
`running` and `failed` runs are listed and counted too; a prediction reads
`completed` runs only. `started_at` is the time a recipe
names the run by, to the minute (`perfdb.collected_at`). The inventory does not compare the data with a CollectPlan, and row
presence alone does not establish that the current serving stack produced a row.

Collection does not consult an inventory: `simopus collector --run` executes every run point
of its work into new runs, one for each model and one for the operations collected without a
model, whether or not the PerfDB
already holds the point. `simopus.sdk.supplied_operations` maps each operation to the
Collections that supply it.
Compare platforms only on matching work and runtime identities; a similar GPU does not justify
reusing its measurements.

See [PerfDB](../architecture/perfdb.md) for storage and lookup,
[collectors](../architecture/collector.md) for measurements, and
[validation](../validation.md#sources-and-retained-material) for model results.
