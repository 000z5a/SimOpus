# 3. Connect operations to costs and storage


## Describe what one measurement means

Open [patch 2](patches/0002-operation-costs.patch)
and [`register_operations.py`](register_operations.py).
Together they connect five operations: GDN prefill/decode, gated-GQA prefill/decode and
the dense FFN module. They measure complete one-rank modules at the local TP geometry.

| File under `src/simopus/` | What the patch adds |
| --- | --- |
| `sdk/estimator/models/umd/op_factory.py` | Construct the cost query for each graph node |
| `sdk/estimator/operations/compute/native_module.py` | Exact identity selection and bounded interpolation |
| `sdk/perfdb/schema/rows.py` and `__init__.py` | Two row declarations with their exports, and one more Collection of the existing `FfnBlock` row |
| `sdk/perfdb/schema/types.py` and generated `schema.sql` | Independent tutorial schema for newly initialized SQLite files |

The patch holds code only. What an operation is called at each layer, which fields
identify one measured point and which implementation is selected are not code: they are
rows of the PerfDB, in its operation registry and dispatch tables. The program
registers the five operations in a PerfDB of your own:

| In `register_operations.py` | What it stores |
| --- | --- |
| `hybrid_attention(kind, phase)`, `operations()` | Operation identity, plan fields, row name and row filter of each operation, as `OpSpec` objects |
| `register(perfdb_dir)` | Each operation (`put_operation`) and its native source selection in each execution mode (`put_dispatch`) |

The identity includes model, TP, phase/execution mode, batch and input/history
length where applicable. Prefill eager and decode Graph must not silently share
timings. Geometry is read from the model configuration rather than repeated in each row.
An unknown shape outside the measured bounds remains missing data.

## Reuse a table before you add one

A new operation needs a table only when no existing row can hold its measurements. The
[naming rules](../../../developer/architecture/perfdb.md#names-of-tables-and-columns) store a measured point that has the
key columns of an existing row as that row: its operation names the row, and a filter of
the operation selects its rows. So compare the key of your measurement with the rows of
`sdk/perfdb/schema/rows.py` before you declare a row class.

The dense MLP is the typical case. One measured call is identified by what realized
it, the weight quantization, the execution mode, `hidden_size`, `intermediate_size`,
`tp_size` and `num_tokens`. These are the key columns of the shipped `ffn_block` row,
so the block gets no table. `operations()` in the program registers it over that row
(shown without its comment):

```python
OpSpec(
    "ffn_module",
    graph_op="ffn_module",
    plan_op="ffn_module",
    collected=True,
    row_name="ffn_block",
    row_filter=(("kernel_source", "sglang"),),
    plan_fields=(
        PlanField("num_tokens", "int"),
        PlanField("hidden_size", "int"),
        PlanField("intermediate_size", "int"),
        PlanField("tp_size", "int"),
        PlanField("quant", "str"),
        PlanField("exec_mode", "str"),
    ),
    token_fields=("num_tokens",),
    dispatch_quant=QUANT,
    plan_exec_modes=EXEC_MODES,
    kernel_source_kind="framework_module",
)
```

`row_name` makes its rows `FfnBlock` rows. `row_filter` gives each of them
`kernel_source = "sglang"`, the native SGLang module, and selects exactly those rows
when the operation is predicted. The shipped `ffn_block` operation stores the rows of
the operator libraries in the same table, and an operation reads the rows of kernel
sources of its own kind (`kernel_source_kind`), so neither reads the rows of the other.
The patch changes one line for it: `FfnBlock.__collections__` in `rows.py` also names
`qwen3.8-27b/ffn_module`, the second Collection that produces the row.

The two attention modules are the other case. A GDN or gated-GQA row is a whole module
of the model, keyed by `model_path`, `exec_mode`, `tp_size`, `phase`, `batch_size`,
`prefix_len` and `extend_len`. No existing row has these key columns, so each module
type gets a row class and a table: `gdn_module` and `gated_gqa_module`.

## Follow one operation end to end

Use GDN decode as the worked example of an operation with a table of its own. In
`rows.py`, the row declaration of the GDN module, without the docstring, is:

```python
class GdnModule(CollectionRow):
    __row__ = "gdn_module"
    __collections__ = (
        "qwen3.8-27b/gdn_prefill_module",
        "qwen3.8-27b/gdn_decode_module",
    )

    model_path: Mapped[str] = model()
    exec_mode: Mapped[str] = key(_EXEC_MODE)
    tp_size: Mapped[int] = key("tensor-parallel size the rank belongs to")
    phase: Mapped[str] = key(_PHASE)
    batch_size: Mapped[int] = key()
    prefix_len: Mapped[int] = key(_PREFIX_LEN + "; 0 in a prefill row")
    extend_len: Mapped[int] = key(_EXTEND_LEN)
    latency_ms: Mapped[float] = value()
```

The patch supplies the imports and exports too. `model()` links the run to its
model; the key fields distinguish measured executions, and `latency_ms` is
the stored value. A prefill forward and a decode forward of the module are rows of
this one class, told apart by `phase`: a forward adds `extend_len` tokens to a request
that has `prefix_len` tokens cached, and a decode row has `extend_len = 1`. It is not
an attention-core row: its time includes input/output projections, convolution,
recurrence and gating.

Connect that row to the graph operation in this order:

1. `hybrid_attention("gdn", "decode")` in the program declares
   `gdn_decode_module`, its required plan fields, `row_name="gdn_module"` and the
   `row_filter` that selects its rows: `phase = "decode"` and `extend_len = 1`.
2. The UMD factory constructs `NativeModule` for that name. Its query filters the
   row's model, execution mode and TP before looking up batch/history coordinates.
3. A dispatch row selects the implementation. For Graph decode the program stores:

```python
put_dispatch(op="gdn_decode_module", quant="bfloat16",
             exec_mode="cuda_graph", collect_kernel_sources=["sglang"])
```

The first source a row sweeps is the one a prediction reads by default. The database
refuses a row that names an operation it does not hold, a source of another kind than
the operation, or a second row of the same operation, quantization and execution mode.

A dispatch row names no GPU and no framework build: the run of a collection records
the GPU and the build it measured. The remaining four operations follow
the same connections. A prefill operation reads the rows of `phase = "prefill"`,
where `prefix_len` is 0, and its plan field is `extend_len`; full attention also
derives KV heads from the model; the dense FFN module is keyed by the token count
`num_tokens` and the MLP dimensions. Read those differences in the patch and the program
rather than copying GDN's keys to every operation.

The writer is reused. A collection adapter reduction constructs a declared row with:

```python
collected.row(point.op, point.inputs, latency_ms=measured_ms)
```

`OpSpec.row_name` selects the row class, and `OpSpec.row_filter` supplies the columns
it fixes. PerfDB supplies insertion, completed-run selection and database
relationships. Add no model-specific SQL writer.

```bash
git apply docs/examples/model-support/qwen38/patches/0002-operation-costs.patch
python -m pip install --no-deps .
PYTHONPATH=src python -m simopus.sdk.perfdb.schema.ddl
```

`git apply` warns about trailing whitespace in the generated `schema.sql`; the
patch still applies. The last command writes `schema.sql` again from the row
declarations of the checkout; after the reference patch it changes nothing.
Reinstall after editing SDK source.

Review `git diff --stat` and the added row declarations in your checkout.
The patch raises the schema version for your **new local
database**. The patched code therefore refuses to open a PerfDB that keeps the
schema version of the unpatched package; do not migrate one.
`--init` below fills your database from the initialization data of the patched
package.

## Create your database and register the operations

The patched package needs a PerfDB file of its own. `simopus perfdb --init` writes
one. With `--force` it replaces the PerfDB of the directory it is given and
destroys the data in it, so never run it on a production PerfDB or on a PerfDB
that holds performance data. Use it here, without `--force`, only for the new
directory of this exercise;
[`perfdb --init`](../../../user/reference/cli.md#perfdb---init) describes the operation.

```bash
simopus perfdb --init --perfdb-dir "$WORK/perfdb"
python docs/examples/model-support/qwen38/register_operations.py --perfdb-dir "$WORK/perfdb"
export SIMOPUS_PERFDB_DIR="$WORK/perfdb"
sqlite3 -readonly "$WORK/perfdb/perfdb.sqlite" \
  "SELECT op, quant, exec_mode, default_kernel_source FROM dispatch WHERE op = 'gdn_decode_module'"
```

`--init` writes the schema of the patched package and its initialization data; the
program adds the five operations and their ten dispatch rows, and the query prints
the two rows of one of them. From here on planning, collection and estimation read operations and
dispatch from this database, which `SIMOPUS_PERFDB_DIR` names: export it again in a new
shell. The package itself knows none of the five operations.
A new database holds the initialization data only, without the five
operations.
Collection is still missing until step 4 supplies the collection adapter.


[Previous: Describe the computation](02-model.md) · [Next: Implement collection and model state](04-collector.md)
