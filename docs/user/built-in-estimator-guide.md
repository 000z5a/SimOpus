# Use the Built-in Estimator

Use the Built-in Estimator to compare model-forward costs on CPU before trying a
deployment on GPUs.
Complete [installation](built-in-estimator-setup.md) first. Use Bash in the
container of that setup, from the repository root, with your PerfDB mounted.
No GPU or model weights are needed.

| You want to | Start here |
| --- | --- |
| Run a recipe from the command line | [Use the CLI](#use-the-cli) |
| Call prediction from your code | [Use the Python API](#use-the-python-api) |
| Select another maintained configuration | [Choose a workload](#choose-a-workload) |
| Compare placements or estimate memory | [Further tasks](#further-tasks) |
| Resolve a failure | [Troubleshooting](troubleshooting.md#built-in-estimator) |

## Use the CLI

A recipe is a YAML or JSON file that names the model, the modeled deployment and the
workloads to estimate. `simopus estimator --run` expands the recipe into cases,
where each case is one workload and runtime configuration, estimates them,
writes a new result directory under `--output` and prints its path:

```bash
simopus estimator --run --recipe <recipe.yaml> --perfdb-dir "<path of perfDB>" --output results/<name>
```

The PerfDB directory must hold the collection runs the recipe names in
`perfdb.collected_at`.

Learn the commands with four Kimi-K3 exercises. Follow them in order:

| Step | Exercise | What you do |
| --- | --- | --- |
| 1 | [First Kimi-K3 estimation](../examples/estimator/first-prediction/README.md) | Run one case and find TTFT, mean TPOT and throughput in `summary.csv` |
| 2 | [Read a Built-in Estimator result](../examples/estimator/read-results/README.md) | Follow that row to its costs and the measurements behind them |
| 3 | [Change batch and input length](../examples/estimator/batch-and-length/README.md) | Run a recipe that varies two fields and compare four cases |
| 4 | [Built-in Estimator Pareto plot](../examples/estimator/pareto-scan/README.md) | Scan seven batch sizes and plot the throughput trade-off |

The [results guide](results.md) explains the output files and comparison
rules; [PerfDB directory](built-in-estimator-setup.md#perfdb-directory) lists where SimOpus looks
for the PerfDB.

To try another supported point, copy the recipe to your working directory and
edit its visible fields. Changing GPU, model, framework release, precision or
placement also needs compatible data, which the recipe names in
`perfdb.collected_at`; changing `platform.gpu_count` alone
does not supply it. The [CLI reference](reference/cli.md#recipe-prediction)
owns data-source, output, case-selection and identity options.

## Use the Python API

Import application interfaces from `simopus.sdk`. These calls use the same
Kimi model and measured data as the first estimation. The
[complete program](../examples/estimator/first-prediction/run.py) shows all
inputs for static E2E estimation.

### Predict a decode step

One decode step is one forward at a fixed history length, `prefix_len`. It
returns a float in milliseconds. Replace the illustrative run IDs `82` and `101`
with completed Kimi-K3 collections on MI355X / SGLang in your database;
`simopus perfdb --list --perfdb-dir "<path of perfDB>"` lists them:

```python
from simopus.sdk import DatabaseMode, build_umd_static_model, open_runs

database = open_runs(
    [82, 101], perfdb_dir="<path of perfDB>", database_mode=DatabaseMode.SILICON
)
model = build_umd_static_model(
    database, "moonshotai/Kimi-K3",
    revision="a590ce090cb049c93a33dfe8c208ec652aa20503",
)
latency_ms = model.estimate_decode_forward_ms(
    batch_size=1, prefix_len=512, tp_size=8, pp_size=1,
    attention_dp_size=1, moe_tp_size=8, moe_ep_size=1,
    attn_dtype="bfloat16", kv_cache_dtype="fp8",
    exec_mode="cuda_graph", moe_distribution="auto",
)
print("Decode forward (ms):", latency_ms)
```

`perfdb_dir` names the directory that holds
`perfdb.sqlite`. This forward
call has no output length and does not average a decode sequence.

### Predict a decode sequence

A static decode sequence grows the history across its forwards. Reuse
`database` and `model` from the preceding example:

```python
from simopus.sdk import SglangRocmBackend, StaticRuntimeConfig

runtime = StaticRuntimeConfig(
    isl=512, osl=512, batch_size=1, tp_size=8, pp_size=1,
    attention_dp_size=1, moe_tp_size=8, moe_ep_size=1,
    attn_dtype="bfloat16", kv_cache_dtype="fp8",
    prefill_exec_mode="eager", decode_exec_mode="cuda_graph",
    moe_distribution="auto", chunked_prefill_size=16384,
)
summary = SglangRocmBackend(database).run_static(
    model, mode="static_decode", runtime=runtime
)
print("Decode forwards:", summary.decode_tokens)
print("Mean TPOT (ms):", summary.tpot_ms)
print("Output tokens/s/GPU:", summary.tokens_per_s_per_gpu)
```

Prefill produces the first output token in this convention. `osl=512` therefore
models **511 decode forwards**; `tpot_ms` averages their costs. `static_decode`
excludes prefill, `static_prefill` predicts prefill, and `static_e2e` includes both.
With `osl=1`, there is no subsequent decode interval; use the single-forward
API for one fixed-history cost. The [API reference](reference/api.md#runtime-configuration-and-results)
owns the complete fields and result conventions.

### Select phase execution modes

Both static and PD estimation default to eager prefill and CUDA-graph decode.
Set `prefill_exec_mode` and `decode_exec_mode` independently in SDK
runtime records. Recipe search spaces use lists, for example:

```yaml
prefill_exec_mode: [eager]
decode_exec_mode: [cuda_graph]
```

Choose eager decode explicitly when that is the supported realization. Each
mode reads the measurements of that mode. When they are missing, the request
fails or `summary.csv` reports the measurements used instead in
`substitutions`; the [API reference](reference/api.md#phase-execution-modes)
lists these rules.

## Further tasks

### Export AIPerf-compatible summaries

Export an existing release to a new directory:

```bash
simopus estimator --export-aiperf --result results/predictions/<run> --out results/aiperf-<run>
```

The [export example](../examples/estimator/export-results/README.md) explains the
summary fields; the [CLI reference](reference/cli.md#recipe-prediction) owns
the output options.

### Separate prefill and decode

Use `DisaggRuntimeConfig` with `SglangRocmBackend.run_static_disagg`. It models
independent placement and batch sizes for the two pools, and rate-matches their
capacities. Start with the maintained
[DeepSeek-R1 placement example](../examples/estimator/pd-placement/README.md).

When a run the prediction reads has fixed PD TTFT parameters for the model,
the reported mean TTFT and the E2E metrics derived from it
use them in an empirical serving estimate; phase costs, capacity throughput
and TPOT are unchanged. The
[fixed-parameter API](reference/api.md#fixed-pd-ttft-parameters) owns the
formula, storage, lookup and the scope of its reference comparisons.

### Estimate model storage and KV budgets (experimental)

`simopus estimator --run` and the SDK backend's `run_static` / `run_static_disagg`
warn when supported resident storage or declared KV demand exceeds
nominal HBM in the target hardware spec, and continue the estimate. PD warnings
name the prefill or decode pool. The warning is a storage lower bound with no
runtime reserve. Unsupported
layouts and missing capacity or state inputs are reported as **not checked**.

`build_model_resources` and `estimate_memory_budget` estimate declared decoder
storage and cache capacity from model configuration. They need no PerfDB, GPU
or weights. Supply device capacity and runtime allowances explicitly.
Use the [resource-budget API](reference/api.md#model-storage-and-kv-budgets)
or the [memory-budget example](../examples/estimator/memory-budget/README.md).

### Explore other inputs

| Change | Example |
| --- | --- |
| One forward, prefill or a complete static workload | [Static scopes](../examples/estimator/static-modes/README.md) |
| Cached context and prefill chunks | [Prefix reuse and chunking](../examples/estimator/prefix-and-chunking/README.md) |
| Measured, theoretical and hybrid costs | [Database modes and fallback diagnostics](reference/api.md#database-modes-and-fallback-diagnostics) |

## Choose a workload

Choose a model, GPU, framework release and placement from the
[support matrix](built-in-estimator-support.md). It owns the
maintained recipe catalog and its validation scope.

Use a configuration when its full model ID, GPU, SGLang version, topology and
execution profile match measured data. To list the collection runs of a PerfDB
with their status, GPU, start time, framework build and models:

```bash
simopus perfdb --list --perfdb-dir "<path of perfDB>"
```

A recipe names the collections it reads by the minute of that start time, in
`perfdb.collected_at`; the Python API opens runs by `run_id`.

The maintained recipes live in `docs/examples/estimator/support-recipes/`; the
[recipe directory](../examples/estimator/support-recipes/README.md)
explains the `official-support-` filename fields. Each row
of the support matrix links its recipe; pass that file to
`simopus estimator --run --recipe`, as shown for
[one maintained row](built-in-estimator-support.md#run-a-maintained-recipe).

Keep generated outputs under `results/`, which Git ignores.
For request scheduling, cache evolution and AgentX, use the
[SGLang Simulator guide](sglang-simulator-guide.md).

## Scope and limits

The Built-in Estimator answers how a model, placement, batch and lengths change
model-forward latency and throughput. Each limit has one owner:

| Limit | Where it is explained |
| --- | --- |
| Estimates and exported summaries are model-forward costs, except the mean TTFT of a PD case ([separate prefill and decode](#separate-prefill-and-decode)). They hold no scheduler or observed latency percentiles; PD rate-matches two pools without running a scheduler | [Comparison scope and accuracy](results.md#comparison-scope-and-accuracy) |
| A configuration needs matching measured data; a model registration does not provide it | [Registration, data and support](README.md#select-a-supported-configuration) |
| A lookup can use measurements of another configuration, or answer a size outside the measured range; `summary.csv` reports them in `substitutions` and as `extrapolated` in `resolutions` | [Which configuration supplied the costs](results.md#check-which-configuration-supplied-the-costs) |
| Storage and KV results are budgets under declared assumptions, not measured allocation or an OOM guarantee | [Model storage and KV budgets](reference/api.md#model-storage-and-kv-budgets) |
