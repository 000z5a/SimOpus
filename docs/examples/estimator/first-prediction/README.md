# First Kimi-K3 estimation

**Level: Beginner**

Estimate one Kimi-K3 workload on CPU and find its latency and throughput results.
Complete [Built-in Estimator setup](../../../user/built-in-estimator-setup.md) first. Run in the container
of that setup, from the repository root, with your prepared PerfDB mounted.

## The workload

The [example recipe](recipe.yaml)
selects one point from the maintained Kimi recipe:

| Input | Value |
| --- | --- |
| Model | `moonshotai/Kimi-K3`, pinned revision |
| Modeled GPU / framework | MI355X / SGLang 0.5.19 |
| Measurements | Your compatible Kimi-K3 collections on MI355X, selected by their UTC start minutes in `perfdb.collected_at` |
| Placement | TP8, MoE TP8, EP1, PP1: tensor parallelism across eight GPUs, also for the mixture-of-experts layers; expert and pipeline parallelism 1 |
| Input / output length | 512 / 512 tokens |
| Batch size | 1 |
| Attention / KV cache number format | BF16 / FP8 |
| Prefill / decode execution | Eager / CUDA Graph, set separately as `prefill_exec_mode` and `decode_exec_mode` |
| Prefill chunk size | 16384 tokens |

Prefill processes the prompt and produces the first output token; decode
produces each later token. TP8 describes the modeled deployment; the computer
running this exercise needs no GPU or model weights.
[Concepts and terms](../../../user/concepts.md) defines each input.

## Run one point

Use a PerfDB with matching Kimi-K3 / MI355X / SGLang measurements: a data release
that contains the two collections the recipe names in `perfdb.collected_at`, or your
own. For your own, list its completed runs and set `perfdb.collected_at` to their
UTC start minutes; see [data selection](../../../user/built-in-estimator-setup.md#perfdb-directory).
Inside the setup container, `<path of perfDB>` is `/perfdb`.

```bash
simopus estimator --run --recipe docs/examples/estimator/first-prediction/recipe.yaml --perfdb-dir "<path of perfDB>" --output results/examples/first-prediction
```

Expect `Completed cases: 1`, `Prediction release` and the absolute
path to `summary.csv`. Lookup warnings depend on your data; see
[reading results](../../../user/results.md#check-which-configuration-supplied-the-costs)
to interpret them. Each successful run creates a new result directory
under the output root. `--perfdb-dir DIR` selects another PerfDB; it takes the directory that holds
`perfdb.sqlite`, not the file. A `Memory budget not checked` line is expected:
the storage check needs an explicit `state_slots` input for this model, which
the [memory-budget example](../memory-budget/README.md) supplies, and the estimate
continues.

## Read the result

Open the printed `summary.csv`. It has one data row.

| Field | Read it as |
| --- | --- |
| `ttft_ms` | Time to first token (TTFT): modeled prefill/first-token time, in milliseconds |
| `tpot_ms` | Time per output token (TPOT): mean modeled time per subsequent decode token, in milliseconds |
| `tokens_per_second_per_gpu` | Output throughput per allocated GPU |
| `has_substitutions`, `substitutions` | Whether recorded queries used a different measured configuration |

An output length of 512 tokens (OSL512) includes the first output token produced
by prefill and **511 subsequent decode forwards**. TPOT averages their modeled
costs; it is not P50 or P99. This is a model-forward estimate: the time of the
model's own computation. Request arrivals and serving queues belong to a
serving simulation; see
[comparison scope](../../../user/results.md#comparison-scope-and-accuracy).

Keep the whole result directory. Beside `summary.csv` it holds
`prediction-run-manifest.json`, which identifies the inputs and completion,
`prediction-results/` with the detailed costs and lookup evidence of each
case, and the saved recipe, expanded cases, input identities and points.
See [reading prediction results](../../../user/results.md#read-a-prediction-release)
for those files.

## Call the public SDK directly

Read [the complete Python example](run.py),
then run it from the repository root:

```bash
python docs/examples/estimator/first-prediction/run.py \
  --perfdb-dir "<path of perfDB>" --run-id <run_id>
```

Replace `<run_id>` with a completed matching run from your PerfDB; repeat
`--run-id` when the needed measurements span several runs. The program opens those collections with
`open_runs` in SILICON mode, which requires measured costs. It builds the
model with `build_umd_static_model` and passes the recipe's workload as a
`StaticRuntimeConfig` to `SglangRocmBackend.run_static`. It prints TTFT, mean
TPOT and output tokens/s/GPU, the same values as the CSV row, and saves
nothing. Use the recipe command when you need the saved CSV, manifest and
detailed costs.

To inspect the model work separately from its costs, use the explicit shape inputs:

```bash
simopus collector --list --model moonshotai/Kimi-K3 --view trace --batch 1 --isl 512 --prefix-len 512 --tp 8 --ep 1 --format md
```

This displays the operation trace of the Unified Model Description (UMD), the
shared description of the model's operations, without running kernels or
loading weights.

## Next

Continue with [read a Built-in Estimator result](../read-results/README.md): it follows this
row to its costs and the measurements behind them. For maintained recipes and
the Python API, see
[the Built-in Estimator guide](../../../user/built-in-estimator-guide.md).
