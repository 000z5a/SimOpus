# Change batch and input length

**Level: Intermediate**

Compare four Kimi-K3 workloads while keeping the model, placement and output
length fixed. Complete [Built-in Estimator setup](../../../user/built-in-estimator-setup.md) and the
[first estimation](../first-prediction/README.md). Run from the repository root.

The [recipe](recipe.yaml)
keeps the deployment of the first estimation (MI355X / SGLang, TP8/EP1,
BF16 attention, FP8 KV) and varies batch size and input length:

| Input | Values |
| --- | --- |
| `batch_size` | 1, 4 |
| `isl` | 512, 1024 |
| `osl` | 512 |
| `chunked_prefill_size` | 16384 |

## Run the four cases

```bash
simopus estimator --run \
  --recipe docs/examples/estimator/batch-and-length/recipe.yaml \
  --perfdb-dir "<path of perfDB>" --output results/examples/batch-and-length
```

The recipe names the same two collections as the first estimation. Open the
printed `summary.csv`: it has four data rows, one for each batch/length pair.

## Compare one change at a time

At a fixed input length, compare batch 1 with batch 4. At a fixed batch,
compare input 512 with input 1024. Read `ttft_ms`, `tpot_ms` and
`tokens_per_second_per_gpu` together; a throughput increase does not imply a
latency decrease.

Also read `has_substitutions` and `substitutions`; their values depend on the
measurements in your selected runs. When a row records a substitution, see
[which configuration supplied the costs](../../../user/results.md#check-which-configuration-supplied-the-costs).

To change the scan, edit `scenarios` for lengths and
`search_space.static.batch_size` for batches. The other lists define placement
and execution settings. Keep them unchanged until you have matching data for a
different configuration. A missing measurement is a useful limit to inspect,
not a zero cost.

Batch is an aggregated static workload input. Client arrivals, queueing and
server admission belong to a serving simulation; see the
[SGLang Simulator guide](../../../user/sglang-simulator-guide.md).

## Next

Continue with the [Built-in Estimator Pareto plot](../pareto-scan/README.md), which scans seven
batch sizes and plots their throughput trade-off. For the difference between
one forward and a whole decode sequence, see
[static workload scopes](../static-modes/README.md).
