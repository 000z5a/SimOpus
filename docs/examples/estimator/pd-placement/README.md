# Estimate separate prefill and decode pools

**Level: Intermediate**

Compare two decode batch sizes with separate prefill and decode placement.
This example uses DeepSeek-R1 data because its PD deployment
includes the required transfer and runtime assumptions.

Use the CPU environment from [the first estimation](../first-prediction/README.md)
and a prepared PerfDB with compatible R1 measurements. The
[recipe](recipe.yaml) selects two points
from the maintained R1 MI355X / SGLang recipe.

| Input | Prefill pool | Decode pool |
| --- | --- | --- |
| TP / EP / PP | 4 / 2 / 1 | 4 / 2 / 1 |
| Workers | 1 | 1 |
| Batch size | 1 | 1, 4 |
| Request lengths | Input 512 | Output 512 |
| Execution | Eager | CUDA Graph |

Both pools use BF16 attention and FP8 KV. KV transfer uses
MORI. Set `perfdb.collected_at` to your completed DeepSeek-R1 collections on
MI355X with SGLang 0.5.17; the checked-in recipe records the reference
collection's start minute, `2026-10-20T04:35Z`.

## Run the two points

```bash
simopus estimator --run \
  --recipe docs/examples/estimator/pd-placement/recipe.yaml \
  --perfdb-dir "<path of perfDB>" --output results/examples/pd-placement
```

Expect two completed cases and two rows in the printed `summary.csv`.
The deployment allocates eight modeled GPUs in total (`required_gpu_count`):
four for each pool. EP describes sharding within a pool; it does not multiply
this count again.

The run warns that both cases used configuration substitutions. Read
`has_substitutions` and `substitutions` alongside the metrics. Both rows use
the nearest collected MLA head layout (`num_heads` 32 to 16), `fused_moe` rows
without a recorded execution mode and an eager GEMM row for a CUDA Graph query; the
batch-4 row also uses BF16 KV data for an FP8-KV query. The saved records show
which component used each replacement: the queries of the two phases and, for the
BF16 KV data of the batch-4 row, `backend_summary.ttft_fit.batch_costs`; see
[which configuration supplied the costs](../../../user/results.md#check-which-configuration-supplied-the-costs).

## Read both pools together

Compare TTFT, mean TPOT and throughput while decode batch changes. The result
rate-matches the capacities of the two pools. Increasing decode capacity can
move the limit to prefill; multiplying one pool's throughput by its batch size
does not describe the combined deployment.

The `ttft_ms` of these two rows is an empirical mean serving TTFT, not the prefill
and KV-transfer cost alone: the run this recipe reads holds
[fixed PD TTFT parameters](../../../user/reference/api.md#fixed-pd-ttft-parameters)
for DeepSeek-R1, and the Estimator evaluates them with the decode batch as the
number of concurrent requests. The file of each case under `prediction-results/`
records them in `backend_summary.ttft_fit`, beside `ttft_raw_ms`, the prefill and
KV-transfer cost. This static
model does not run request arrivals or a serving queue. Keep one worker per pool
for this exercise. More workers and different communication layouts need their
own supported placement and data.

For Python integration, pass a `DisaggRuntimeConfig` with the fields of this recipe
to `SglangRocmBackend.run_static_disagg`; the
[public API](../../../user/reference/api.md#runtime-configuration-and-results) lists
the fields.
