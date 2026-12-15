# Compare static workload scopes

**Level: Intermediate**

Use the same Kimi-K3 deployment to estimate one decode forward, prefill, a decode
sequence and a complete static request. This exercise uses the public SDK
directly. Complete [the first estimation](../first-prediction/README.md), then read
[the program](run.py).

```bash
python docs/examples/estimator/static-modes/run.py \
  --perfdb-dir "<path of perfDB>" --run-id <run_id>
```

Use the completed Kimi-K3 collections selected for the first estimation;
repeat `--run-id` for multiple runs. It opens those MI355X / SGLang runs in SILICON
mode, with the model revision, precision and TP8/EP1 placement of the first
estimation. `--perfdb-dir` selects the PerfDB directory; use `/perfdb` inside
the setup container. Static requests use eager prefill and CUDA Graph decode; the
single-forward call explicitly selects CUDA Graph decode too.

## Which computation does each call cover?

| Call | Workload | How to read it |
| --- | --- | --- |
| `estimate_decode_forward_ms` | B1 at fixed history 512 | One forward in milliseconds; no output-length argument |
| `run_static(..., mode="static_prefill")` | B1, input 512 | Prefill/first-token cost; subsequent decode is outside this scope |
| `run_static(..., mode="static_decode")` | B1, starting history 512, output 512 | 511 subsequent decode forwards; prefill is outside this scope |
| `run_static(..., mode="static_e2e")` | B1, input/output 512/512 | Prefill plus the 511 subsequent decode forwards |

Prefill produces the first output token in the static convention. The decode
sequence grows its history after each forward. Its average can therefore differ
from the single-forward result at history 512.

## Read the printed table

The program prints the single-forward latency, then one CSV row per static mode
with the columns `mode`, `ttft_ms`, `mean_tpot_ms`, `decode_forwards`,
`throughput_per_gpu` and `unit`.
`mean_tpot_ms` is the mean modeled cost per subsequent decode token, not a
request percentile. `n/a` marks a metric outside that call's scope: TTFT for
decode-only, and TPOT for prefill-only. The SDK itself returns zero for those
fields.

Output layout, with `<ms>` and `<rate>` standing for values from your PerfDB:

```text
One decode forward at history 512 (ms): <ms>
mode,ttft_ms,mean_tpot_ms,decode_forwards,throughput_per_gpu,unit
static_prefill,<ms>,n/a,0,<rate>,requests/s/GPU
static_decode,n/a,<ms>,511,<rate>,decode tokens/s/GPU
static_e2e,<ms>,<ms>,511,<rate>,decode tokens/s/GPU
```

Read the `unit` column before comparing throughput. The prefill-only summary
uses requests/s/GPU; decode-only and static E2E use decode tokens/s/GPU and exclude
the first token from the numerator. These different numerators should not be
plotted as the same quantity.

Edit the explicit `prefix_len` for a fixed-history study, or the
`StaticRuntimeConfig` fields for a static request. Use a
[recipe scan](../batch-and-length/README.md) when you want saved releases for many points.
The [API reference](../../../user/reference/api.md#static-and-pd-summaries)
defines the result fields and the OSL=1 convention.
