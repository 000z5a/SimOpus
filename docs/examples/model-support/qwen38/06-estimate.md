# 6. Make and read the first estimate


Run on the Linux CPU host, in the adapted Python environment:

```bash
source .venv/bin/activate
python docs/examples/model-support/qwen38/estimate.py \
  --perfdb-dir "$WORK/perfdb" --run-id 1 --run-id 2 \
  --model-config "$WORK/models/Qwen--Qwen3.8-27B_config.json" \
  --mode aggregate --tp 1 --isl 2048 --osl 512 --batch 2 \
  --out "$WORK/first-estimate.json"
```

Each `--run-id` names one run the estimate reads: here the prefill run and the
decode run of step 5. Replace `1` and `2` with the ids the two collections printed as
`run_id=<id> collected_at=<minute>Z`.
[`simopus perfdb --list`](../../../user/reference/cli.md#perfdb---list) lists the
runs of your database:

```bash
simopus perfdb --list --perfdb-dir "$WORK/perfdb"
```

Open `estimate.py`. It opens the named runs with `open_runs`, builds the model
from the selected config and calls `SglangRocmBackend` with
`StaticRuntimeConfig`. For PD the same file uses `DisaggRuntimeConfig` and
`run_static_disagg`. These are public `simopus.sdk` inputs, not a case-ID launcher.

The result contains:

| Field | How to read it |
| --- | --- |
| `model`, `mode`, `tp`, `isl`, `osl`, `batch_approximation` | Confirm the request you made |
| `summary.runtime` | Actual Built-in Estimator inputs, including eager prefill and Graph decode |
| `summary.ttft_ms`, `summary.tpot_ms` | Estimated first-token and mean decode interval, in milliseconds. A PD summary has `ttft_merged_ms` instead of `ttft_ms`; `metrics.ttft_ms` holds the first-token time of both |
| `metrics.output_tokens_per_s_per_gpu` | Output throughput normalized by deployed GPU count |
| `metrics.interactivity` | 1000 divided by mean TPOT in milliseconds |
| `query_evidence` | Which model operations queried which stored shapes, sources and modes |

The example's explicit output-throughput fields count all OSL tokens; the SDK
summary preserves its existing post-first-token numerator. Compare fields only
after checking their definitions. A PD TTFT is a simplified serving estimate;
it does not model every queue or scheduling decision.

An `explicit state_slots` notice concerns an unspecified native state-pool
capacity; it is not a missing latency row. Storage budgeting is a separate API.

For missing cost data, read the requested operation, mode, TP and shape in the
error. An estimate reads only the runs it names: if a completed run holds that
point, add its `--run-id`. If the operation exists and no run holds the point,
expand the plan and collect that work. If the operation does not exist, return
to the implementation steps. For an unrecognized model, check
the selected config and family mapping. Do not substitute another model's rows.

You have completed the first loop when this command returns finite metrics
from your SQLite and you can follow a graph node to its measurement.


[Previous: Collect into your own SQLite](05-collect.md) · [Next: Expand the workload and plot estimates](07-expand.md)
