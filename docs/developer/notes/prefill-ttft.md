# Prefill cost and serving TTFT

Model prefill latency measures a forward. Serving time to first token can also
include queueing, cache admission, transfer, scheduling and first-token work.
A static forward estimate does not execute a request scheduler. Use the
[metric reference](../reference/simulation-metrics.md) before comparing them.

## Disaggregated estimates

The PD summary retains the configured phase costs in `prefill_compute_ms`,
`kv_transfer_ms` and `ttft_raw_ms`. Its `ttft_merged_ms` is the reported mean
TTFT. The selected path depends on whether a run the prediction reads has
fixed parameters for the model.

### With fixed parameters

[`disagg/ttft.py`](../../../src/simopus/sdk/estimator/disagg/ttft.py) applies
the supplied `offset_ms`, `scale_ms` and `exponent`:

```text
mean_ttft_ms = K + offset_ms + scale_ms * (A / 100 ms) ** exponent
```

`A` is the request-weighted mean prefill completion cost; `K` is the
corresponding mean KV-transfer contribution. The approximation distributes
`decode_batch_size * decode_num_workers` requests evenly across prefill
workers. Each worker processes full-prompt batches within
`max(1, chunked_prefill_size // isl)`, followed by a final partial batch.
Requests in later batches include the preceding batches' completion costs.
A prompt larger than the budget still uses its full-prompt cost.

This is an empirical serving approximation, not a trace of native batching,
request arrivals or token-level chunk scheduling. It does not set a prefill
request limit on the real framework. Every configuration that reads the
parameter set of a model and run uses the same constants; batch, precision
and TP/EP do not select different sets. Lookup asks the runs the prediction
reads, the run that ended last first.

The fit replaces the reported mean TTFT; the multiplier and queue term of the
[formula without parameters](#without-matching-parameters) are not stacked on top. Derived E2E metrics use the resulting TTFT.
Phase costs, capacity throughput, TPOT, static estimates and low-level Forward
calls keep their existing calculations. `ttft_fit` records the parameters,
weighted costs, assumed worker allocation and any approximate cost lookups.
PerfDB stores the supplied constants as `pd_ttft` calibration entries and does
not calculate them; the SDK provides no coefficient calculation program or
command. The [PerfDB contract](../architecture/perfdb.md#fixed-pd-serving-ttft-parameters)
owns storage and lookup.

The workloads that supplied the parameters may also serve as references.
Report such comparisons as same-sample agreement, not independent validation
or evidence of transfer; see the
[accuracy and generalization rules](../design-rules.md#accuracy-changes-and-generalization).

### Without matching parameters

Without a matching record, the summary uses the formula in
[`disagg/summary.py`](../../../src/simopus/sdk/estimator/disagg/summary.py):

```text
ttft_raw_ms = prefill_compute_ms + kv_transfer_ms
ttft_merged_ms = ttft_raw_ms * disagg_ttft_merge_factor
ttft_merged_ms += queue_slope_ms * max(0, decode_batch_size / prefill_num_workers - 1)
```

The queue term is applied only for a positive selected slope. If both the
framework coefficient `disagg_ttft_prefill_queue_kappa` and marginal prefill
cost are positive, their product supplies the slope. Otherwise the explicit
`disagg_ttft_prefill_queue_ms` setting is used. Worker count describes prefill
instances, not tensor-parallel ranks.

These are declared model assumptions. Reusing a coefficient across models
requires validation in the intended runtime and domain; the formula alone
does not establish that accuracy. Configuration lives in
[`runtime_config.py`](../../../src/simopus/sdk/estimator/disagg/runtime_config.py).

The separate backend operation `run_transient_disagg_ttft` estimates a
median-request timeline from phase costs. It does not apply the fixed mean-TTFT
formula; mean and median results are different comparison scopes.

## Forward work and request history

A whole prompt is not necessarily one forward. Prefix reuse, chunking and
mixed batches change the actual new-token and resident-KV vectors. Price each
observed forward using those coordinates; see
[prefix reuse and chunked forwards](../architecture/prefix-chunk-forward.md).

For request-level behavior, use the selected Simulator workflow with its
actual scheduler, cache policy and progress model. Preserve virtual serving
time separately from the CPU wall time needed to run it.
