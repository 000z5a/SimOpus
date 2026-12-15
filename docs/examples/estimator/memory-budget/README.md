# Estimate model storage and KV capacity

**Level: Intermediate**

Compare explicit memory budgets for Kimi-K3 without opening PerfDB, running
kernels or loading weights. Work in the
[SimOpus image](../../../user/built-in-estimator-setup.md#4-enter-the-image-and-check-simopus), then read
[the program](run.py) and run it from
the repository root:

```bash
python docs/examples/estimator/memory-budget/run.py
```

## The assumptions

| Input | Value |
| --- | --- |
| Model / placement | Kimi-K3 / TP8, EP1, PP1 |
| Declared capacity per rank | 288 GiB, 80 GiB |
| KV dtype / page size | BF16 or FP8 / 16 tokens |
| Static memory fraction | 0.8 |
| Recurrent/checkpoint state slots | 64 |
| Runtime token / logit-token allowance | 8192 / 256 |

These capacities are hypothetical inputs to the calculation, not detected
hardware or measured HBM use. `state_slots` describes usable state capacity;
it is not automatically equal to request concurrency.

## Read the four rows

The program prints one CSV row for each KV dtype and capacity:

- `status`: `fits_declared_budget` or `over_budget`.
- `max_cache_tokens`: page-aligned cache-token capacity under the assumptions.
- `limiting_ranks`: the rank or ranks that bound that capacity.
- The `rank0_` byte fields: resident tensor data and metadata, fixed cache
  storage and the selected runtime reserve of rank zero.

Read `status` first. The 288 GiB rows fit the declared budget, and FP8 holds
about twice the cache tokens of BF16. The 80 GiB rows are over budget for both KV
dtypes; their zero token capacity is not a usable deployment.

The `rank0_` fields explain that rank's storage; `max_cache_tokens` and
`limiting_ranks` summarize the complete placement. Change capacity or KV dtype
while holding placement and runtime allowances fixed to see which term moves.

The estimate does not establish measured allocation or OOM accuracy.
The [resource API](../../../user/reference/api.md#model-storage-and-kv-budgets)
defines the contracts and the
[supported resource scope](../../../developer/reference/resource-budget.md#supported-scope-and-limitations)
describes model/layout limits.
