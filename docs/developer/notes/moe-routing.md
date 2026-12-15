# MoE routing distribution and measured costs

MoE cost depends on which experts receive tokens. Equal total tokens, expert
count and top-k do not guarantee equal grouped-GEMM work: the distribution
changes active experts, padding and the busiest EP rank. Collection and
prediction must select the same declared distribution.

## Ownership

UMD supplies model geometry and phase-specific operation work. The runtime
binder resolves the selected distribution before the operation queries PerfDB.
The collector measures that distribution through the serving realization.
A distribution mismatch is a work mismatch; a latency multiplier cannot repair
it.

The current DeepSeek family uses balanced prefill work. For decode,
`moe_distribution=auto` resolves from batch size, top-k and local expert count:

```text
local_experts = num_experts // ep
routed_slots = batch_size * num_experts_per_tok
balanced if ep > 1 and routed_slots >= local_experts else power_law_1.5
```

Explicit runtime settings remain explicit. This selection is a representative
workload model, not an observation of a target request's real gating choices.
Do not carry a measured accuracy conclusion to another model, distribution or
parallel layout.

## Source path

- [`templates/deepseek.py`](../../../src/simopus/sdk/estimator/models/umd/templates/deepseek.py)
  owns the graph and runtime selection.
- [`collect_plan.py`](../../../src/simopus/sdk/estimator/models/umd/collect_plan.py) expands
  model work over the selected scan grid into explicit collection tasks.
- [`moe_aiter_bench.py`](../../../src/simopus/sdk/collector/sglang/moe/moe_aiter_bench.py)
  builds the fused-MoE forward of the selected distribution through the AITER runner; the
  `fused_moe` Collection of the generic collection adapter times it, with the distribution as a run-point input.
- [`operations/compute/fused_moe.py`](../../../src/simopus/sdk/estimator/operations/compute/fused_moe.py) performs the
  operation lookup. An absent concrete distribution is a data miss, not a
  substitution to another distribution.

Keep collection, query identity and result evidence aligned.
