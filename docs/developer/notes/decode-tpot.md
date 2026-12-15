# Decode cost and TPOT

A decode-forward estimate prices one model step. Mean sequence TPOT divides the
sum of the modeled decode steps by their count. A serving measurement can also
include scheduling, communication and launch work beyond isolated operations.
Compare the same boundary and aggregation; the [metric reference](../reference/simulation-metrics.md)
owns their definitions.

## Execution mode is part of the work

Eager and captured-graph execution can have different launch, overlap and
communication costs. In the DeepSeek family, the runtime binder selects
`decode_tp_ar_ms_per_step_selected` and `decode_latency_correction_selected`
from execution-mode settings and any explicit TP/EP/PP/runtime calibration.
These terms belong to the legacy decomposition. Native complete-MoE and decoder
boundary composition does not inherit them. One fitted constant is not evidence
for every parallel layout.

Some `Gemm` rows record no execution mode: their `exec_mode` is the text
`unrecorded`. Their producer used eager launches, so they keep an eager meaning.
The GEMM operation keeps them as their own bucket and makes them available to
eager queries; explicit eager points take precedence. It does not rewrite stored
rows or relabel them as Graph costs: a Graph query that uses the bucket reports
the substitution. This rule is independent of GPU, model and workload; the
[PerfDB design](../architecture/perfdb.md#rows-without-a-recorded-execution-mode)
states it in full.

The owner is [`templates/deepseek.py`](../../../src/simopus/sdk/estimator/models/umd/templates/deepseek.py).
Its declarative composition uses the shared UMD evaluator. A missing or
substituted operation realization must remain visible in lookup evidence.
See [results](../../user/results.md#check-which-configuration-supplied-the-costs).

## Profiled whole-forward estimates

A whole-forward anchor and an operation sum are different cost sources.
Profiled decode uses its declared execution profile and supported sequence
lengths. The ordered `seq_lens` of a profiled decode call include the current
token (`prefix_len + 1`), while the decode rows of `mla_module` are keyed by `prefix_len`;
[prefix reuse and chunked forwards](../architecture/prefix-chunk-forward.md#execution-realization)
owns the conversion and the `v1`/`v2` calibration component models.

Keep source profiles and component coordinates aligned. Recalibrating an old
artifact requires a new identified result and independent validation.
