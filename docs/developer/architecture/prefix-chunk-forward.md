# Prefix reuse and chunked-forward prediction

SimOpus predicts the latency of a prepared SGLang model forward from the state
actually presented to the model. Cache hits, chunk boundaries, admission,
batching, eviction and transfer are scheduler facts that SGLang Simulator
supplies; UMD and the cost model consume the resulting forward coordinates.

## Inputs

For each request `i` in `EXTEND` or `MIXED`:

- `prefix_len` (`P_i`) is the resident KV history visible before the forward;
- `extend_len` (`E_i`) is the number of new tokens processed in the forward.

The visible context after the forward is `P_i + E_i`. The complete ordered
request vector is the workload identity:

```text
((E_0, P_0), (E_1, P_1), ..., (E_(B-1), P_(B-1)))
```

A mean length or an aggregate total cannot replace it. Many token-level
operations depend on `sum(E_i)`, but attention also depends on how new tokens
pair with resident history. A simplified causal work term is:

```text
sum_i [E_i * P_i + E_i * (E_i + 1) / 2]
```

For example, `((64, 0), (1, 4096))` and `((64, 4096), (1, 0))` have the same
aggregate totals but different attention work. Kernel scheduling, padding,
page layout and capture policy add further constraints.

## Reuse and chunking

A resident prefix can come from a shared cache hit, an earlier chunk of the
same request, or both. Once the KV is resident, its origin does not change the
model-forward computation. Keep cache lookup and transfer costs separate.

For an initial prefix `P` and chunks `C_0, C_1, ...`, the forwards are:

```text
(C_0, P), (C_1, P + C_0), (C_2, P + C_0 + C_1), ...
```

Pricing every chunk with the original `P`, or scaling a monolithic prefill
by a cache-miss ratio, loses the growing history.

## Canonical reduction

SimOpus derives, once inside the SDK:

- exact total new tokens;
- exact total prefix tokens and attention pairs;
- representative lengths used only by nodes that require scalar shapes;
- the canonical JSON text of the exact ordered shape;
- homogeneous versus ragged attention selection.

Token-linear nodes consume the exact total. Non-homogeneous DeepSeek-R1 attention resolves an exact
ragged row. Missing identities fail closed; there is no nearest-vector or cross-mode fallback.
The public API has this one reduction and no version or reduction-policy
selector. The same request shapes and summaries serve V4.1 native inputs,
independently of the R1 MLA path.

## Execution realization

The workload vector and execution profile are separate inputs. The profile binds eager or graph
realization, capture keys, component implementation, KV page size, and runtime compatibility ID.
Calibration is selected only by the exact workload/profile/runtime identity and must pass its
declared domain gates. Supported interpolation stays inside its admitted measured domain, and
calibration must not fill missing work or speculative progress.

Decode has its own profile because its graph realization can differ from prefill. The simulator
passes ordered visible histories to `estimate_profiled_decode_forward_ms`; SimOpus applies the
matching whole-forward anchor and component contrast.

Decode visible length `V` includes the current token. The anchors of a decode calibration
and its `mean_visible_history_v1` domain use `V`; the decode rows of `mla_module` use past KV
`H = V - 1`, including `V=1` mapping to `H=0`. The profile-aware consumer converts
both requested and reference histories at that component boundary. The simulator
converts its prepared past-KV request field back to `V` before entering the SDK.

The calibration component model `whole_forward_anchor_plus_mla_contrast_v2`
binds this conversion. A calibration stored as `v1`, including the existing
Kimi-K3 profiles, keeps its visible component coordinates and its predictions;
correcting one requires verified fit evidence and a validated v2 calibration.
Structured results record the component coordinate the calibration selected.

Default CollectPlans derive work from model graphs and configured workloads.
Calibration artifacts keep their source IDs as provenance; their runtime target,
fit identity, profile and domain must agree.

## Validation

Validation must cover cold prefill, chunked prefill, prefix reuse, prefix plus chunking, eager, CUDA
graph, homogeneous control batches, ragged batches, and independently frozen holdout/prospective
sets. Calibration fit data and later confirmation ground truth stay separate.

## Related contracts

The [UMD design](umd.md) describes work ownership, the
[DeepSeek V4.1 design](deepseek-v41.md) source-bound state, and
[Simulator integration](sglang-simulator-integration.md) the cost-provider
boundary. Preserve logical lengths separately from physical padding, requested
options separately from observed capture state, and evaluated costs separately
from committed simulator events.
