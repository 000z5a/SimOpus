# V4.1 native-segment cost contracts

This reference owns segment boundaries, source/work applicability, lookup and explicit
analytical policies. The [model architecture](../architecture/deepseek-v41.md) owns
composition; the [prepared SDK API](native-segment-prepared.md) owns invocation.

The costs described here are the `DsparkSegmentPrefill` and `DsparkSegmentDecode` rows of the
PerfDB, whose run-level columns hold the engine set-up of their collection run. The
`dspark_segments` Collection of the `deepseek-v4.1-flash` collection adapter stores them
([rows of the dspark_segments Collection](../architecture/collector-v41.md#rows-of-the-dspark_segments-collection)).
Prediction reads the rows of the completed native runs among the runs it reads, as stored
([native runs](../architecture/perfdb.md#deepseek-v41-native-runs)).

## Scope and limits

- The SDK reads the stored rows as the collection run wrote them. It has no reader of
  retained evidence files. Where a section below says that a measurement must retain or
  qualify something, it states a requirement on the measurement, not a check the SDK
  performs when it reads a row.
- Every contract here is a software contract. Recognizing a query, capture
  profile, source policy or plan admits no cost and creates no measured row.
- No contract here establishes measured coverage, observer neutrality,
  token-progress accuracy, serving accuracy or Simulator accuracy. Each measured
  scope needs its own directly measured all-rank controls and reviewed decision.
  Each estimating policy needs heldouts from an independent request chain or
  repetition before an accuracy claim.
- Interpolated and analytic results are estimates. They carry
  their own resolution, and an analytic result its own result source; they keep
  the requested identity and the
  anchors in query evidence, and never create, pool, copy or relabel a measured
  row. Measured exact-plan coverage and queries resolved by an estimate are
  separate counts.
- Token progress is separate. No current acceptance, correct-draft count, cap
  trim or timing is a query input, and no cost is scaled by an acceptance rate.
- A missing observation stays missing. It is never a default and is never
  encoded as a known absence.
- Schema-1 queries stay readable with their original bytes and meaning. A newer
  schema creates distinct identities and never upgrades an older one.
- A layout, padding policy or runtime realization outside a section's stated
  domain is unsupported until it has its own source and measurement validation.

## Coarse native worker segments

Complete source-owned worker segments can provide the first end-to-end cost
composition without requiring every inner layer key. They use the same UMD,
OpSpec, CollectPlan and PerfDB route.

### Nine disjoint worker segments

The closed `dsv41_dspark_segment_module` operation selects one segment:

| Segment | Direct event boundaries |
| --- | --- |
| `prefill_preamble` | Worker entry to the target-worker call entry. From SGLang 0.5.22 on the worker places the draft KV here |
| `prefill_target` | Entire target-worker call |
| `prefill_draft_kv` | Target return to hidden/KV injection return, including sync and publication. Before SGLang 0.5.22 the worker places the draft KV here |
| `prefill_tail` | Injection return to worker return |
| `decode_preamble` | Worker entry to native DRAFT entry, including verify-window setup |
| `decode_proposal` | Native DRAFT entry to its return, including actual allocation when needed |
| `decode_target` | DRAFT return to native TARGET return, including intervening preparation and the full verify executor |
| `decode_accept_commit` | TARGET return to native observation entry, including acceptance, intervening work, actual publication and eager commit |
| `decode_tail` | Native observation return to worker return |

These are disjoint current-stream segments that share their boundary events.
Decode observation is excluded between the last two segments. The framework's
own target-verify time is narrower than `decode_target` and cannot be relabeled
as that segment. The accept/finalize and commit method intervals omit the work
between them and cannot replace `decode_accept_commit`. Whole-worker
observations validate closure; they do not supply segment costs by subtraction
or become per-case lookup rows.

The `dspark_segments` Collection collects these segments in a resident attention-DP1
SGLang Engine and stores one row per segment and work of the run: the median, over
the forwards that share one work, of the segment's time on the slowest
tensor-parallel rank.
[Regions of the worker call](../architecture/collector-v41.md#regions-of-the-worker-call)
defines the edges and the other regions the Collection records.

Where the draft KV of a prefill is placed follows the worker of a run, and a stored
row is the segment as that worker ran it. In rows collected with SGLang 0.5.21
the placement is part of `prefill_draft_kv`,
and `prefill_preamble` holds the bookkeeping of the host alone. The four prefill
segments cover the call under either worker; `prefill_preamble` and
`prefill_draft_kv` taken alone hold different work under the two.

`simopus.sdk.perfdb.dspark_segment` names the operation and its segments. The
reduction of the `dspark_segments` Collection (`reduce_dspark_segments`) turns what the
ranks recorded into one row per segment and work, with the median latency over the forwards
of the same work. Summing segment costs is an evaluated approximation, not an assertion
about the distributed critical path.

### Causal query identity

UMD owns causal work projection. Query identity retains the
segment, worker phase, actual execution mode, topology, ordered actual P/Q,
physical rows and capture identity, normalized sampling and before-work allocation,
nominal attention read extent and source branch facts. RIDs, case/forward IDs, current accepted counts
and current candidate values are not prediction keys. Graph-enabled serving still
contains uncaptured setup, sampling and injection calls; their `eager` segment
identity does not mean an eager-serving sweep.

The query reuses `NativeForwardInput` schema 2 as an unchanged nested
input, including ordered P/Q and the complete sampling recipe. It never calls
that type's expected-whole-worker `query_descriptor()` or its reduced anchors.
The closed `module_variant` schema 2 additionally retains source-derived ordered
`draft_read_extent_tokens`, before-proposal buffer capacity/device match, selected draft and
target capture keys, and `verify_plan_cpu_max_seq_len: int | None`. The query
validates complete, ordered normalized sampling fields separately: the general
input type's nonempty-JSON check is insufficient. The
[coordinates of a shape](#coordinates-of-a-work-and-the-lookup) must agree with this
input. The reader builds the
query of a stored row from its segment and the work its columns hold (the TP size
of its run, its requests and, for a decode row, its decode facts) and returns it
with the run of the row; the coordinates of the row are those of that query. The
lookup compares the
[coordinates of the work](#coordinates-of-a-work-and-the-lookup) of a query, not
this identity. Capture and branch facts are prospective selections; an observed
replay is never a future query input. Original input lengths and output budgets
remain causal provenance for bound selection rather than a second request schema or
redundant query key.

The pure SDK `project_native_segment_query` provides this before-work projection
for attention-DP1 work of B1–B64 at TP1, TP2, TP4 and TP8.
Its `NativeSegmentSourcePolicy` holds the TP size, the GPU, the acceptance law and
the CPU-mirror fact of the rows of that TP size in the PerfDB.

Callers supply ordered request work, full normalized sampling, original-input and
abort/embed/multimodal facts, both reference CPU mirrors, explicit before-call
buffer state and the capture profile of the server. All arguments are required;
nullable fields express known
absence. The SDK derives the following and returns the typed query:

| Derived input | Rule |
| --- | --- |
| Target graph bound | The longest length of the `seq_lens_cpu` mirror. Without a mirror: the longest original input plus `max_new_tokens`, plus 6, when no request carries an abort, input embeddings or multimodal input; otherwise unknown |
| Target attention variant | `candidate_unfiltered` when the bound plus 6 is at most 16384, else `candidate_filtered` |
| Planner bound | The longest length of `seq_lens_cpu`, else of `nxt_kv_lens_cpu`, else `None` |
| Capture keys | The smallest batch size of the capture profile (`graph_capture_batches`) at least as large as B, for the draft and for the target. A size larger than B is permitted only when its `graph_batch_policy` is `pad_to_capture`, and a batch above the largest captured size is rejected |

Prediction cannot replace a missing reference mirror with the Simulator's own CPU
mirror.

For prefill, decode-only fields are present as null and the phase marks them
inapplicable; zero is not a substitute for inapplicability. For decode, buffer
facts require their actual typed values.

### Coordinates of a work and the lookup

A stored row and a query are compared by the coordinates of their work (`Work` in
`src/simopus/sdk/estimator/operations/compute/segment/cost.py`): what the cost of a
segment depends on.

| Coordinate | Meaning |
| --- | --- |
| `tp_size` | Ranks of the tensor-parallel group |
| `segment_kind` | The segment of the worker call |
| `batch_size`, `total_extend_tokens`, `representative_prefix_len` | The requests of the call, reduced as for every operation (`summarize_extend_batch`) |
| `capture_size` | Decode: the size of the graph the step replays |
| `target_attention_variant` | Decode: the attention variant of the target graph |

The two decode coordinates are `None` for a prefill. The output budget, the
sampling settings, the selector and planner bounds, the state of the proposal buffer
and the run of a row are not coordinates. The query identity above carries them;
they select a coordinate (the output budget selects the attention variant through
the target graph bound) or do not enter the lookup. A decode step that finds no
proposal buffer, or one too small for its batch, costs what the step costs that
finds it ready. Two stored works that differ only in that state are one work to the
lookup, as the rows of a run that share their coordinates are. The realization of a
run, such as its monokernel, is not a coordinate either: a realization that changes
the cost of the same coordinates needs a coordinate of its own before its rows are
read together with a run that holds the other realization.

The `representative_prefix_len` of a stored decode point is the prompt length of its
run point ([latency of a row](../architecture/collector-v41.md#latency-of-a-row)): a
decode step is placed by the tokens its requests hold before the step among the
prompts the runs measured.

The shape of the operation, in the registry and in a CollectPlan, holds the
coordinates a plan can choose: `model_path`, `segment_kind`, `exec_mode`
(`cuda_graph` for `decode_proposal` and `decode_target`, otherwise `eager`),
`target_attention_variant` (decode only), `tp_size`, `phase`, `batch_size`,
`prefix_len` (`representative_prefix_len`) and `num_tokens`
(`total_extend_tokens`). `capture_size` follows from the capture profile of the
server and has no field. A node of a prepared graph declares
these coordinates, and so does a plan item. When a forward is priced, its
`module_variant` (the query identity above) is added to
the shape of the node: a prepared forward gives it, and a
[static forward](../architecture/deepseek-v41.md#static-forward) names it from its
point. The registry does not list it and no plan item holds
it.

The stored points of the runs a prediction reads answer a query. Where several of
those runs measured one point, the run that ended last answers. The rows of that run
that share the coordinates are one value, their mean latency. The
[cost selection](../runbooks/native-inputs.md#analytical-fallback-and-cost-selection)
`repeated_points="mean"` answers such a point with the mean of the runs
instead. The lookup tries, in this order:

1. The point that has the coordinates of the query: resolution `exact`.
2. The points that surround the query among those that share its discrete
   coordinates: resolution `interpolated`. A prefill is interpolated linearly along
   `batch_size`, `total_extend_tokens` and `representative_prefix_len`, among the
   points of its TP size and segment. A decode step is interpolated along
   `capture_size` and `representative_prefix_len`, among the points of its TP size,
   segment and attention variant: a batch smaller than the graph it
   replays costs what the graph costs, and of the stored points of one graph and
   prefix the fullest batch stands for the graph. The coordinates are taken one
   after the other; along each, the nearest stored values on both sides are used for
   which the remaining coordinates have an answer. There is no endpoint clamping and
   no extrapolation: a query outside the stored values of a coordinate is not
   answered.
3. Otherwise the performance data is unavailable, and HYBRID or SOL mode may use the
   [explicit analytic model](#explicit-analytic-native-segment-fallback).

Both results have the `silicon` source; the resolution distinguishes an interpolated
estimate from a measured point. The query recorder retains the requested identity
and the identity of a stored row of each point that answered, with its `run_id`,
and for an interpolation the weights and one axis for every coordinate along which
the points differ.

On an earlier grid of issue 816, collected under natural acceptance
(198 points of one run, TP2: batches 1 to 32, 128 to 16384 new
tokens, prefixes 0 to 262144), the interpolation answered the whole call of 56 points
that are not grid points with a median error of 2.5% and a maximum of 11.2% for a
prefill on MI355X (4.0% and 13.5% on MI350X), and a decode step at a batch between
two grid batches with 3.0% and 11.9% (3.3% and 12.4%). On that grid the decode step
rose by about 3 ms between 5 and 6 requests, which is why the plan of the family
holds every batch from 1 to 10.

### Source-law applicability

For this exact non-ring HIP SWA128 branch, the source page-index builder sets
cached candidate extent H=min(P,128) and adds all five current-block entries to
each proposal query. The SDK derives H from the ordered P. H is nominal metadata work, not initialized KV,
exact memory traffic or numerical correctness. Physical mapping masks and kernel
tile padding remain part of the measured realization. A validity floor or ring
requires its own source-specific contract. This law was derived from the
`dspark_attn_metadata.py` file. The AMD monokernel consumes the same index/length metadata.

Schema-1 `draft_history_tokens` keeps its caller-supplied meaning and is never
renamed to a read-extent witness.

The KV verify plan's CPU length bound is distinct from the target graph bound.
The former can size a translated KV read table. Its mandatory nullable field
means a known observed/predicted absence when `None`. A stored row takes it from
the lengths the worker hands to its verify planner
([work of a forward](../architecture/collector-v41.md#what-identifies-the-work-of-a-forward)).
An unknown value is never coerced to `None`; the format retains the actual
argument, and removing the field requires its own reviewed format change.

### Request progress remains separate

A request-level progress aggregate is a separate observation: a histogram of
retired verification counts without an order, a per-step before-state or a cost.
The SDK has no reader of it. It does not replace per-step observations or fit a
progress model. A request-correlated law belongs to the Simulator.

### TP4 and wider-batch domains

TP4 uses read-work query schema 2 and the same UMD, OpSpec, CollectPlan
and PerfDB operation. The source policy holds the TP size, and an analytic
model must have the TP size of the query. Each forward is reduced across all its
ranks before the forwards of a work are combined; no extra TP multiplier applies.
Query schema 1 is TP2-only. Query schema 2 covers unpadded B1–B8 work at ADP1.

Read-work query schema 3 extends the same operation to ADP1 B9–B64 and uniform
decode graph padding. It keeps the schema-2 field set and complete ordered
logical requests. The draft/target capture keys identify physical graph work;
the physical rows of their segments are respectively five/six times the captured
bucket, while other segments retain their logical work. Small unpadded work keeps
schema 2 byte-for-byte. Prefill retains its original chunk P/Q and disabled
prefill graph. The capture bucket follows the
[selection rule above](#causal-query-identity).

A batch point needs direct whole-batch measurements; B1 sums, prefix
interpolation and copied costs cannot supply it. B65+, ADP2, mixed phases and
completion/overlap cost boundaries are unsupported. Root client concurrency does
not determine instantaneous native B; fanout may exceed the current domain. A
diagnostic request cap or memory fraction cannot stand in for the reference
serving recipe or establish full AgentX coverage.

### Phase preparation and cost composition

`prepare_native_dspark_phase` binds one typed segment query to its source-owned
logical phase and calls the same module preparation. It preserves the partial
worker graph while identifying the complete individual phase. The wrapper
does not resolve reference CPU state or supply token
progress.

Consumers must check the mode/segment mapping and resolve every applicable phase
before committing state; an enclosing segment cannot be added to its nested costs.
Every returned graph and point is fresh; the
[prepared API](native-segment-prepared.md#runtime-reuse) describes what the
route caches.

Segment rows are read through the same SDK lookup as every other operation.
The query of a stored row is the query the contract builds for its work
([work of a row](../architecture/collector-v41.md#work-of-a-row)). Direct stored
module measurements have `silicon` provenance;
compositions preserve source propagation, including `mixed` where applicable.

Neither projection nor interpolation may silently
discard ordered work, cross a discrete coordinate, clamp
outside support, substitute observed future progress, or hide a missing segment.

A complete phase preparer may declare `complete_dspark_worker_phase` only when its
direct segment covers the corresponding logical Simulator phase. A complete worker
requires every applicable segment, source-matched independent token progress,
module/worker heldouts and actual Simulator/native workload comparison. Structural
zero work needs explicit source ownership; an arbitrary positive filler is invalid.

### Explicit analytic native-segment fallback

`NativeSegmentAnalyticModel` supplies a versioned, TP-bound theory model
to the native-segment operation through runtime-only
`operation_kwargs={"dsv41_dspark_segment_module": {"analytic_model": model}}`.
It does not change OpSpec, query identity, stored rows or CollectPlan coverage.
The default SILICON mode remains strict. HYBRID or SOL with this explicit typed model
tries exact lookup and interpolation first; only a typed missing-data error
may use the analytic path. Invalid source, identity and unsupported logic still
fail. Missing numeric cost cannot widen a capture or source policy. In SOL no row
is read: every segment query ends in the analytic answer, no stored point
calibrates a residual, and the source policy holds what the model prices, the
acceptance law `dspark_match_expected_351_v1` and no sequence lengths on the CPU.

The strict schema-2 parameter document contains `schema_version`, `policy`,
`tp_size`, `collective_latency_ms`, `launch_latency_ms` and `calibration`. Policy is
`dsv41_native_region_roofline_v5` or the
[staged policy](#staged-roofline). `collective_latency_ms` is the latency of one
collective call and `launch_latency_ms` that of one launch; both are finite and not
negative. The document holds no hardware rate: `load_native_segment_assets` builds
the model from the document and the
[description of the GPU](../architecture/perfdb.md#metadata) of the database, which
gives the HBM rate, the matrix rates at BF16, FP8, FP4 and FP32, the vector rate and
the rate of all the links of one GPU. A description without one of these facts is
refused. The GPUs the link connects hold a tensor-parallel group, so a `tp_size`
above `node.num_gpus_per_node` is refused too.

What a segment does is stated on the operation side, in
`src/simopus/sdk/estimator/operations/compute/segment/stages.py`: `segment_stages`
counts the [stages](#quantities) of a segment from its query and the model geometry,
which the UMD geometry owner reads from the model configuration; no parameter
document enters the count. The segment operation states those stages as its
[steps](../architecture/perfdb.md#the-estimate-of-an-operation), so
`DSV41DSparkSegment(...).estimate(database)` is the bound of the hardware description
for the segment. The model class holds what belongs to the document of a caller:
the policy, the latency of a collective call and of a launch, the stored points it is
calibrated on with their residual calibrations, and the evidence of an estimate.

#### The principle of the count

The work of a segment is the least the algorithm of the runtime does for its
forward. The runtime is SGLang 0.5.22 serving DeepSeek V4.1 Flash on ROCm (gfx950)
with DSpark and no other option: `wq_a` and `wkv` fused, FP4 routed experts, the
shared expert a TP-sharded FP8 MLP, no head padding, decoder bounded replay, a
draft of 5 rows and a verify of 6 rows a request, static verify, the Markov head
sharded, KV rows of 584 bytes, Engram tables on the GPUs. Nothing is measured or
fitted.

- **FLOPs:** two for each multiply-add of every matrix product of the forward, at the
  precision of the product. Where the runtime source does not give the arithmetic
  precision inside a kernel, the count takes the stored operand with the higher rate,
  so that the estimate stays a bound: FP8 for the attention, FP4 for the scoring of
  the indexer and for the routed experts.
- **Vector FLOPs:** one for each elementary operation of the arithmetic that is not a
  matrix product (an add, a multiply, a compare, a divide, a root or an exponential
  of one value), by the reference expression the runtime source keeps beside each
  kernel: the norms, the mixing beyond its projections, the rotations, the softmax
  of the attention, the scoring and the selection of the indexer, the routing, the
  activation of the experts, the sampling, and the scaling and rounding of an
  activation that a product at FP8 or FP4 reads. An operation an implementation
  can leave out without changing the result is not counted, and where the source of
  a kernel is not available the count takes the least that is certain.
- **HBM bytes:** every stored tensor the forward reads or writes, once: the weights
  at their stored width with their scales; the KV entries a layer writes and the
  distinct entries its queries read, not one read for each attention pair; the passes
  over activations of the fused form of a layer.
- **Division by the TP size:** only what the runtime divides: `wq_b`, `wo_a`, `wo_b`,
  the heads of the attention, the routed and the shared experts, the rows of the
  Engram tables, the embedding, the head and `markov_w2`. Every GPU does the rest in
  full.
- **Link bytes:** for every collective, the bytes that must enter one GPU: the tensor
  for an all-reduce (the sum of the other GPUs' parts) and for a broadcast, the
  shares of the other GPUs for an all-gather. A group of one GPU has no collective.
- **Synchronization points:** every collective call of the forward and one host call:
  the host hands a forward to the GPU once, in the segment that begins it.
- **Not counted**, because an implementation can avoid it: padding a kernel library
  asks for (KV pages, the intermediate size of an expert, the heads), the bytes of an
  activation quantized for a kernel library, anything off by default. Vectors no
  longer than a row (norm weights, biases, the attention sink) and the tensors inside
  a sublayer are left out, so the bytes are a least.
- **Assumptions, not leasts:** the routed experts a layer touches are those expected
  under uniform routing, `E (1 - (1 - k / E) ** rows)`; no route is measured or
  inferred. A decode step commits one token of each request; the model does not
  predict token acceptance.

The products and the activation passes of a forward run on its rows: 5 for each
request of the captured draft batch, 6 for each request of the captured target batch,
the new tokens of a prefill. In a prefill the layers from the last KV source on run
the last `W` rows of each request (bounded replay); `T_l` below is the rows of a
layer. KV entries and attention pairs are those of the requests.

#### Quantities

Configuration names: `H` `hidden_size`, `M` `hc_mult`, `Nh` `num_attention_heads`,
`Dh` `head_dim`, `Dr` `qk_rope_head_dim`, `Rq` `q_lora_rank`, `Ro` `o_lora_rank`, `G`
`o_groups`, `E` `n_routed_experts`, `k` `num_experts_per_tok` (a draft stage:
`dspark_n_routed_experts`, `dspark_num_experts_per_tok`), `S` `n_shared_experts`, `I`
`moe_intermediate_size`, `V` `vocab_size`, `W` `sliding_window`, `K` `index_topk`,
`Ni` `index_n_heads`, `Di` `index_head_dim`, `Ne` `engram_n_heads`, `De`
`engram_head_dim`, `ng` `engram_max_ngram_size`, `Nt` the number of
`dspark_target_layer_ids`, `Ls` `num_nextn_predict_layers` (the draft stages), `g`
`dspark_block_size`, `Rm` `dspark_markov_rank`. The layers are the
`num_hidden_layers` of the target or the `Ls` stages of the draft, and
`compress_ratios`, `kv_source_layer_ids`, `index_source_layer_ids` and
`engram_layer_ids` say what a target layer holds.

`T` is the rows of the forward, `bs` its captured batch and `batch` its requests. `b`
is the 2 bytes of a BF16 element. `fp8(n)` is `n` FP8 values with a float32 scale for
each block of `weight_block_size`, `n (1 + 4 / (32 x 32))` bytes. `row` is a KV row,
`Dh - Dr` FP8 values, `Dr` BF16 values and 8 bytes of scales and pad: 584 bytes. `key`
is an index key, `Di` FP4 values with a scale byte for each 32: 68 bytes.

Of the vector FLOPs, `norm(n)` is an RMS norm of `n` values, `4 n + 2`: their squares
and the sum of them, the mean with its epsilon and the reciprocal root, then a
multiply by the root and one by the weight for each value. A rotary value takes 3:
four multiplies and two adds a pair. A value quantized to FP8 or FP4 takes 3: the
compare for the largest of its block, the multiply by the scale and the rounding.
`store` is the writing of a KV row, `norm(Dh) + 3 Dr + 3 (Dh - Dr)`: 3586.

A request has `p` cached tokens and `q` new ones (5 in a draft, 6 in a verify); its
query `i` of 1 to `q` reads `min(W, p + i)` window entries and, in a layer of ratio
`r`, `min(K, floor((p + i) / r))` compressed entries. `S_w` and `S_c(r)` are their sums
over the queries of a layer, and `S_i(r)` the sum of `floor((p + i) / r)`, the slots an
index source scores. A layer on the tail rows of a request longer than `W` holds no
window entry of the rows before them: there `p` is 0 and `q` is `W` for the window.
A prefill request that sees at most `K` compressed entries is not scored; every
request of a verify is.

Each segment has its own work. The draft forward with its head and its Markov
block is `decode_proposal`; the target forward with its head is `decode_target` or
`prefill_target`; the projection of the target hidden states and the commit KV, with
the broadcasts of the step, are `decode_accept_commit` and `prefill_draft_kv`.
Runtime files are those of the server package (`sglang/srt/`).

| Stage | Quantity | Expression, on one GPU | Precision | TP divides | Runtime file |
| --- | --- | --- | --- | --- | --- |
| `decode_preamble`, `prefill_preamble` | Host call: the host hands the forward to the GPU at the worker entry | 1 call | - | - | `speculative/dspark_components/dspark_worker_v2.py` |
| `embedding` | Table rows gathered | `T H b / tp` | BF16 | yes | `layers/vocab_parallel_embedding.py` |
| `embedding` | Streams written | `T M H b` | BF16 | no | `models/deepseek_v4.py` |
| `embedding` | Ids buffer the draft replaces when its device differs or its capacity is below the batch | `batch g 8` | int64 | no | `speculative/dspark_components/dspark_draft.py` |
| `embedding` | All-reduce of the embedding | 1 call, `T H b` | BF16 | - | `layers/vocab_parallel_embedding.py` |
| `engram` | `wkv`, a layer of `engram_layer_ids` | `2 T_l (M + 1) H (ng - 1) Ne De` FLOPs; `fp8((M + 1) H (ng - 1) Ne De)` bytes | FP8 | no | `layers/engram.py` |
| `engram` | Table rows gathered, a layer | `T_l (ng - 1) Ne / tp (De + 1)` | FP8 | yes | `layers/engram.py` |
| `engram` | All-reduce of the rows, a layer | 1 call, `T_l (ng - 1) Ne De b` | BF16 | - | `layers/engram.py` |
| `mixing` | Stats projections, two a layer | `2 x 2 T_l (2 + M) M M H` FLOPs; `2 x 4 (2 + M) M M H` bytes | FP32 | no | `models/deepseek_v4_mhc.py` |
| `mixing` | Passes over the residual streams, a layer | `4 (M + 1) T_l H b` in a target layer (fused), `8 (M + 1) T H b` in a draft stage (not fused) | BF16 | no | `models/deepseek_common/amd/deepseek_v4_fused_mhc.py`, `models/deepseek_v4_platform_stage.py` |
| `mixing` | Capture mean, a layer of `dspark_target_layer_ids` | `T_l M H b` | BF16 | no | `models/deepseek_v4.py` |
| `mixing` | Final combine, on the rows of the last layer | `T_l (M + 1) H b` | BF16 | no | `models/deepseek_v4.py`, `models/deepseek_v4_dspark.py` |
| `dense_projection` | `wqkv_a`, a layer | `2 T_l H (Rq + Dh)` FLOPs; `fp8(H (Rq + Dh))` bytes | FP8 | no | `models/deepseek_v4.py` |
| `dense_projection` | `wq_b`, a layer | `2 T_l Rq Nh Dh / tp` FLOPs; `fp8(Rq Nh Dh / tp)` bytes | FP8 | yes | `models/deepseek_v4.py` |
| `dense_projection` | `wo_a`, a layer | `2 T_l Nh Dh Ro / tp` FLOPs; `b Nh Dh Ro / tp` bytes | BF16 | yes | `models/deepseek_v4.py`, `models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` |
| `dense_projection` | `wo_b`, a layer | `2 T_l G Ro H / tp` FLOPs; `fp8(G Ro H / tp)` bytes | FP8 | yes | `models/deepseek_v4.py` |
| `dense_projection` | All-reduce of the attention output, a layer | 1 call, `T_l H b` | BF16 | - | `layers/linear.py` |
| `low_ratio_source` | Compressor, a KV source | `2 T H Dh` FLOPs and `b H Dh` bytes at ratio 1; twice both at ratio 2, which projects a score beside the latent | BF16 | no | `layers/attention/dsv4/dsv41_sparse.py` |
| `low_ratio_source` | Compressed entries a KV source writes: `floor((p + q) / r) - floor(p / r)` a request | `row + key` bytes an entry | as stored | no | `layers/attention/deepseek_v4_backend.py` |
| `low_ratio_source` | Index key projection, a KV source | `2 Dh Di` FLOPs an entry written; `b Dh Di` bytes | BF16 | no | `layers/attention/dsv4/dsv41_sparse.py` |
| `low_ratio_source` | Pair state, a KV source of ratio 2: one for a request that starts inside a pair, one for a request that ends inside a pair | `2 Dh 4` bytes | FP32 | no | `mem_cache/deepseek_v4_memory_pool.py` |
| `low_ratio_source` | Indexer projections, an index source with a scored request | `2 T_l Rq Ni Di` FLOPs and `fp8(Rq Ni Di)` bytes; `2 T_l H Ni` FLOPs and `b H Ni` bytes | FP8; BF16 | no | `layers/attention/dsv4/dsv41_sparse.py` |
| `low_ratio_source` | Indexer scoring, an index source | `2 Ni Di S_i(r)` | FP4 | no | `layers/attention/dsv4/low_ratio_backend_hip.py` |
| `low_ratio_source` | Index keys read, an index source | `key floor((p + q) / r)` a scored request | as stored | no | `layers/attention/dsv4/low_ratio_backend_hip.py` |
| `attention` | Attention, a layer | `4 Dh Nh / tp (S_w + S_c(r))` | FP8 | yes | `layers/attention/deepseek_v4_backend_hip_radix.py` |
| `attention` | KV written, a layer | `row` a token of the layer | as stored | no | `models/deepseek_v4.py` |
| `attention` | Window entries read, a layer: those it writes and the cached ones before them | `row (q + min(p, W - 1))` a request | as stored | no | `layers/attention/deepseek_v4_backend_hip_radix.py` |
| `attention` | Compressed entries read, a layer of ratio `r` | `row min(K, floor((p + q) / r))` a request | as stored | no | `layers/attention/deepseek_v4_backend_hip_radix.py`, `mem_cache/deepseek_v4_memory_pool.py` |
| `attention` | Query and output, a layer | `2 T_l Nh Dh b / tp` | BF16 | yes | `models/deepseek_v4.py` |
| `router` | Router, a layer | `2 T_l H E` FLOPs; `b E H` bytes | BF16 | no | `models/deepseek_v2.py` |
| `expert` | Routed experts, a layer | `2 T_l k 3 H I / tp` FLOPs; `touched 3 H I / tp (1 / 2 + 1 / 32)` bytes | FP4 | yes | `layers/quantization/fp8.py`, `layers/moe/fused_moe_triton/layer.py` |
| `expert` | Shared expert, a layer | `2 T_l S 3 H I / tp` FLOPs; `fp8(S 3 H I / tp)` bytes | FP8 | yes | `models/deepseek_v2.py` |
| `expert` | All-reduce of the MoE output, a layer | 1 call, `T_l H b` | BF16 | - | `models/deepseek_v2.py` |
| `head` | Head, on every row of a decode step and one row a request of a prefill | `2 rows H V / tp` FLOPs; `H V b / tp` bytes | BF16 | yes | `layers/logits_processor.py` |
| `head` | All-gather of the target logits | 1 call, `(tp - 1) rows V / tp b` | BF16 | - | `layers/logits_processor.py` |
| `markov_head` | `markov_w2`, the `g` steps of a draft | `2 g bs Rm V / tp` FLOPs; `V / tp Rm b` bytes | BF16 | yes | `models/deepseek_v4_dspark.py` |
| `markov_head` | `markov_w1` rows gathered | `g bs Rm b` | BF16 | no | `models/deepseek_v4_dspark.py` |
| `markov_head` | Broadcast of the tokens and gather of the candidates, a step | 2 calls, `bs 8` | int64 | - | `speculative/dspark_components/dspark_draft.py` |
| `decode_accept_commit`, `prefill_draft_kv` | Projection of the captured layers and KV projection of each stage, on the 6 rows a request of a verify or the tail rows of a prefill | `2 rows (Nt H H + Ls H Dh)` FLOPs; `fp8(Nt H H + Ls H Dh)` bytes | FP8 | no | `models/deepseek_v4_dspark.py` |
| `decode_accept_commit`, `prefill_draft_kv` | Commit KV written: one token a request of a decode step, every tail row of a prefill | `Ls row` a token | as stored | no | `speculative/dspark_components/dspark_kv_inject.py` |
| `decode_accept_commit` | Broadcasts of the accepted lengths, the bonus tokens and the trimmed lengths | 3 calls, `batch (8 + 8 + 4)` | int64, int32 | - | `speculative/dspark_components/dspark_verify.py` |
| `prefill_draft_kv` | Broadcast of the next tokens | 1 call, `batch 8` | int64 | - | `speculative/dspark_components/dspark_worker_v2.py` |
| `engram` | Table rows dequantized, a layer | `T_l (ng - 1) Ne De / tp` | vector | yes | `layers/engram.py` |
| `engram` | FP8 operand of `wkv`, a layer | `3 T_l (ng - 1) Ne De` | vector | no | `layers/engram.py` |
| `engram` | Gate of each stream, a layer: the norms of the stream and of its key, their weighted dot product, a signed root with a sigmoid, the gated value added | `T_l M (9 H + 10)` | vector | no | `layers/engram.py` |
| `mixing` | Combine and its norm, twice a layer; the first combine of a forward takes one stream as it is | `T_l ((2 M - 1) H + norm(H))` | vector | no | `models/deepseek_v4_mhc.py` |
| `mixing` | RMS of the streams and the mixes scaled by it, twice a layer | `T_l (2 M H + 2 + (2 + M) M)` | vector | no | `models/deepseek_v4_mhc.py` |
| `mixing` | Split of the mixes, a scale and a base for each, and its `hc_sinkhorn_iters` iterations, twice a layer | `T_l (2 (2 + M) M + iters M (2 M - 1))` | vector | no | `models/deepseek_v4_mhc.py` |
| `mixing` | Post, twice a layer: the output and every stream, weighted, for each stream | `T_l M (2 M + 1) H` | vector | no | `models/deepseek_v4_mhc.py` |
| `mixing` | Capture mean, a layer of `dspark_target_layer_ids` | `T_l M H` | vector | no | `models/deepseek_v4.py` |
| `mixing` | Final combine and its norm, on the rows of the last layer | `T_l ((2 M - 1) H + norm(H))` | vector | no | `models/deepseek_v4.py`, `models/deepseek_v4_dspark.py` |
| `dense_projection` | `q_norm`, a layer | `T_l norm(Rq)` | vector | no | `models/deepseek_v4.py` |
| `dense_projection` | FP8 operands of `wqkv_a`, `wq_b` and `wo_b`, a layer | `3 T_l (H + Rq + G Ro / tp)` | vector | the last | `models/deepseek_common/amd/deepseek_v4_gfx95_dense.py` |
| `low_ratio_source` | Pooling of a pair, a KV source of ratio 2: a softmax over its two scores and the weighted sum, for each value | `8 Dh` an entry written | vector | no | `layers/attention/dsv4/dsv41_sparse.py` |
| `low_ratio_source` | Compressed KV row and index key, a KV source: the key takes its norm, its rotation and its FP4 packing | `store + norm(Di) + 3 Dr + 3 Di` an entry written | vector | no | `layers/attention/dsv4/dsv41_sparse.py` |
| `low_ratio_source` | Indexer queries, an index source with a scored request: rotation and FP4 packing | `T_l Ni (3 Dr + 3 Di)` | vector | no | `layers/attention/dsv4/dsv41_sparse.py` |
| `low_ratio_source` | Indexer scoring, an index source: a ReLU and a weight for each head, summed | `(3 Ni - 1) S_i(r)` | vector | no | `layers/attention/dsv4/dsv41_sparse.py` |
| `low_ratio_source` | Indexer selection, an index source: one compare for each scored slot a query does not keep | `S_i(r) - S_c(r)` over its scored requests | vector | no | `layers/attention/dsv4/low_ratio_backend_hip.py` |
| `attention` | KV row written, a layer | `store` a token of the layer | vector | no | `models/deepseek_v4.py` |
| `attention` | Rotation of the query and of the output, a layer | `6 T_l Nh Dr / tp` | vector | yes | `models/deepseek_v4.py` |
| `attention` | Softmax, a layer: the exponential of each pair and head and its add to the sum | `2 Nh / tp (S_w + S_c(r))` | vector | yes | `layers/attention/deepseek_v4_backend_hip_radix.py` |
| `router` | Scores, selection and weights, a layer: a softplus, a root and a bias for each expert, a compare for each expert not chosen, the chosen scores summed, divided and scaled | `T_l (6 E + 2 k)` | vector | no | `layers/moe/topk.py` |
| `expert` | FP8 operand of the experts, a layer | `3 T_l H` | vector | no | `models/deepseek_v2.py` |
| `expert` | Activation and FP8 operand of the last product, a layer: for each intermediate value its SiLU, the product with the up value, the clamp and the quantization | `8 T_l (k + S) I / tp` | vector | yes | `models/deepseek_v2.py` |
| `expert` | Routed and shared outputs added, a layer | `T_l H` | vector | no | `models/deepseek_v2.py` |
| `head` | Largest of the gathered logits of a row of the target | `rows (V - 1)` | vector | no | `layers/sampler.py` |
| `markov_head` | A step: the bias added to the logits, the largest of them, the choice among the candidates of the group | `g bs (2 V / tp + tp - 2)` | vector | the logits | `speculative/dspark_components/dspark_draft.py` |
| `decode_accept_commit`, `prefill_draft_kv` | FP8 operands of the two projections and the norm between them | `rows (3 (Nt + 1) H + norm(H))` | vector | no | `models/deepseek_v4_dspark.py` |
| `decode_accept_commit`, `prefill_draft_kv` | Commit KV rows written | `Ls store` a token | vector | no | `speculative/dspark_components/dspark_kv_inject.py` |

The stages of the draft forward (`decode_proposal`) are `embedding`, `mixing`,
`dense_projection`, `attention`, `router`, `expert`, `head` and `markov_head`; those
of a target forward (`decode_target`, `prefill_target`) are `embedding`, `engram`,
`mixing`, `dense_projection`, `low_ratio_source`, `attention`, `router`, `expert` and
`head`, in this order. Any other segment is one stage. The preamble and tail
segments keep their bookkeeping bytes: the request and planner traffic of a
preamble, the result traffic of a tail. The stage of a preamble holds the host call
of the forward, and no other stage holds one.

The count is the same for every SGLang release and is that of the worker from
0.5.22 on: the request traffic of a prefill, 32 bytes a new token, is in
`prefill_preamble`, where that worker places the draft KV, and `prefill_draft_kv`
holds none. The rows of an earlier worker hold the time of the placement in
`prefill_draft_kv`, and a residual calibrated on them carries it there. Those bytes
take less than 0.001 ms at the HBM rate of MI355X in every prefill of the plan of
the family.

Every quantity is an exact integer but the weights of the routed experts: `touched`
is `n E (1 - (1 - k / E) ** T)` for the `n` layers on the rows `T`, plus the same for
the layers on the tail rows of a prefill, each evaluated left to right, and the weight
bytes of the `expert` stage are those of the shared expert plus `touched` times the
bytes of an expert. The work of a segment is that of its stages added in their
order, quantity by quantity.

#### Price

The model prices the stages with the functions that price
[every estimate](../architecture/perfdb.md#the-estimate-of-an-operation). The HBM
bytes of a work are its weight, KV, activation and allocation bytes, added in this
order; its compute adds the FLOPs of each precision over its rate, FP4, FP8, BF16
and FP32 in this order, then the vector FLOPs over the vector rate; its roofline is
the larger of the two. `collective_ms` is the link bytes over the rate of all the
links of one GPU plus `collective_latency_ms` a call, and `launch_ms` is
`launch_latency_ms` for each
[synchronization point](../architecture/perfdb.md#the-estimate-of-an-operation) of
the segment, its collective calls and its host call.
`dsv41_native_region_roofline_v5` prices a segment as one stage: the estimate is the
roofline, the collective, the launch and the calibrated residual, added in this
order.

A forward is handed to the GPU once, so a decode step or a prefill on one GPU
launches one kernel. A group launches one more after each collective call: 105 in a
decode step (17 collective calls of the draft, 84 of the target and 3 of the accept)
and 86 in a prefill (84 of the target and the broadcast of the next tokens). The
kernels an implementation launches beyond these are not counted.

With both latencies 0 the estimate is the bound of the hardware description for the
counted work. A hardware description holds no latency of a collective call or of a
launch, so each is 0 unless the document of a caller gives one. The estimate models
no kernel below its peak rate, no host work of a decode step, no cache between a read
and its reuse and no contention between ranks. The
validation record compares it with the
[MI355X rows](../validation.md#analytic-model-against-the-mi355x-rows) of collections
of SGLang 0.5.22.

#### Open points of the runtime source

Where the runtime source does not settle a size, the count takes the value that
gives the least work; the window of a draft row is the one exception:

- The algorithm of a collective and the bytes a GPU sends and receives: the bytes
  that must enter a GPU, as the principle says. The all-reduce the runtime fuses with
  the mixing at TP4 is counted as the plain one.
- The arithmetic precision inside the attention, indexer and expert kernels: the
  stored operand with the higher rate.
- The entries a draft row reads: the window of a target row, `min(W, p + i)`. The
  runtime gives the builder of the draft window the same `W`, and the query of a
  decode segment already states a cached window of the draft
  (`draft_read_extent_tokens`). A row that read its own entry alone would be the
  least; the cached entries are 0.02% to 0.2% of the bytes of a proposal at the
  stored points of the collections of SGLang 0.5.21, at TP2 and TP4.
- The tail of a request in a prefill: its last `min(q, W)` rows, and the floor of
  their window at the first of them when the request is longer.
- The width of the candidate rows a Markov step gathers: no bytes, one call a step.
- The block of the scales of an Engram table row: one scale byte a row. The padding
  of a KV page is not counted.
- The scale copies a dense FP8 weight keeps: one float32 scale a block. The scales of
  the FP4 experts: one byte for each 32 values.
- Hash routing: no layer routes by hash.
- The kernels of the split of the mixes, of the quantization, of the attention and of
  the expert activation are not in the runtime source. The count takes: for the
  split, a scale and a base for each mix and one normalization of the `M x M` matrix
  an iteration, its sums and its divides, and nothing for the activation of its
  three parts; for a quantized value, the three operations of the reference; for an
  entry of the attention softmax, its exponential and its add to the sum, without
  the scale of the score, the sink and the normalization, which a kernel applies to
  each entry or to the output of a head; for the clamp of an expert value, one
  compare; for the weight of a route, nothing, since it can scale a quantized
  operand with its block.
- A selection of the largest `k` of `n` values: `n - k` compares, one for each value
  not kept. Sampling is greedy.
- The sums of an all-reduce are not counted: by the algorithm of the collective a
  GPU adds between `(tp - 1) / tp` and `tp - 1` times an element.
- An exponential, a logarithm or a root is one operation at the peak vector rate; the
  architecture white papers give no rate for them.
- A weighted sum whose weights belong to one row or one query is vector arithmetic:
  the combines and the post of the mixing, and the sum over the index heads of a
  scored pair. The runtime source writes them as element-wise products and sums, and
  no weight of them serves a second row. Of the `3 Ni - 1` operations of a scored
  pair, `2 Ni - 1` are that sum. The scoring is most of the vector FLOPs of a
  prefill on a long cached prefix, so that estimate rests on this reading.

### Calibrated launch residuals

The `calibration` field selects how the per-segment fixed launch residual is
calibrated from compatible stored points of the runs a prediction reads:

| Value | Behavior |
| --- | --- |
| `none` | No residual calibration |
| `qualified_launch_residual` | The residual of one deterministic compatible anchor |
| `qualified_batch_launch_residual_v1` | The default of a newly constructed segment model. As `qualified_launch_residual`, except for a missing `decode_target` estimate without a same-B anchor: it takes one eligible anchor at each available logical batch size and linearly interpolates their nonnegative launch residuals between the nearest lower and upper batches. A request outside a two-sided bracket keeps the single-anchor rule |
| `qualified_uniform_prefill_residual_v1` | See the [uniform cached-prefill residual](#opt-in-uniform-cached-prefill-residual-candidate) |

A serialized model document requires an explicit `calibration` field. No anchor
latency is relabeled as a new row, a negative residual is not forced to fit, and
extrapolated geometry remains analytic. A calibration cannot correct an analytic
base that already exceeds the observation. Results have `sol` provenance and
`sol` resolution; mixed
compositions use the ordinary result-source propagation. Query
evidence retains the full request, the analytic policy and model parameters,
workload, compute/HBM/launch/collective contributions, actual calibration-anchor
identity/latency and assumptions. Two-anchor evidence retains both complete
original shapes, observed and analytic costs, residuals and the interpolation
axis/weight.

Within the compatible source, segment and branch class, calibration
orders anchors by batch-size distance. Prefill then compares total new-token
work Q before total prefix length P; a nearby prefix with a different prefill
amount must not outrank an equally sized batch with matching Q. Decode retains
its batch/P ordering. Full canonical keys break geometry ties, never observed
latency. Cold/positive-prefix and other branch guards remain in force. The
segment/phase and analytic branch gates are not a proof of equal conditional
native work, sampling or routing.

### Staged roofline

The separate opt-in policy `dsv41_native_extend_stage_roofline_v5` prices the
[same work](#quantities) as the steps of the segment (`price_steps`) for the three
segments that run a network: `decode_proposal`, `decode_target` and `prefill_target`.
Operators that depend on each other cannot overlap, so a stage takes the larger of
its compute and its HBM time, and the rooflines of the stages are added in their
order; so are their collective terms and their launch terms, which are those of the
synchronization points the other policy launches for. The estimate is the roofline,
the collective, the launch and the calibrated residual, added in this order: with
both latencies 0 and calibration `none` it is the estimate of the segment operation,
bit for bit. Any other segment is one stage under both policies. The work, the rates,
the TP check, the anchor ordering and the nonnegative residual contract are those of
`dsv41_native_region_roofline_v5`. The stages claim no per-kernel timeline.

The evidence of a staged estimate (`stage_composition`) holds the roofline of the
segment as one stage and as its stages, and the work and the terms of each stage.
The analytic base of a calibrated anchor uses the policy of the requested query.

### Opt-in uniform cached-prefill residual candidate

The staged segment model additionally accepts the explicit calibration value
`qualified_uniform_prefill_residual_v1`. It changes only estimated cached
`prefill_target` prefill work with identical per-request P/Q, complete identical
sampling recipes and eager physical rows equal to `B*Q`. The full sampling
recipe, including future output budget, topology and all other
query conditions remain exact. Prefill codecs2/3 describe the same unpadded work
on their respective small/large batch domains; original full query bytes and
every selected anchor remain in evidence.

The candidate interpolates nonnegative residuals inside the convex hull of
FIT coordinates `(logical B, per-request P, per-request Q)`, using
exact rational nonnegative weights on at most four affinely independent anchors.
Stencil selection uses geometry alone: minimum support, then batch/Q/P distance,
then coordinates. No latency or reference error selects a stencil. Conflicting
full anchor costs are refused, rather than averaged or ranked by speed.

`uniform_prefill_calibration` retains the selected coordinates and full shapes,
weights, observed costs and same-policy analytic bases. Unsupported/mixed/cold
work or an out-of-hull query retains the residual fallback and records
the calibration's refusal explicitly.
