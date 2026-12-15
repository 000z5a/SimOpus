# Model resource and memory-budget contract

The resource model estimates analytically where a model's weights and caches
are stored and how many cache tokens fit a declared memory budget. It needs no
PerfDB, accelerator library or serving-framework installation, and it is
independent of latency prediction. It does not claim measured allocation accuracy or
exact runtime OOM prediction.

## Ownership and scope

The canonical Hugging Face configuration is the source of structural tensor shapes.
`sdk/estimator/resources/inventory.py` uses the architecture-to-family classification
to select a structural layout builder under `sdk/estimator/resources/layouts/`. These builders
describe dense, MLA, hybrid and compressed layouts; multiple model families can share
one layout. Quantized storage rules belong to `sdk/estimator/resources/storage.py`.
There is no second model registry or copy of performance geometry: performance
shape overrides such as `simopus.ffn_intermediate_size` never change resident weight shapes.

The resource inventory owns logical tensor storage, quantization metadata, aliases, and declared
TP/EP/PP placement and per-rank runtime scratch coefficients. Budget policy owns the static-memory
fraction and selects either an explicit runtime reserve or automatic runtime accounting.
SGLang owns native cache allocation, request scheduling, eviction, and the running process topology.
Consumers must distinguish their target topology from their simulation process topology.

### Automatic Estimator advisory

`sdk/estimator/backend/memory_advisory.py` joins high-level static and PD requests
to this API. UMD construction retains the selected configuration path as
`UMDStaticModel.model_config_path`; the advisory builds its inventory from that
file, never from calibrated performance geometry or a second model preset. The
target model's PerfDB system spec supplies `gpu.hbm_capacity_bytes`. Resource
code remains independent of PerfDB and costs.

The default check is a storage lower bound: full nominal HBM, zero runtime
reserve and one-token KV pages. It checks resident/fixed bytes first, then KV
capacity for the declared concurrent histories. The first output token belongs
to prefill, so a complete request needs `ISL + max(OSL-1, 0)` cached positions.
Prefill-only checks use the existing prefill admission width, not queued batch
size; a declared shared prefix is charged once. PD pools are checked separately
per worker/rank, without multiplying device capacity by worker count.

Only the exact resource TP/EP/PP mapping is accepted: attention-DP and mismatched
MoE groups are reported as unchecked. Missing hardware capacity, an unavailable
source configuration, unsupported storage and required state/SWA pool inputs
also produce an unchecked diagnostic. No layout or pool settings are guessed.
Budgets are bounded and reused within a backend instance; duplicate diagnostics
are suppressed there. No check runs in per-token operator queries.

Warnings continue the theoretical cost estimate and do not change latency,
throughput, serialized result fields or data-source policy. A missing warning is
not a feasibility certificate: workspace, draft/MTP, repacking, runtime page
rounding and other allocations remain excluded. The advisory does not cover
low-level forward calls or the Simulator's native allocator.

Family builders cover dense GQA, ordinary MLA/MoE, DSA index pools, GQA/GDN and
MLA/KDA hybrid decoders, and explicit offline AMD compressed-attention presets.
Storage includes plain BF16/FP16/FP32, FP8 block/tensor recipes, and supported
MXFP4 group32 packing. Composite configurations retain their canonical text
structure and inherited quantization recipe. The only scope is
`decoder_backbone`: visual modules and encoder forwards are excluded. Requesting
complete multimodal scope (`language_model_only=False`) fails with
`resource_scope_unsupported` rather than returning a text-only estimate.
Text-side Engram tables remain resident.

Model IDs do not select byte formulas. Builders emit resident tensors, token-growing
cache block costs, fixed pool/state charges, and runtime coefficients. Recurrent
slots and capped SWA/request pools require explicit bounds. Zero-slope fixed pools
reuse the same budget engine; a stage with no token KV reports an unconstrained
per-stage token capacity unless its fixed charges exceed budget or the policy declares
capacity-dependent auxiliary storage.

Runtime graph capture and kernel-specific workspace, allocator fragmentation, loading temporaries, optional MTP/draft models,
and backend-specific repacking or derived weights are outside the logical decoder inventory.
They require explicit reserve, automatic-policy extra overhead, or additional declared allocations. A result describes whether the
declared inventory fits a declared budget; it is not a silicon capacity certificate.

## Public entry points

The public facade exports these entry points lazily:

```python
build_model_resources(
    model_id,
    *,
    topology,
    kv_cache_dtype,
    kv_page_size=1,
    shared_expert_tp_size=None,
    path=None,
    config_dir=None,
    revision=None,
    options=None,
)
estimate_memory_budget(resources, *, device_capacity_bytes, policy)
load_memory_parameters(path, parameter_set_id, target_runtime, requested_domain, policy)
```

Building resolves the file through the model-config loader and records its source path in
`config_source`.
A configuration has two revisions in its provenance. `requested_revision` is what the
caller asked for. `verified_revision` is the full commit the source metadata of the
configuration records for this model and file: its download sidecar (`revision`) or its
entry in the bundled manifest (`source_revision`). It is null when neither records a
full commit, and a request never fills it in. Source metadata names a model, a file and
a revision. Two records that name different commits, or a
request that differs from the recorded commit, are refused.
No download occurs.

## Common values

All resource contracts use schema version 1 and strict, canonical JSON serialization. Integers
reject booleans; byte counts and ranks are exact integers. Missing/unknown fields, duplicate
tensor names/rank placements, incompatible aliases, invalid shapes, and unsupported storage fail.

- `ResourceTopology(tp_size=1, ep_size=1, pp_size=1)`: positive integers; TP must be divisible
  by EP. EP partitions the TP world rather than multiplying its GPU count. There are `tp * pp`
  ranks, numbered `pp_rank * tp_size + tp_rank`. DP/CP placement is not inferred.
- `ResourceBuildOptions`: explicit cache realization, state/request/SWA bounds, state dtype,
  and language-model scope. Counts exclude allocator padding. Required inputs are never guessed.
- `TensorStorage(format, data_dtype, block_shape=(), scale_dtype=None)`: `plain`, `fp8_block`,
  `fp8_tensor`, or `mxfp4_group` (packed FP4, group32 uint8 scales). FP8 scale storage is explicit, not inferred from activation dtype. Block
  scales are counted after local sharding; batched expert matrices each own their scales.
- `TensorPlacement(rank_id, tp_rank, pp_rank, local_shape)`: actual logical local shape after
  declared head replication, sharding, and padding.
- `ResourceTensor(name, role, global_shape, storage, placements, alias_group=None)`: one
  structural tensor with all resident placements. Same-rank compatible aliases count once;
  physical copies on different ranks still consume storage.
- `CacheAllocation(name, layout, rank_id, bytes_per_block, tokens_per_block, fixed_bytes=0)`:
  declared cache allocation units, separate from KV-transfer payloads. Zero bytes per block
  declares a fixed-only pool; a replica needs at least one token-growing pool. The engine can sum
  multiple allocations and fixed state on a rank. Builders must match a declared storage
  layout instead of treating transfer bytes as allocator bytes.
- `ResourceProvenance(config_source, requested_revision, verified_revision,
  simopus_version, simopus_revision, layout_id)`: nullable revisions remain visibly unknown.
- `ModelResources(model_id, architecture, family, topology, tensors, cache_allocations,
  provenance, scope="decoder_backbone", runtime_allocations=())`: validated inventory.
- `RuntimeAllocation`: per-rank single-layer activation elements, routing/scale workspace bytes,
  and gathered logits elements per token, with formula identity `decoder_runtime_v1`. Optional
  persistent elements per token describe cross-layer banks that also survive the logits phase.
- `RuntimeMemoryPolicy`: explicit forward/logit token bounds and activation dtype, plus overridable
  framework, communication, and extra overhead allowances and the optional
  `cache_auxiliary_bytes_per_token`. Its scratch model takes the peak of
  sequential decoder/logit phases, never multiplies transient storage by decoder layer count, and
  never assumes evenly balanced EP token routing.
- `MemoryBudgetPolicy(mem_fraction_static, runtime_reserve_bytes=None, runtime=None)`: the
  fraction must be finite in `(0, 1]`; select a nonnegative explicit reserve or automatic runtime.
- `RankMemoryBudget`: capacity, static budget, resident payload, runtime reserve, fixed cache
  allocation, available variable-cache bytes, and page-aligned logical token capacity per rank.
- `MemoryBudgetEstimate`: policy, rank breakdown, minimum logical capacity, limiting ranks,
  and status `fits_declared_budget` or `over_budget`.

Automatic mode records a `RuntimeMemoryBreakdown` in each rank budget; the deducted runtime
reserve is exactly its component sum. Its defaults and buffer estimates are heuristic
assumptions, not measured GPU costs. The
[reference](../reference/resource-budget.md) owns the formulas, the
defaults and the cache auxiliary slope. Budget deserialization recomputes the complete result
against its inventory and policy.

The engine uses integer bytes, charges all resident experts, and solves page-aligned capacity
from declared cache block costs. It never uses active top-k expert count as a weight
multiplier or total weight divided uniformly by pipeline stages. An over-budget estimate is
returned with zero token capacity; integrations must reject it before publishing a usable
simulation capacity.

## Family placement

Dense GQA uses query-head dimensions from canonical fields. KV heads can be replicated when TP
exceeds the KV-head count, only for valid head layouts. Qwen-specific Q/K normalization and QKV
bias are architecture features. Tied embeddings share storage within a rank; separate first/last
pipeline stages contain separate physical copies.

MLA low-rank A projections and norms are replicated; head projections are tensor-sharded. MoE
accounts for every local routed expert and its scale tensors. Shared experts default to global TP
placement; `shared_expert_tp_size` explicitly selects another supported subdivision. Fused shared
slots and unknown expert layouts are not silently substituted.

Pipeline stages follow the declared contiguous decoder-layer split, including remainder layers
and embedding/head ownership. The smallest per-rank cache capacity limits the replica.

## Runtime integration

Resource analysis uses model descriptions and declared capacities. It does not
load a serving runtime, initialize GPU libraries or read measured operation costs.

An SGLang integration uses the resource SDK through its public contracts. An explicit
`max_total_tokens` has priority over the automatic capacity, which uses the target topology
and budget policy.
An analytical budget and a measured allocation have different scopes; compare
them only for the same runtime, model and placement.

## Measurements improve formulas and system parameters

The normal budget path uses structural formulas and explicit runtime/system parameters. It does
not require a measured profile for each model or deployment. Measurements should first correct
the term that explains the allocation: resident tensors and cache layouts belong to the inventory;
buffer lifetimes, activation elements, and workspace growth belong to the runtime formula;
framework and communication allowances belong to the existing policy parameters.

Keep coefficients tied to a mechanism and its relevant dimensions, such as token count, local
width, routing, or parallelism. Do not multiply weights or KV payload by an unexplained total-memory
factor. A residual from one checkpoint is not a GPU-wide framework allowance. Unresolved graph,
repacking, or allocator costs remain an explicit extra allowance until their cause is established.

Promoting measured coefficients or system defaults requires independent heldout validation over
the dimensions the parameter is intended to cover. Preserve the exact raw measurement identities,
fit inputs, units, formula revision, and validation boundaries with the evidence; model evaluation
outside that measured scope remains an estimate. Formula evaluation does not require exhaustive
GPU measurements of every supported configuration.

Optional `memory_parameters.json` stores named parameter sets that `load_memory_parameters`
selects explicitly by `parameter_set_id`. Each set supplies the framework, communication
and extra allowances plus the cache auxiliary slope, with runtime identity, family/workload
applicability, disjoint fit/holdout run references and metrics. There is no automatic discovery,
preset selection or default promotion. Applicability is family-scoped rather than
checkpoint-scoped: the loader does not inspect `ModelResources`, so the caller must bind the
request to its actual inventory/runtime and enforce evidence restrictions such as EP1/PP1,
cache implementation, backend flags or graph implementation. Passing the loader does not
establish measured accuracy for another checkpoint, cache capacity or option. The
[reference](../reference/resource-budget.md) describes the call and
its checks.

Exact memory profiles remain an opt-in diagnostic and regression mechanism; normal SDK and
simulator capacity estimation must not acquire a profile-file or GPU-fingerprint dependency.
The recorded MI355X reserves are bounded experimental results, not general system defaults.
The [reference](../reference/resource-budget.md) owns the
profile interface.
