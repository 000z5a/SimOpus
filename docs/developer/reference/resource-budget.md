# Model resources and memory budgets

The resource API of `simopus.sdk` builds an analytical inventory of decoder weights and cache
allocations and checks it against a memory budget. It needs the base package only: no
PerfDB, torch or serving framework.

The inventory describes declared logical storage and placement. The budget checks whether that
inventory fits the capacity and reserve supplied by the caller. It does not predict model-forward
latency, certify a runtime allocation, or guarantee that a serving process will avoid OOM.
The [resource-model contract](../architecture/resource-model.md) owns layout and serialization rules.

## Estimate a decoder budget

```python
from simopus.sdk import (
    MemoryBudgetPolicy,
    ResourceTopology,
    RuntimeMemoryPolicy,
    build_model_resources,
    estimate_memory_budget,
)

resources = build_model_resources(
    "deepseek-ai/DeepSeek-R1",
    topology=ResourceTopology(tp_size=8, ep_size=2, pp_size=1),
    kv_cache_dtype="bfloat16",
    kv_page_size=16,
)

# Capacity and forward limits are explicit inputs, not measured values.
budget = estimate_memory_budget(
    resources,
    device_capacity_bytes=288 * (1 << 30),
    policy=MemoryBudgetPolicy(
        mem_fraction_static=0.8,
        runtime=RuntimeMemoryPolicy(max_num_tokens=8192, max_logit_tokens=256),
    ),
)

if budget.status == "over_budget":
    raise RuntimeError("The declared inventory exceeds the declared memory budget")

print(resources.provenance.config_source)
print(budget.max_cache_tokens, budget.limiting_ranks)
for rank in budget.ranks:
    print(
        rank.rank_id,
        rank.resident_data_bytes,
        rank.resident_metadata_bytes,
        rank.available_cache_bytes,
        rank.max_cache_tokens,
        rank.runtime_memory.to_dict(),
    )
```

`budget.status` is `fits_declared_budget` or `over_budget`.
The topology contains `tp_size * pp_size` ranks. EP partitions the TP world and does not multiply
the rank count. `tp_size` must be divisible by `ep_size`. Pipeline stages own their declared
contiguous layer ranges and embedding/head placements; the engine does not divide total weights
uniformly by the number of stages. `max_cache_tokens` is the smallest page-aligned token capacity
across ranks, and `limiting_ranks` identifies the ranks attaining that capacity.

To compare an FP8 KV budget, keep the R1 placement and change the cache dtype:

```python
resources = build_model_resources(
    "deepseek-ai/DeepSeek-R1",
    topology=ResourceTopology(tp_size=8, ep_size=2),
    kv_cache_dtype="fp8",
    kv_page_size=1,
)
```

All resident routed experts contribute to the weight inventory. Active experts per token affect
computation, not the number of weights stored. Shared experts use global TP placement by default;
`shared_expert_tp_size` selects a supported alternative subdivision explicitly.

## Automatic runtime budget

`RuntimeMemoryPolicy` enables a small analytical scratch model alongside resident weights and KV.
The family builder derives per-rank coefficients from the same canonical configuration and local
shapes. It estimates the peak of a decoder layer's attention and FFN/MoE scratch, including routing
scores and supported FP8 input scales, then compares that peak with FP32 gathered logits. Temporary
scratch is not multiplied by the number of decoder layers. Kimi attention-residual banks
are persistent per-forward storage and are charged separately through both phases. MoE routing buffers use top-k and do not
assume balanced EP routing; resident weights still include all experts.

`max_num_tokens` is the largest number of tokens processed in one forward/chunk **per rank**, not
the KV pool capacity or the sum of tokens in all queued requests. `max_logit_tokens` bounds logits
rows in that forward and must be positive and no larger than `max_num_tokens`. When omitted, it
uses the forward-token bound, a conservative choice for engines that only produce selected logits.
`activation_dtype` defaults to BF16 and accepts FP16 or FP32; weight and KV quantization do not
implicitly quantize activations.

Automatic runtime bytes at logical cache capacity `N` are:

```text
base_runtime_bytes =
  max(forward_tokens * (activation_elements * activation_dtype_bytes + workspace_bytes),
      logit_tokens * gathered_vocab_elements * 4)
+ forward_tokens * persistent_elements * activation_dtype_bytes
+ framework_overhead_bytes + communication_overhead_bytes + extra_overhead_bytes

runtime_bytes(N) = base_runtime_bytes + N * cache_auxiliary_bytes_per_token
```

`cache_auxiliary_bytes_per_token` defaults to zero and accepts nonnegative integer bytes per rank
per logical cache token. It describes runtime auxiliary storage that grows with allocated cache
capacity, separately from KV payload and forward-token scratch. With common cache alignment `A`
and complete KV payload `K` bytes per `A` tokens, the engine jointly solves the following when
the denominator is positive:

```text
remaining = max(0, static_budget - resident_bytes - fixed_cache_bytes - base_runtime_bytes)
N = A * floor(remaining / (K + A * cache_auxiliary_bytes_per_token))
```

Each rank records its solved `N * slope` in `runtime_memory.cache_auxiliary_bytes`; the minimum
rank capacity limits the replica. A nonzero slope has the formula identity
`decoder_runtime_v2`; a zero slope has `decoder_runtime_v1`, and its zero-valued fields are
omitted from the serialized form. No slope is inferred or selected automatically.

The default framework allowance is 1.4 GiB.
The default communication allowance is 256 MiB per rank in a multi-rank topology and zero in a
single-rank topology. These are visible, overridable heuristic reserves, not measured AMD GPU
constants. `extra_overhead_bytes` defaults to zero and can cover graph capture, backend repacking,
kernel-specific workspaces, or an additional safety margin. Each rank reports these components in
`runtime_memory`; its component sum equals the deducted runtime reserve.

The scratch coefficients assume sequential layers and buffer reuse. Materialized attention-score
matrices, overlapping pipeline microbatches, and retained graph buffers need an explicit extra
allowance or the explicit-reserve mode; they are not inferred from model dimensions alone.

The explicit mode performs no automatic scratch deduction:

```python
policy = MemoryBudgetPolicy(mem_fraction_static=0.8, runtime_reserve_bytes=2 * (1 << 30))
```

Choose automatic `runtime` or explicit `runtime_reserve_bytes`; supplying both, or neither,
is an error. An inventory without runtime coefficients (`runtime_allocations`) works in
explicit mode only; automatic mode rejects it with `unsupported_runtime_memory`.

## Inputs and provenance

`build_model_resources(model_id, *, topology, kv_cache_dtype, kv_page_size=1,
shared_expert_tp_size=None, path=None, config_dir=None, revision=None, options=None)` loads an existing canonical
Hugging Face configuration. `path` selects a specific configuration file; `config_dir` selects a
directory using SimOpus's model filename convention. Without either, the loader uses the
directory that `SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR` names and, without that variable, packaged
model resources. It never downloads a missing configuration implicitly.

The inventory uses structural fields from the configuration. Performance-only `simopus`
overrides do not resize resident weights. Its provenance records the configuration source,
layout identity, SimOpus version/revision, and the requested and recorded model revisions
(`requested_revision`, `verified_revision`). The recorded
revision is the one the configuration's download sidecar or manifest entry names; it is null
when there is neither or when the named value is not a full 40-character commit (a manifest
entry of `main`, for example), and a requested revision does not replace it. A requested revision
that differs from the recorded one raises `config_identity_mismatch`.

`estimate_memory_budget(resources, *, device_capacity_bytes, policy)` accepts a single positive
integer capacity for every rank or a complete sequence in rank order. Byte counts reject booleans
and fractional values. `MemoryBudgetPolicy` requires an explicit finite `mem_fraction_static` in
`(0, 1]` and either a nonnegative integer `runtime_reserve_bytes` or a `RuntimeMemoryPolicy`.

Each rank reports the static budget, resident tensor payload and quantization metadata, runtime
reserve, fixed cache state, remaining variable-cache bytes, and page-aligned logical token capacity.
An over-budget result has status `over_budget` and zero logical token capacity. Consumers must check
status before using the capacity to configure a simulator.

## Inventory contracts

The public value types are `ResourceBuildOptions`, `ResourceTopology`, `TensorStorage`, `TensorPlacement`, `ResourceTensor`,
`CacheAllocation`, `ResourceProvenance`, `ModelResources`, `RuntimeAllocation`,
`RuntimeMemoryPolicy`, `RuntimeMemoryBreakdown`, `MemoryBudgetPolicy`, `RankMemoryBudget`,
`MemoryBudgetEstimate`, and `MemoryCalibrationProfile`.
`ResourceError` reports unsupported or invalid inputs.

`TensorStorage` distinguishes plain, FP8 block/tensor, and packed MXFP4 group32 storage, with
scale storage explicit. MXFP4 requires local matrix columns divisible by 32 and uint8 scales.
Local FP8 block scales are counted after sharding, including each local expert matrix. Compatible
aliases share storage on the same rank; copies on separate ranks remain separate allocations.
`CacheAllocation` describes allocator block costs and fixed state, rather than KV-transfer bytes.

Contracts expose strict `to_dict()` / `from_dict()` serialization with schema version 1.
`MemoryBudgetEstimate.from_dict(payload, resources=resources)` recomputes the estimate
from `resources` and rejects a payload that differs. Unknown fields, malformed shapes or ranks,
incompatible aliases, and inconsistent derived values are rejected.

## Optional runtime parameters

Normal use calls the formulas above with explicit policy parameters. The
[parameter ownership and promotion rules](../architecture/resource-model.md#measurements-improve-formulas-and-system-parameters)
define how GPU measurements improve those formulas and system allowances.
`load_memory_parameters(path, parameter_set_id, target_runtime, requested_domain, policy)`
optionally loads one entry, selected by its name, from a reviewed
`memory_parameters.json` artifact. It replaces framework, communication, extra and cache
auxiliary allowances in an automatic policy while preserving its fraction, token bounds and dtype:

```python
from simopus.sdk import load_memory_parameters

policy = load_memory_parameters(
    parameters_path,
    parameter_set_id=selected_parameter_set_id,
    target_runtime=observed_target_runtime,
    requested_domain=actual_requested_domain,
    policy=base_automatic_policy,
)
budget = estimate_memory_budget(
    resources, device_capacity_bytes=physical_hbm_bytes, policy=policy
)
```

The caller supplies independently observed runtime identity and actual workload/domain values.
The loader validates the document, finds the entry named by `parameter_set_id`, and checks its
runtime identity and declared family/workload applicability, without requiring a
checkpoint-specific profile. It does not inspect the inventory or enforce options
absent from its schema, such as EP/PP, cache implementation and backend flags; callers must enforce
the reviewed restrictions. See [memory schemas](schemas.md#memory-parameters-and-diagnostic-profiles)
for exact fields. Evaluation at unmeasured configurations remains an analytical estimate, and
loading parameters does not change global defaults or establish new GPU validation.

## Optional measured runtime reserve

The exact-profile interface replays diagnostic evidence. Automatic capacity estimation does
not need it, and it supplies no global defaults and establishes no GPU accuracy. Calibration
schema v1 rejects a nonzero cache auxiliary slope because its residual fitting assumes a
capacity-independent reserve.

`build_memory_calibration_profile` and `load_memory_calibration` are pure CPU SDK
APIs. SimOpus ships no producer of the observations a profile is built from: the
caller measures them on the native runtime and supplies them as samples. Follow the
[resource model](../architecture/resource-model.md#measurements-improve-formulas-and-system-parameters)
when using measurements to change formulas or parameters.

An operator verifies the inventory before building a profile from
the complete samples, a passed `RunIdentity`, exact runtime identity, bounded
domain, automatic base policy and explicit margin. The profile records its inputs,
rank accounting and derived extra reserve. Packing or pool accounting errors must
be corrected in the inventory rather than absorbed into that reserve.

Profiles use the envelope `{"schema_version": 1, "profiles": [...]}` in a
`memory_calibration.json` file. `profile_id` is the name the caller gives a profile; it is
unique within the document. The caller passes the file's path and a `profile_id` to
`load_memory_calibration`, which validates the JSON and selects that profile. The
PerfDB does not store memory calibration, and memory-only data does not establish
latency measurements or model-ready prediction data.

```python
from simopus.sdk import load_memory_calibration

policy = load_memory_calibration(
    calibration_path,
    profile_id=selected_profile_id,
    resources=resources,
    target_runtime=exact_target_runtime,
    requested_domain=bounded_request,
)
budget = estimate_memory_budget(
    resources, device_capacity_bytes=physical_hbm_bytes, policy=policy
)
```

The loader rejects a profile whose model, revision, topology, layout or per-rank
accounting differs from `resources`, a different runtime or graph configuration,
and a wider requested domain. It returns the ordinary automatic
`MemoryBudgetPolicy` with the profile's `extra_overhead_bytes`; it does not change
global defaults. Callers must also cap a proposed native KV capacity to the
profile's validated range. Applying the policy alone does not enforce that cap
inside `estimate_memory_budget`. Eager evidence cannot authorize graph execution.

## Supported scope and limitations

All fourteen models in the default support registry have an automatic **text-decoder** budget
for the realizations below. `ModelResources.scope` is `decoder_backbone`, including
text-side auxiliary tensors and V4.1 GPU Engram tables. Visual weights/projectors
and encoder forwards are excluded. `ResourceBuildOptions.language_model_only`
defaults to `True`; `False` raises `resource_scope_unsupported` in this first scope.

| Structure / registry models | Required options | Cache realization |
| --- | --- | --- |
| Qwen3-32B FP8; R1; R1-0528 MXFP4 | none | raw GQA / MLA, caller-selected cache dtype/page |
| V3.2; GLM-5.2; GLM-5.2 MXFP4; GLM-5.3 | none for raw; `cache_layout="dsa_scaled_fp8"` for scaled FP8 | main MLA plus replicated index-K on full indexer layers |
| Qwen3.5-397B-A17B; Qwen3.8-2.4T-A95B Quark MXFP4; Kimi-K3 | `state_slots` | raw full-attention KV plus recurrent state slots |
| GLM-5.3-Flash | `state_slots`, `max_running_requests`; `kv_page_size` a multiple of `index_kpool` | raw MLA latent KV on DSA layers, KDA state slots, pooled index-K with per-request tails |
| Qwen3.8-Flash-Next | `state_slots` | `hybrid_qsa_gdn_paged`: full-attention KV with the compressed QSA index keys, plus per slot the GDN state, the pending index keys and the n-gram history |
| V4-Pro | `cache_layout="v4_paged_fp8"`, `max_running_requests`, `swa_token_capacity`; `kv_cache_dtype="fp8"`; `kv_page_size` a multiple of 128 | offline paged AMD FP8, ordinary FP8 index-K |
| V4.1-Flash | `cache_layout="v41_paged_fp8"`, `max_running_requests`, `swa_token_capacity`; `kv_cache_dtype="fp8"`; `kv_page_size` a multiple of 128 | offline AMD paged FP8 SWA, FP4 compressed KV/index-K, PP=1 |

These are resource-accounting realizations, not measured accuracy claims or latency
support guarantees. Unknown quantization recipes, missing bounds, invalid layer
partitions, or unsupported placement/layout combinations raise typed errors.
MXFP4 and FP8 selection honor module exclusions. An FP8 `modules_to_not_convert`
entry matches whole segments of the dotted module path, including the path of an
expert bank declared FP4 by `expert_dtype`. Partial exclusions inside fused modules
remain a limitation. For example, the budget can assign different precisions to Q,
K and V when SGLang rejects that fused projection. An exclusion naming one expert's
projection can leave the budget at FP4 when SGLang skips quantizing the whole bank.
Only identical expert recipes may
share an aggregate expert inventory. V4.1 compressed pools count owner layers once.
Quantization rules match the checkpoint's module namespace, including the
`model.language_model` prefix used by conditional Qwen3.5 checkpoints; canonical
resource tensor names stay unchanged. Excluded modules retain their declared
unquantized storage rather than inheriting the expert quantization recipe.

`state_slots` is the usable recurrent/checkpoint pool capacity, **not necessarily**
concurrent requests. Prefix caching and checkpoints can require multiple slots per
request. The builder adds a dummy slot. `max_running_requests` is a usable concurrent
request bound for compressed state and for the unfinished pooled index groups of GLM-5.3-Flash;
the native padding is added separately.
`swa_token_capacity` is a fixed, page-aligned capped SWA pool supplied by the caller;
SimOpus does not derive its serving eviction/prefill capacity policy.
`state_dtype` defaults to FP32, with FP16/BF16 available where the declared layout
supports them. Hybrid conv state follows model dtype; recurrent state follows this
explicit setting. V4.1 pair state remains FP32.

```python
from simopus.sdk import ResourceBuildOptions

resources = build_model_resources(
    "moonshotai/Kimi-K3",
    topology=ResourceTopology(tp_size=8, ep_size=1),
    kv_cache_dtype="bfloat16",
    kv_page_size=16,
    options=ResourceBuildOptions(state_slots=32),
)
```

The common engine deducts fixed pools before solving page-aligned token capacity.
For a hybrid PP stage with no full-attention KV, per-rank `max_cache_tokens` is
`None` when fixed charges fit and the cache auxiliary slope is zero; a nonzero auxiliary slope
can constrain this stage even without token-growing KV.
A fixed-budget shortfall reports zero and makes the replica `over_budget`.
At least one token-growing pool is required to define a replica's token capacity.

DSA materialized score matrices and backend-specific indexer workspace require
explicit `extra_overhead_bytes` or manual reserve. Forward-token bounds alone do
not determine the accumulated context/key columns. Compressed presets include
declared rotary resident buffers, page alignment/padding, and offline compressor
state; they do not cover online, unified-ring, experimental indexer, CP, MTP, or
alternative repacking paths. Choose a reserve appropriate to the selected runtime.

The decoder inventory excludes optional MTP/draft models, runtime graphs, kernel-specific workspaces, allocator
fragmentation, loading temporaries, and backend-specific repacking or derived weights. Account for
these through explicit reserve or additional declared allocations. Checkpoint file size and tensor
payload size are not interchangeable with serving-process VRAM usage.

Automatic scratch and default reserves are analytical heuristics, not calibrated allocation results.
Actual allocation comparisons require separate evidence with the exact serving runtime and scope.
The resource API does not alter scheduling, cache eviction, or the running process topology.

## Validation

Every default registry model needs a decoder budget for its documented realization;
missing bounds and unsupported layouts must fail with typed reasons.

Before changing formulas, record the source revision, tensor shapes, storage
types, placement and cache owners. Derive expected bytes independently of the
implementation. Check import isolation in a fresh process and an installation
of the base wheel: resource analysis loads no Torch, SGLang, PerfDB,
prediction operation or Parquet dependency.
