# DeepSeek V4

DeepSeek V4 Pro uses target-only language-model forward and a TP8-prefill /
TP8-decode disaggregated path. The UMD family, the six server-module operations,
their collection and the PD byte accounting are implemented and checked on
silicon in bounded runs. A complete production PerfDB collection and a
model-accuracy result are pending. See the
[validation reports](../validation.md#sources-and-retained-material) for available validation.

## Pinned inputs

The model input is `deepseek-ai/DeepSeek-V4-Pro` at Hugging Face revision
`b5968e9190ef611bbf34a7229255be88a0e937c1`. Its architecture is
`DeepseekV4ForCausalLM`.

The first framework baseline is SGLang `0.5.17` at tag commit
`29481685462732237d80d86076d6563e1f658102`. This release contains the base V4 model, the
compression-aware memory pool, and the standalone ROCm `DeepseekV4HipRadixBackend`. A collection
run records the exact runtime build string, the image and the operator stack it measured; those
environment identities do not belong in this durable contract.

SGLang `v0.5.12` already contains the base DeepSeek V4 model and attention backend at commit
`127b9e3283f7c2a43234b852ff5c9f1796d53624`. It does not contain the later standalone
`deepseek_v4_backend_hip_radix.py`; therefore source availability at `0.5.12` is not evidence that
its kernel path matches the selected MI350X runtime.

## Canonical geometry

The UMD family label is `DEEPSEEKV4`. It is distinct from the DeepSeek-R1
`DEEPSEEK` family.

| Geometry | Value |
| --- | ---: |
| decoder layers | 61 |
| hidden size | 7168 |
| attention heads / KV heads | 128 / 1 |
| attention head dimension | 512 |
| query / output LoRA rank | 1536 / 1024 |
| indexer heads / dimension / top-k | 64 / 128 / 1024 |
| routed / shared experts | 384 / 1 |
| experts per token | 6 |
| expert intermediate size | 3072 |
| expert weight dtype | FP4 |
| maximum context | 1,048,576 |
| sliding window | 128 |
| mHC multiplicity / Sinkhorn iterations | 4 / 20 |
| declared NextN layers | 1 |

`compress_ratios` has 62 entries although `num_hidden_layers` is 61. SGLang constructs decoder
layers with `range(num_hidden_layers)` and indexes `compress_ratios[layer_id]`. The target model
therefore consumes only the first 61 entries:

- `c128`: 31 layers (`0, 1, 3, 5, ..., 59`);
- `c4`: 30 layers (`2, 4, 6, ..., 60`);
- the trailing 62nd value `0` is not a target decoder layer.

The UMD geometry must preserve the source list for provenance but derive layer groups from exactly
the first `num_hidden_layers` entries. It must reject an insufficient list and must not emit a
synthetic `c0` layer.

## Model-forward graph

Every decoder layer contains two manifold-constrained hyper-connection (mHC) half-layers:

```text
layer input
  -> mHC pre + input RMSNorm
  -> DSV4 attention (c4 or c128)
  -> mHC post
  -> mHC pre + post-attention RMSNorm
  -> shared + routed FP4 MoE
  -> mHC post
  -> next layer
```

mHC is the residual-mixing mechanism. Its `hc_*` fields do not describe an attention compression
algorithm and must not be named or modeled as HCA routing.

Every attention half-layer combines a mandatory sliding-window attention (SWA) path over the most
recent 128 tokens with one compression-specific historical path. Compressed history supplements
SWA; it does not replace it. The two concrete layer groups are:

- **c128:** SWA read/write, compressor, c128 cache/state update, combined attention over the SWA
  window and c128 history, output projection, and its surrounding mHC transition;
- **c4:** SWA read/write, compressor, C4 indexer and selected-KV metadata, c4 cache/state update,
  combined attention over the SWA window and selected c4 history, output projection, and its
  surrounding mHC transition.

Both prefill and decode use these two groups. They differ in runtime shapes, metadata, cache
updates, execution mode, and selected kernels, so prefill and decode remain separate performance
identities.

The MoE half-layer is shared by both attention groups. It contains the mHC transition, router,
shared expert, routed FP4 experts, dispatch/combine, and topology-dependent communication. Existing
DeepSeek-R1 `fused_moe` rows cannot be reused because V4 changes expert count, top-k, intermediate size,
expert dtype, and serving realization.

## Collection boundary

The collection boundary is the **serving half-layer module**. The six operations are:

- `dsv4_c128_prefill_module`
- `dsv4_c4_prefill_module`
- `dsv4_c128_decode_module`
- `dsv4_c4_decode_module`
- `dsv4_moe_prefill_module`
- `dsv4_moe_decode_module`

These names describe contract boundaries, not individual kernels. An attention module row includes
the mHC pre/post transitions, SWA index/cache read and write, compression state, and combined
attention because SGLang may fuse them across layer boundaries or overlap internal work on
alternate streams. Summing isolated SWA, compressor, indexer, attention, and mHC kernels is not the
production estimator path. Diagnostic component timings use separate identities and are never
substituted for module rows.

Each module identity includes the shape fields needed to distinguish the serving execution:

| Field | Attention prefill | Attention decode | MoE prefill/decode |
| --- | --- | --- | --- |
| batch / token count | required | required | required |
| extend or prefix length | tokens the prefill adds | tokens in the KV cache | not a query key unless measured |
| local attention heads | required | required | n/a |
| compression ratio | fixed by op (`128` or `4`) | fixed by op | n/a |
| index top-k | c4 only | c4 only | n/a |
| sliding window | fixed at `128` | fixed at `128` | n/a |
| TP / attention-DP | required | required | topology identity |
| MoE TP / EP | n/a | n/a | required |
| expert geometry / top-k | n/a | n/a | required |
| weight and cache dtype | required | required | weight dtype only |
| execution mode | eager | eager | eager |
| kernel source | dispatch-selected | dispatch-selected | dispatch-selected |

The six operations are registered for SGLang `>=0.5.17,<0.6` on MI350X and MI355X with the
full-model TP8/EP1 topology. Registration permits plan generation. A MoE query fails without its
exact row. An attention query without a row for its batch and length answers from the neighboring
rows, and the result records the lookup as `interpolated` or `extrapolated`; it fails when no row
matches the rest of its identity. No query reuses R1 MLA or `fused_moe` rows or an SOL fallback.

The attention scan must cover both sides of the SWA boundary (for example `64`, `127`, `128`, and
`129`) before expanding to long histories. This distinguishes the bounded recent-token path from
additional c4/c128 history without treating `sliding_window` as a free scan dimension.

Serving execution is eager for both prefill and decode. CUDA graph is not a
supported DeepSeek V4 Pro execution mode and is not part of its CollectPlan or PerfDB data. On
MI350X TP8, full decode graph capture reaches health and serves requests but gives no complete
per-module attribution, and both pinned `0.5.17` prefill graph backends fail. A CUDA graph mode
needs its own reviewed row identity; it cannot be inferred from eager data.

### Collection

The `server_modules` Collection of the `deepseek-v4-pro` collection adapter collects the six
operations in the [SimOpus image](../../../docker/README.md) with
`simopus collector --run`. It starts the eager TP8 SGLang server on the checkpoint named by the
`checkpoint` of the job's entry, with its trained weights or, under `--load-format dummy`, random
ones, sends one request case per run point under `torch.profiler`, and
reduces the trace of rank 0 to one `ServerAttnModule` or `MoeModule` row per served work item. The
[measurement reference](../reference/collector-measurements.md#deepseek-v4-pro) owns the request
cases, samples and reduction.

Run points are derived from the work items of the UMD CollectPlan. The plan of the family default
envelope, which `generate_collect_plan` returns without a grid, holds 89 work items in 36 request
cases; these counts are not a fixed model contract. An authored grid takes no family default and
the planner adds no point to it, so a job writes every point it collects, the long-context anchor
points included: a TP8 grid of batch 1 with prefill of 128 and 16384 tokens and decode
from 128, 9216, 16384 and 17408 tokens is 15 work items in six request cases. The Collection
serves one eager TP8 replica on one node, with one pipeline stage, attention-DP1 and MoE TP8/EP1. A work item that asks for
anything else fails before a run is registered. The layout flags of the Collection come after the
server arguments of a job, and a server whose `GET /server_info` reports another layout is
stopped before any request. CPU
planning does not establish GPU collection or native measurement qualification.

## Declarative composition

The UMD graph has layer repeats `all=61`, `c128=31` and `c4=30`. For either phase, its composition
is:

```text
31 * c128_attention_half_layer
+ 30 * c4_attention_half_layer
+ 61 * moe_half_layer
```

Every one of the 61 target decoder layers owns a `DeepseekV2MoE` module in the pinned runtime. The
composition has no communication node, because the MoE module boundary contains its
dispatch/combine communication. If topology tracing proves communication is outside the module, it
becomes an explicit forward- or layer-level node with its real multiplicity and overlap expression.
The composition has no calibrated correction factor.

MTP/DSpark is structure-changing. Although the model config declares one NextN layer, execution is
target-only and emits no draft or verify nodes. Enabling speculative decoding requires a runtime
discriminator and a trace-visible composition branch.

## PD runtime boundary

The reference platform is MI350X. A clean full-model load requires `tp=8`, so one
eight-GPU node can validate either the prefill or decode role but cannot host both roles
simultaneously. The reference PD envelope is therefore one TP8 prefill pool plus one TP8 decode
pool, requiring at least 16 GPUs (normally two eight-GPU nodes). The exact MoE TP/EP,
attention-DP, A2A backend, and transfer backend remain plan inputs that must match clean runtime
evidence before collection; unsupported combinations fail closed.

DeepSeek V4 does not use the R1 `mla_latent` transfer layout. SGLang's
`DeepSeekV4TokenToKVPool` organizes transfer buffers by compression ratio. Its contiguous transfer
order is:

1. c4 compressed KV buffers;
2. c4 indexer key-plus-scale buffers;
3. c128 compressed KV buffers;
4. heterogeneous c4 attention/indexer state;
5. the unified SWA ring as `SWA_RING`; and
6. c128 state as `C128_STATE`.

SWA is a required handoff state. In a split layout it is a separate pool. In a unified layout each
layer buffer contains an SWA-ring prefix and compressed rows; SGLang transfers the compressed
region through its contiguous-buffer list and the SWA prefix through a distinct `SWA_RING` state
component. Transfer bytes are computed from the actual per-request items and indices, not the
capacity of the preallocated pools.

The SDK computes transfer bytes from the `dsv4_unified` cache layout
(`src/simopus/sdk/estimator/disagg/dsv4_cache.py`); it never falls back to the R1 formula
`pd_kv_bytes_deepseek_mla`. For the equal-TP8 unified layout, each BF16 unified-cache row is
`512 * 2 = 1024` bytes. The six mandatory payloads are:

| Payload | Bytes |
| --- | --- |
| c4 KV | 65,536 per c4 layer per logical 256-token page |
| c4 indexer | 8,448 per c4 layer per logical page: 128 data bytes plus a 4-byte scale per compressed row |
| c128 KV | 2,048 per c128 layer per logical page |
| SWA ring | 1,024 per layer per transferred ring slot; `min(isl, 128)` slots per request |
| c4 state | A 32,768-byte attention state ring plus an 8,192-byte indexer state ring, per c4 layer per request |
| c128 state | A 262,144-byte offline state ring per c128 layer per request |

Request KV uses `ceil(isl / 256)` full logical pages; the final partial page is transferred as one
page. On ROCm without speculation, the c4 and c128 compression-state rings contain 8 and 128 rows,
and online c128 compression is disabled. NIXL addresses KV by logical page index and state by
request-state index; backend control metadata is separate from these payload-byte formulas. A
missing or unknown payload fails closed.

The UMD geometry holds the transport capability as
`kv_transfer_backends=("nixl", "mori")`, and the family-neutral dispatcher validates the requested
backend against it. The layout requires equal TP8 prefill/decode pools and TP-parallel links. Both
backends use the same six-payload byte formula. NIXL and V4 MORI latency fail closed until the
runtime supplies both measured inter-node bandwidth and fixed registration/bootstrap cost
(`kv_transfer_bandwidth_bps` and `kv_transfer_fixed_ms` of `DisaggRuntimeConfig`), or an explicit
measured total-latency override (`kv_transfer_ms_override`). A recipe cannot supply these values,
so `simopus estimator --run` fails on such a case. The estimator must not substitute the platform's
intra-node xGMI bandwidth or the generic transport fixed cost for this two-node link.

**HiSparse** is SGLang's hierarchical sparse-cache mode for long-context DSV4: the logical c4
history may be backed by host memory while a bounded physical working set remains on the GPU and is
loaded for attention. It changes allocation, memory kind, prefetch, and PD transfer behavior; it is
not the model's ordinary c4 sparse-attention algorithm. HiSparse is outside the supported runtime.
SGLang `0.5.17` requires Mooncake for DSV4 direct-to-host PD transfer, so enabling it would require a
separate transfer-backend and latency contract.

## Runtime and failure contract

The runtime is target-only and language-only. It does not enable MTP/DSpark, CP, WideEP,
multi-node execution, non-zero prefix prediction, HiSparse, or vision/multimodal paths. Geometry may
record their source fields, but runtime requests for them fail closed.

The platform, release line, exact runtime build, model revision, image digest, attention backend,
MoE realization, quantization, and topology are attributable identities. A dirty checkout may be
used for a bounded diagnostic probe but never for official data or a model-support claim.

## Silicon evidence

Both runs used the pinned model and the SGLang `0.5.17` image. Latency, profiler-duration, and
numerical evidence must be collected while all allocated GPUs are exclusively idle before the run;
a trace captured while an unrelated workload owns any target GPU is diagnostic-only.

**Module contract, exclusive-idle MI350X:**

- TP8 prefill and decode roles each loaded the full model, initialized eight matching V4 cache
  pools and NIXL/UCX managers, passed health checks, and cleaned up to no KFD processes;
- isolated 127-, 128-, and 129-token requests produced eight-rank traces with the expected 31
  c128 layers, 30 c4 layers, 61 SWA writes, mHC, FP4 MoE, indexer, compressed-attention, and
  collective families;
- five unprofiled repetitions had median end-to-end latencies of 324.64, 325.32, and 326.70 ms,
  respectively, with no SWA-boundary discontinuity;
- the representative TP0 trace contained complete `MQALayer_<id>` and `DeepseekV2MoE_<id>` spans
  for every layer. Steady-state median attention half-layer times were 1.50 ms for c128 prefill,
  2.09 ms for c4 prefill, 1.27 ms for c128 decode, and 1.88 ms for c4 decode. MoE medians
  were 1.27 ms for prefill and 1.22 ms for decode. First-use outliers remain diagnostic and
  are not substituted for steady-state module rows;
- nested compressor, indexer, SWA, mHC, attention-backend, MoE, and communication spans confirmed
  the decomposition, but their inclusive times are not additive and therefore do not replace the
  serving half-layer boundary; and
- the independent PyTorch SWA-plus-c4/c128 reference matrix passed all four extend/decode cases at
  `atol=rtol=5e-2`; the pinned compressor-state and indexer suites additionally passed 100 tests
  and 16 subtests.

**PD integration, two-node MI355X, one TP8 prefill pool plus one TP8 decode pool:**

- both role servers initialized eight matching V4 cache pools and NIXL/UCX managers and passed
  health checks;
- the family-neutral PD router registered both workers and used the independent V4 bootstrap
  service and private IPv4 fabric for every NIXL endpoint;
- a 129-token target-only request returned HTTP 200 with four decode tokens, a length finish,
  no request retractions, and 4.74 seconds end-to-end latency;
- both prefill and decode `/generate` calls returned HTTP 200, and the successful run contained
  no `NIXL_ERR_BACKEND` or unreachable-destination errors; and
- cleanup removed every run-owned container and both nodes returned to zero KFD processes.

This is integration evidence. The complete MI350X collection, isolated model-forward evaluation
and end-to-end PD serving evaluation have not been done.
