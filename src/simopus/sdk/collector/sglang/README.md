# SGLang mechanics

This package holds the SGLang-specific mechanics of collection: how a kernel, a
module, a rank group or a resident Engine of SGLang is built and driven so that
the measured call is **the operator path SGLang serving uses**. It belongs to
the implementation layer: nothing here names a model or decides what is
collected. A Collection (`simopus/sdk/collector/adapters/`) chooses a builder or
fixture from this package by its import path and supplies the model-specific
choices.

```python
Collection(
    name="gemm",
    ops=("gemm",),
    task=SimpleTask(
        builder="simopus.sdk.collector.sglang.gemm.gemm_kernels:prepare_gemm",
        requirements="simopus.sdk.collector.sglang.requirements:gemm_memory",
        spread=True,
        isolate_sources=True,
    ),
    timer=SimpleTimer("perf_counter"),
    regions=(Region.around("kernel", Call("kernel")),),
    passes=(Pass("main", warmups=16, repetitions=160, rounds=5),),
    schedule=_gemm_schedule,
    reduce=reduce_gemm,
)
```

The task calls what the builder prepared and the timer records the regions.
The reduction of the Collection, a function of its collection adapter's module, turns the
records into row objects of the PerfDB row classes and the session stores
them. No module of this package writes to the PerfDB, aggregates samples or
produces rows. A builder may record facts a reduction reads, such as
`moe_default_kernel_config`.

## Builders and fixtures

A **builder** is `builder(inputs, fixture)`: it turns the inputs of one run
point into a `Prepared` target (`simopus.sdk.collector.tasks.simple`): the
callables the task calls by name, an untimed `setup`, a GPU `sync` function, a
`close` that releases what was allocated, optional `facts`, and whether the
callables are captured into a CUDA graph. A **fixture** is `fixture(context)`:
an object built once when the task starts and handed to every builder call, such
as a model runner or a rank group. Builders are named by path, so declaring a Collection
imports no GPU code.

| Builder or fixture | Module | What the measured call is |
| --- | --- | --- |
| `prepare_gemm` | `gemm/gemm_kernels.py` | One GEMM through the `quant_method.apply()` path SGLang linear layers use; `fp8_block` uses the direct AITER block-scale kernel of `gemm/fp8_block_kernel_bench.py`. With `exec_mode` `cuda_graph` the GEMM is captured into a CUDA graph |
| `prepare_ffn_block` | `moe/ffn_block.py` | A dense MLP block: gate, up and down projections as one target |
| `prepare_fused_moe` | `moe/fused_moe_bench.py` | Fused MoE through `FusedMoE` and AITER, the kernel serving runs, with unquantized BF16, block-FP8 or MXFP4 weights (`moe/moe_aiter_bench.py` builds the layer of the planned precision; `moe/moe_routing.py` prepares routing scores or rank-local top-k inputs). Captured into a CUDA graph unless `exec_mode` is `eager` |
| `prepare_attn_prefill`, `prepare_attn_decode` | `attention/attn_kernels.py` | Dense (MHA/GQA) attention through SGLang's `RadixAttention` on the prefill and decode paths, on the mocks of `attention/_attn_mocks.py` |
| `module_runner` (fixture) | `attention/mla_module_bench.py` | A dummy-weight SGLang `ModelRunner` built in a fresh worker for each run point. The collection adapter supplies the configuration rewrite, `ServerArgs` fields and load hooks |
| `prepare_prefill`, `prepare_decode`, `prepare_extend`, `prepare_ragged_extend` | `attention/mla_module_silicon.py` | One attention module of the loaded runner: prefill, decode over a history, and extending a cached prefix |
| `rank_group` (fixture), `prepare_allreduce` | `comm_hooks.py` | An all-reduce through SGLang's tensor-parallel group, in a `torchrun` rank group |
| `latent_moe_group` (fixture), `prepare_latent_moe` | `moe/kimik3_latent_moe_bench.py` | SGLang's complete LatentMoE module in a rank group |
| `open_decode_graphs`, `prepare_decode` | `moe/kimik3_decode_bench.py` | Decode steps of the full model of a checkpoint in a rank group, replayed from the captured decode graphs; the checkpoint is the collection option `checkpoint` |
| `calibration_points`, `prepare_add_rmsnorm` | `calibration/estimator_probe.py` | The estimator calibration probe: one fused add + RMSNorm on a model-sized tensor |
| `prompt_tokenizer` (fixture), `prepare_server_prompt` | `server_prompt.py` | What a server does with the prompts of a batch before its scheduler sees their requests: the decoding and the checks of the request body in the application of SGLang's HTTP server, the conversion of a chat message in the default executor of the event loop, and the making and sending of the tokenized request. The fixture loads the tokenizer of the collection option `checkpoint` and no weights; nothing uses a GPU |

A dry run calls no builder: it ends with the assessment that precedes the
run and imports no SGLang.

## Kernel sources

SGLang reads the settings that select a kernel source (`SGLANG_USE_AITER`,
...) when its adapters are imported. A Collection whose builder imports such an
adapter declares `isolate_sources=True` on its task, and the session then
runs every kernel source in a worker process started with the settings of
that source
([one process per kernel source](../../../../../docs/developer/architecture/collector.md#one-process-per-kernel-source)).
A builder selects its kernel source with
`execution.native_environment.native_source_environment(source)`: in a bound
worker it checks that the source is the bound one and that the settings are
unchanged; in any other process it sets the dispatch environment of the
source for the duration of the block. `prepare_gemm` additionally compares
the binding `UnquantizedLinearMethod` cached at import with the requested
source and refuses to time a BF16 GEMM when they disagree.

## Server Collections

A `server` Collection has no builder here. The server task starts
`python -m sglang.launch_server` itself, the `profiler` timer extends the
framework's layerwise module hooks in every server process, and the request
bodies come from the Collection's `request` function. The server-module Collection
of DeepSeek V4 Pro is declared in
`simopus/sdk/collector/adapters/deepseek_v4_pro.py`; the
[measurement reference](../../../../../docs/developer/reference/collector-measurements.md#deepseek-v4-pro)
describes what it collects.

## Engine session and control

`engine/` runs inside the scheduler processes of a resident SGLang Engine, for
the `engine` task:

| Module | Role |
| --- | --- |
| `engine/session.py` | `EngineSession` generates the requests of a run point (`run_point_requests`), prefills the prepared prefix untimed and runs the measured forwards through the scheduler's own `run_batch` |

The run-point inputs a session reads are `batch_size`, `prefix_len`, `extend_len`,
`sampling_params`, `phase`, `decode_rounds` and `content`.

## Runtime compatibility and limits

| Module | Role |
| --- | --- |
| `runtime/model_runner_compat.py` | Build a `ModelRunner` and its forward batches across SGLang versions |
| `runtime/runtime_limits.py` | Token limits and KV allocation of a runner |
| `runtime/distributed_cleanup.py` | Rendezvous ports and teardown of SGLang's distributed state |
| `runtime/sglang_server_mock.py` | Server-argument state the fused MoE modules read at import |
| `attention/attention_module_compat.py`, `attention/attention_runtime_compat.py` | Attention-module inputs and KV-index ownership across SGLang versions |
| `attention/aiter_mla_compat.py`, `attention/triton_mla_compat.py` | The AITER MLA reduction for the collector's head counts, and the masked GLM cache concatenation |
| `moe/moe_parallel_patch.py` | Single-process patch of SGLang's MoE TP/EP helpers |
| `runtime/log_watch.py` | Observe whether the framework logged a message while a target ran |
| `shapes.py` | Typed operation inputs materialized from a CollectPlan; no default shape grids |

## Allocation descriptions

`requirements.py`, `attention/requirements.py` and `moe/requirements.py`
describe, on CPU and without Torch, the allocations one run point makes
(`gemm_memory`, `allreduce_memory`, `calibration_memory`, `prefill_memory`,
`decode_memory`, `ffn_memory`, `fused_moe_memory`). `attention/inputs.py`, `gemm/inputs.py` and
`moe/inputs.py` hold the physical dimensions they share with the builders;
`moe/inputs.py` also holds the identity of a cached fused-MoE layer. A
task names its description as `requirements`; only the collection assessment
reads it, before the run of a collection and in a
`simopus collector --run --dry-run`.

## Outside the session

| Entry | Role |
| --- | --- |
| `gemm/diagnostics.py` | `diagnose_fp8_block_gemm`, the FP8-block GEMM diagnostic that `simopus.sdk` exports |

## Notes that hold across builders

- **Serving path only.** GEMM follows `ReplicatedLinear.forward`; fused MoE runs
  `FusedMoE` with the AITER runner. There is no Triton `fused_moe` path.
- **Untimed preparation.** The dense attention builders prepare metadata and
  fill the KV history in `setup`, outside warmup and the timed interval.
- **Graph capture fails loudly.** A run point that asks for `cuda_graph` is
  captured after warmup and the replay is timed; a failed capture is an error,
  never an eager timing under a graph label.
- **Framework release.** `simopus collector --run --plan` refuses a complete
  plan made for another SGLang release than the machine has, before a target
  starts. A run records the full build string.
- **Stable timings.** Set the ROCm performance policy before a long
  collection: see the
  [silicon reproducibility runbook](../../../../../docs/developer/runbooks/silicon-reproducibility-amd.md).

The [collector architecture](../../../../../docs/developer/architecture/collector.md)
describes tasks, timers, locators and the collection adapter layer; the
[collection guide](../../../../../docs/user/collector-guide.md) describes jobs
and what a run stores.
