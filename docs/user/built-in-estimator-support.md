# Built-in Estimator support

Choose a workload below, then follow the
[Built-in Estimator guide](built-in-estimator-guide.md). Request
simulation with SGLang Simulator has its own
[support matrix](sglang-simulator-support.md).
Support is per **model, GPU, exact SGLang build and configuration**, so one
model can appear in several rows:

- **Official** rows are the maintained reference workloads. Use their linked
  recipes for a first prediction; the recipe files start with `official-support-`.
- **Experimental** covers implemented or conditional paths outside that set.

## Scope and limits

A row supports the workload it lists: that model revision, GPU, SGLang build,
placement and lengths. You can also try other configurations and lengths. The
estimator stops with an error when an operation of the resulting work has no
measured rows to answer from.

| Limit | Where it is explained |
| --- | --- |
| Coverage comes from measured data. A model registration, a generated CollectPlan or a short version is not coverage for another GPU, build or topology | [Registration, data and support](README.md#select-a-supported-configuration) |
| Accuracy applies to one row at a time, and only where a validation report covers that row; the table states none. A row is not an accuracy guarantee for other configurations, and an Experimental path does not extend an Official row to another GPU, build, topology or workload | [Comparison scope and accuracy](results.md#comparison-scope-and-accuracy) |
| Estimates are model-forward. Static rows estimate prefill, decode and static E2E work; PD rows compose two pools without running a request scheduler | [Comparison scope and accuracy](results.md#comparison-scope-and-accuracy) |
| A lookup can use measurements of another configuration, or answer a size outside the measured range, such as a larger batch or a longer prompt, from the nearest measured points. The result records both | [Which configuration supplied the costs](results.md#check-which-configuration-supplied-the-costs) |
| Storage and KV budgets are analytical. They neither measure serving memory nor predict out-of-memory behavior | [Model storage and KV budgets](reference/api.md#model-storage-and-kv-budgets) |
| A declared context bound is advisory. A longer configuration still needs matching implementation, data and validation | [Model context bounds](#model-context-bounds) |

## Reading the configurations

- **L4** is the discrete ISL/OSL set **512/512, 1024/512, 1024/1024, 2048/1024**.
- **Static** covers prefill, decode and static E2E model-forward estimation.
  **PD** composes separate prefill/decode pools and is still a Built-in Estimator workload.
- **B** is batch size; **Bp/Bd** are prefill/decode batch sizes.
  **P** is cached-prefix length. **graph** means CUDA-graph
  execution and **eager** means without graphs.
- Ordinary PD recipe rows use one worker per pool, Bp=1,
  Bd={1,4,8,16,32,64}, and chunk size 16384 unless stated otherwise. All recipe
  rows use PP1, BF16 attention and P=0; KV precision and execution mode are listed.

For another configuration, match the full model revision, framework build,
topology and profile to measured data in your prepared PerfDB, which the
[catalog command](built-in-estimator-guide.md#choose-a-workload) lists.
A static decode sequence also needs coverage for the growing decode history, not
only the prompt length.

## Official

The six recipes have 136 cases together; [run a maintained recipe](#run-a-maintained-recipe)
shows the command for one of them. For one point first, follow the
[Kimi-K3 walkthrough](../examples/estimator/first-prediction/README.md).

| Model | GPU | SGLang short version / recipe | Supported case/configuration | ISL/OSL set |
| --- | --- | --- | --- | --- |
| DeepSeek-R1 | MI355X | [0.5.17](../examples/estimator/support-recipes/official-support-deepseek-r1-mi355x-sglang-0.5.17-pd-tp4-ep2-mori.yaml) | PD; P/D TP4, EP2; P eager / D graph; FP8 KV; ordinary PD batch/chunk grid above | L4 |
| DeepSeek-R1-0528-MXFP4 | MI355X | [0.5.12](../examples/estimator/support-recipes/official-support-deepseek-r1-0528-mxfp4-mi355x-sglang-0.5.12-static-tp8-ep1.yaml) | Static; TP8/EP1; P eager / D graph; FP8 KV; B={4,8,16,32,64} | 8192/1024 |
| DeepSeek-R1-0528-MXFP4 | MI355X | [0.5.12](../examples/estimator/support-recipes/official-support-deepseek-r1-0528-mxfp4-mi355x-sglang-0.5.12-static-tp8-ep1-short.yaml) | Static; TP8/EP1; P eager / D graph; FP8 KV; B={1,4,8,16,32,64} | L4 |
| Kimi-K3 | MI355X | [0.5.19](../examples/estimator/support-recipes/official-support-kimi-k3-mi355x-sglang-0.5.19-static-tp8-ep1.yaml) | Static; TP8/EP1; P eager / D graph; FP8 KV; B={1,2,4,8,16,32,64}; chunk=16384 | L4 plus 8192/1024 |
| GLM-5.2-MXFP4 | MI355X | [0.5.16](../examples/estimator/support-recipes/official-support-glm-5.2-mxfp4-mi355x-sglang-0.5.16-static-tp4-ep1.yaml) | Static; TP4/EP1; P eager / D graph; FP8 KV; B={1,4,8,16,32,64} | L4 |
| Qwen3.5-397B-A17B BF16 | MI355X | [0.5.22](../examples/estimator/support-recipes/official-support-qwen3.5-397b-a17b-bf16-mi355x-sglang-0.5.22-pd-tp4-ep2-mori.yaml) | PD, 4P+4D; P/D TP4/EP2; P eager / D graph; BF16 projections, experts, attention and KV; MoRI/XGMI; ordinary PD batch/chunk grid above | L4 |

GLM-5.2's retained prefill calibration is keyed to `cuda_graph`. Eager prefill
uses composition without that correction; its TTFT accuracy requires a matching
phase-qualified calibration and measured validation. A historical shared-mode
label alone does not establish the native prefill execution mode.

DeepSeek-R1's Official row requests 32 MLA heads per rank (TP4) and an FP8 KV
cache. The collection its recipe names holds 16-head FP8-KV rows, so every case
records a `num_heads` substitution, and the batched prefill costs of the TTFT
estimate (decode batch 4 and larger) use BF16-KV rows; `summary.csv` lists both
in `substitutions`.

Kimi's standard TP8 envelope does not imply arbitrary long-prefill or
ragged coverage. Monolithic Kimi prefill has a recorded kernel failure at
`B * ISL >= 65536`; chunked serving executes different forward shapes.

Qwen3.5's Official row uses the recipe's bundled BF16 model description and the
SGLang 0.5.22 build its comparison measured, not every build labeled 0.5.22; the
recipe itself selects runs by the release 0.5.22 and checks neither the full
build version nor the image of a run. Its
[full-PD comparison](../developer/validation.md#qwen35-bf16-pd) covers throughput/GPU
and mean interactivity over the 24 listed points. Mean TTFT uses the fixed empirical
parameters supplied with the reference collections the recipe names and
is compared with the same points that determined those parameters; it is not an
independent TTFT/SLA validation. No collection writes these parameters: a copy of
the recipe that names only newly collected runs reports the
[other PD TTFT estimate](results.md#read-a-prediction-release). Linear-attention costs
and PD scheduling remain modeled approximations. This row adds no Qwen3.5 SGLang
Simulator support.

### Run a maintained recipe

Prepare a PerfDB with the row's matching measurements: a data release that contains
the collections the recipe names in `perfdb.collected_at`, or your own collections,
to which you set it ([data setup](built-in-estimator-setup.md#perfdb-directory)).
Pass the recipe linked in a row to `simopus estimator --run`. For the Qwen3.5
BF16 row, which compares four input/output lengths and six decode batches in a
4P+4D deployment:

```bash
simopus estimator --run \
  --recipe docs/examples/estimator/support-recipes/official-support-qwen3.5-397b-a17b-bf16-mi355x-sglang-0.5.22-pd-tp4-ep2-mori.yaml \
  --perfdb-dir "<path of perfDB>" --output results/qwen35-bf16
```

Expect 24 cases. No model-config environment override or weight download is
needed.

## Experimental

Conditional paths require the matching inputs named below; missing data stays an error.

Positive-prefix and ordered ragged ordinary UMD APIs are limited to R1 and
Kimi-K3 and still require matching data. Kimi uses exact-row prefix lookup;
its measured prefix points do not imply arbitrary ragged vectors.

### Analytical resources and specialized SDK paths

[Storage and KV-budget estimates](built-in-estimator-guide.md#estimate-model-storage-and-kv-budgets-experimental)
are independent of the latency matrix and do not require PerfDB.

V4.1 Flash has no maintained CLI recipe in the table above. MI355X / native 0.5.21
uses the
[source-qualified SDK interface](reference/api.md#specialized-interfaces-and-development)
with prepared execution state and matching profiles; the SDK reads native rows of runs
of SGLang `>=0.5.21,<0.6`. The SDK also prices a static
configuration that gives the accepted length of a decode step as `mean_acceptance`.
A static result of this family does not model how requests differ: every request
advances by the same accepted length, and the requests of a batch start and end
together. For one request at once it agrees with the hardware means of the Fixed
study on MI355X within 4.2% in the time per output token and 2.9% end to end over
36 configurations (1.5% and 0.9% on average). For several requests at once it does
not, and the [SGLang Simulator](sglang-simulator-support.md) is the tool; the
[validation report](../developer/validation.md#static-configurations) holds the
numbers. They were computed on V4.1 Flash collections of SGLang 0.5.22; no comparison
of a static result on rows of SGLang 0.5.21 with hardware is stated.

## User-configurable dimensions

Use these dimensions to frame a configuration study. The reference recipes
above are runnable starting points; the ranges below do not promise support for
every combination. Select values accepted by the chosen API and covered by its
model, runtime and measurement inputs.

Let **L** be the smaller of the selected model's context bound and an explicitly
chosen runtime context limit. For complete text-generation requests, use
**ISL + OSL <= L**. Bounds apply to each request, not just a batch average.
Storage, workspace, KV state and placement must fit the proposed deployment.
For prefill-only work, ISL may reach L without reserving output tokens. A single
decode-forward study uses its visible history rather than a complete-request
ISL/OSL pair. Keep these scopes distinct when reading latency or throughput.

| Dimension | Meaningful range | Suggested starting sweep | Combination conditions |
| --- | --- | --- | --- |
| Workload / phase | Prefill-only, one decode forward, complete static request, or separate PD pools | Start with the matching reference workflow | A complete request's batch and OSL do not describe one decode step or a serving arrival process |
| Model / checkpoint | Compatible revisions of the named model variant | Start with the row's model and recipe | Architecture and weight quantization changes identify a different variant; do not rename its measurements |
| GPU / deployment size | MI350X or MI355X, where your PerfDB holds collection runs of the model on that GPU; positive GPU count with a realizable placement | 1, 2, 4, 8 GPUs; 16, 32, 64 for multi-node studies | Start with homogeneous GPUs; model weights, KV and workspace must fit the actual placement |
| Framework family | Reviewed SGLang 0.5-series integrations | Start with the linked recipe environment; assess another compatible build separately | A software compatibility range does not make performance data interchangeable across builds |
| Input length, ISL | Integer 1 to L-1 for a complete request with output | 512, 1024, 2048, 4096, 8192, 16384, 32768; then 65536, 131072, 262144 where L permits | Retain enough context for OSL; long context must include growing decode history |
| Output length, OSL | Integer 1 to L-ISL | 1, 128, 512, 1024, 2048, 4096, 8192 | OSL=1 has no interval after the first output token; an interval-based metric is not zero-cost generation |
| Batch, B; PD batches, Bp/Bd | Positive integers within the deployment's memory and batching budgets | 1, 2, 4, 8, 16, 32, 64, 128, 256 | Bp and Bd are independent; static batch is not simulator client concurrency |
| Tensor parallelism, TP | Positive widths admitting valid model sharding and GPU placement | 1, 2, 4, 8, 16, 32 | Check attention heads, other sharded dimensions, attention DP and MoE placement together; the sweep is not a universal width allowlist |
| Expert parallelism, EP; MoE TP | Positive widths with a valid expert/rank assignment; EP=1 for a dense model | EP 1, 2, 4, 8, 16, 32; select MoE TP consistently | Changing TP alone must not leave an unintended MoE world size; include required expert communication |
| Pipeline parallelism, PP | 1 through the number of model layers, subject to legal stage placement | 1, 2, 4, 8 | Every stage needs valid work, memory and communication, covered by the selected runtime and data |
| Attention DP / replicas | Positive counts with consistent attention groups and total GPU allocation | 1, 2, 4, 8 | Distinguish attention groups from independent model replicas; count all GPUs once |
| Cached prefix, P | Integer 0 to ISL-1, for static work (PD takes no prefix); reuse ratio 0 to below 1 | 0%, 25%, 50%, 75% of the prompt, with valid token identities | Prefix and new-token lengths belong to each request; at least one new token is computed, so a full hit (P = ISL) is not an accepted input |
| Prefill chunk token budget | Unchunked, or a positive token budget within the model/runtime context | Unchunked; 512, 1024, 2048, 4096, 8192, 16384, 32768 | Total prefill budget must accommodate the selected chunk budget; evaluate later chunks with their cached history |
| Execution mode / KV precision | Eager or graph; BF16 or FP8 KV where the realization is meaningful | Compare one mode or precision change at a time | These changes select different execution/data identities; weight precision stays tied to the checkpoint variant |
| PD worker counts / transfer | Positive prefill/decode replica counts; none, MORI, Mooncake or NIXL as an explicitly modeled handoff | 1, 2, 4, 8 workers per pool; compare the intended transfer realization | Count both pools and inter-node links; fixed transfer time >=0, effective bandwidth >0 and bounded by the actual link |
| Explicit latency / system factors | Finite positive factors; nonnegative explicit queue/transfer times | Default factors first; 0.5, 1, 1.5, 2 only as labeled sensitivity scenarios | Factors are assumptions or sourced calibration, not automatically predicted accuracy or a way to conceal missing work |

Use the [guide](built-in-estimator-guide.md) to vary a reference
workload and the [API reference](reference/api.md) for accepted parameters.

### Model context bounds

These values are `max_position_embeddings` from the checked-in text
configuration snapshots. They define L for the default configuration, not a
universal physical limit or measured latency coverage. The actual loaded
configuration, including explicit overrides, controls the estimator's advisory
check. Static and PD calls warn when `ISL + OSL` exceeds that value and continue
estimating. Model-card
recommendations can use another context convention and do not override the
selected config. A serving runtime can impose its own effective limit.
An extended configuration still needs matching implementation, data and
validation; a positive estimate alone does not establish deployment support.

| Model variant | Declared context bound, tokens |
| --- | --- |
| [Qwen3-32B-FP8](../../src/simopus/sdk/estimator/models/configs/Qwen--Qwen3-32B-FP8_config.json) | 40960 |
| [Qwen3.5-397B-A17B](../../src/simopus/sdk/estimator/models/configs/Qwen--Qwen3.5-397B-A17B_config.json) | 262144 |
| [DeepSeek-R1](../../src/simopus/sdk/estimator/models/configs/deepseek-ai--DeepSeek-R1_config.json) | 163840 |
| [DeepSeek-R1-0528-MXFP4](../../src/simopus/sdk/estimator/models/configs/amd--DeepSeek-R1-0528-MXFP4_config.json) | 163840 |
| [DeepSeek-V3.2](../../src/simopus/sdk/estimator/models/configs/deepseek-ai--DeepSeek-V3.2_config.json) | 163840 |
| [Kimi-K3](../../src/simopus/sdk/estimator/models/configs/moonshotai--Kimi-K3_config.json) | 1048576 |
| [GLM-5.2-MXFP4](../../src/simopus/sdk/estimator/models/configs/amd--GLM-5.2-MXFP4_config.json) | 1048576 |
