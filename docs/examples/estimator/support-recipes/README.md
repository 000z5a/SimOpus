# Built-in Estimator recipes

This directory holds the reviewed Benchmark Recipe YAML files of the
[support matrix](../../../user/built-in-estimator-support.md), which
`simopus estimator --run --recipe` takes. They are files of the repository, not of the
`simopus` wheel: give `--recipe` the path of one in a checkout. Generated
expanded cases, run manifests and results belong in their execution or release
bundles, not here.

Prepare performance data separately. A recipe's `perfdb.collected_at` records
the reference collections; those measurements are not bundled with the checkout.
Use a compatible data release when available, or copy the recipe and select the
UTC start minutes of your own matching completed collections. See
[data setup](../../../user/built-in-estimator-setup.md#perfdb-directory).

## File names

`<support>-support-<model>-<gpu>-sglang-<version>-<layout>-tpN-epN[-transfer][-variant].yaml`

- The support prefix is `official-support` for the six official built-in recipes.
  The support matrix owns the declaration; a prefix does not remove the pending
  or conditional prerequisites documented there.
- Write the version in full, such as `0.5.12`. `pd` and `static` identify the
  deployment layout, and PD filenames name their transfer backend. A workload
  variant such as `short` follows parallelism and any transfer suffix.
- The YAML remains the authority for exact model revision, framework release, the
  collections it reads, precision, graph mode, chunk policy and workload grid. A
  filename does not declare exhaustive model support.
- `perfdb.collected_at` lists the collections a recipe reads, each by the UTC
  minute it started, such as `["2026-10-20T04:35Z"]`. `simopus collector --run`
  prints that minute for a completed run. Each minute selects completed runs on the
  recipe's GPU that measured its framework and framework release.
- `schema_version: 1` identifies the one current file shape; filenames and
  product documentation must not present it as a `v1` product line.

Directory and filename changes preserve YAML bytes, recipe IDs and expanded
cases.

## Recipes

The six official recipes expand to 136 cases. File names below omit the
`official-support-` prefix and `.yaml`.

| Official recipe | Recipe ID | Cases | `real_run` |
| --- | --- | ---: | --- |
| `deepseek-r1-mi355x-sglang-0.5.17-pd-tp4-ep2-mori` | `deepseek-r1-mi355x-sglang-0517` | 24 | false |
| `deepseek-r1-0528-mxfp4-mi355x-sglang-0.5.12-static-tp8-ep1` | `deepseek-r1-mxfp4-mi355x-sglang-0512` | 5 | true |
| `deepseek-r1-0528-mxfp4-mi355x-sglang-0.5.12-static-tp8-ep1-short` | `deepseek-r1-mxfp4-mi355x-sglang-0512-short` | 24 | false |
| `kimi-k3-mi355x-sglang-0.5.19-static-tp8-ep1` | `kimi-k3-mi355x-sglang-0519-tp8` | 35 | true |
| `glm-5.2-mxfp4-mi355x-sglang-0.5.16-static-tp4-ep1` | `glm-5.2-mxfp4-mi355x-sglang-0516` | 24 | true |
| `qwen3.5-397b-a17b-bf16-mi355x-sglang-0.5.22-pd-tp4-ep2-mori` | `qwen35-bf16-pd` | 24 | false |

Every recipe sets `manual: true` and `daily: false`: a recipe must set at least one
of the two to `true`, and nothing else reads them. Collect measurements for the selected
GPU/runtime/format/mode identity rather than relabeling another configuration's data.

The support matrix lists the layout, precision, batches and lengths of the
recipes it declares. The sections below add what only the recipes record.

## DeepSeek-R1 on MI355X

The official DeepSeek-R1 recipe on MI355X, SGLang 0.5.17, keeps an FP8 KV cache with BF16 attention, as the
InferenceX MI355X R1 recipes and the AMD internal real run (`fp8_e4m3`) do. The recipe names its serving measurements through `perfdb.collected_at`.
For this TP4 recipe the model requests 32 MLA heads per rank. The collection it
reads supplies 16-head FP8-KV timings, and each prediction records the substitution.
The 32-head FP8-KV timings were collected separately, in the collection that
started at `2026-11-23T05:11Z` (three prefill shapes and 42 decode shapes), which the
recipe does not name.

`official-support-deepseek-r1-0528-mxfp4-mi355x-sglang-0.5.12-static-tp8-ep1.yaml` is the aggregated static recipe for the
InferenceX `dsr1-fp4-mi355x-sglang` comparison. It and its `-short` variant bind the revision-pinned
`amd/DeepSeek-R1-0528-MXFP4` checkpoint, SGLang 0.5.12 and the two
collections of that checkpoint (`2026-09-11T14:25Z`, `2026-11-24T13:31Z`). Speculative decoding is outside these recipes.

## Qwen3.5-397B-A17B on MI355X

The optional `model_config` field of the official BF16 recipe binds the bundled
`Qwen--Qwen3.5-397B-A17B--bf16_config.json`; it does not depend on a local
model-config environment override. See the
[comparison scope](../../../developer/validation.md#qwen35-bf16-pd).

The recipe is prediction-only (`real_run: false`). Official Estimator support
does not imply Qwen3.5 SGLang Simulator support.

## Kimi-K3

`official-support-kimi-k3-mi355x-sglang-0.5.19-static-tp8-ep1.yaml` is the InferenceX-aligned aggregated
envelope: one TP8/EP1 SGLang server over the ISL/OSL workloads `8k-1k`, `2k-1k`,
`1k-1k`, `1k-512`, and `512-512`. InferenceX AMD MI355X (`kimik3-fp4-mi355x-vllm-agentic-mtp`)
and NVIDIA H200/B200 Kimi-K3 entries likewise keep expert parallelism off on a
single-node TP8 load. This recipe binds SGLang 0.5.19, whose locally verified build
is `0.5.19.dev20260909+gffe98a4279`, and the full checkpoint revision, and
sets `chunked_prefill_size=16384` as part of every case identity. It sets
`real_run: true`. Default model-forward prediction leaves the
serving overlay unloaded and does not bind the Axis A prefill/decode fit that
the PerfDB may store, so a serving CSV cannot scale the
predicted TTFT. A cached prefix that has no MLA prefill row fails closed
instead of reusing a full-prefill measurement.
The FP8-KV Gated MLA measurements for this grid cover 17 eager prefill shapes and
63 CUDA Graph decode shapes. Each measurement uses the BF16 attention projection
from the MXFP4 checkpoint and the 12 attention heads local to one TP8 rank.
