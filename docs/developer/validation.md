# Validation scope and sources

Use the [support matrices](../user/README.md) to choose a maintained workflow and
[results guide](../user/results.md) to interpret its output. This page records
the scope of earlier studies and the sources needed to investigate them.
Software checks, numerical repeatability and agreement with a real GPU answer
different questions.

## Built-in Estimator

The GLM-5.2-MXFP4 and Kimi-K3 studies compare model-forward estimates with
matched GPU forwards on their named MI355X/SGLang configurations. Compare
predicted prefill latency with mean measured prefill latency, and predicted
decode-sequence mean with the corresponding mean measured decode latency.
The estimator does not predict a latency distribution or p50/p99.

The [built-in support matrix](../user/built-in-estimator-support.md)
owns maintained recipes and limitations. The [introductory article](../blog/introducing-simopus.md)
contains selected presentation figures; [Blog curve data](../blog/data/README.md)
describes their compact plotting inputs.
The article's model-forward comparisons do not establish serving-system accuracy.

### Qwen3.5 BF16 PD

The Qwen3.5-397B-A17B BF16 reference compares the built-in PD estimate with
complete requests through native SGLang prefill and decode pools and their
router. It covers one node with eight MI355X: 4P+4D, TP4/EP2 per pool,
eager prefill, CUDA-graph decode and MoRI over XGMI. The checkpoint revision is
`8472618112abcbd45acbcdc58436aff4233c23f7`; the runtime is
`0.5.22.dev20261021+g2815eed49c`.
Projections, shared and routed experts, attention and KV cache all use BF16.
The deployment used a 1 ms MoRI completion wait.

Serving used Collector-derived image
`sha256:0a5c086ecd805f764b90231c31b2b8cb6922746e3c99dde65e05673dc8d66afe`,
built from the SGLang ROCm base image
`docker.io/lmsysorg/sglang-rocm@sha256:b28fe77ae3d1c6022da1b579687a5f5ecec08269081301a4887d2093cfd34ae9`.
The collector Dockerfile of that time, `docker/collector/Dockerfile` at build source
`528a60216884d628e1d659e33f7446ebde0d3cb9`, installs SimOpus and applies a
small-M FP8 helper-import repair, leaving kernel bodies and dispatch guards
unchanged. The serving image and base runtime retain distinct identities;
this record does not establish strict image equivalence.

All 24 points are included: ISL/OSL 512/512, 1024/512, 1024/1024 and
2048/1024, each at client concurrency 1, 4, 8, 16, 32 and 64. The paired
capacity inputs retain prefill batch 1 and the same six decode batches. Reported
mean TTFT groups that concurrency into prompt batches under the 16,384-token
budget and applies one fixed parameter set from PerfDB.
Native prefill batching is unrestricted within its configured token and memory
budgets; a client concurrency is not a measurement of realized server batch.

| Metric | Definition | Original MAPE | Current MAPE |
| --- | --- | ---: | ---: |
| Output throughput/GPU | Completed output tokens / client wall seconds / 8 | 5.69% | 5.69% |
| Mean interactivity | `1000 / mean_request_TPOT_ms` | 7.22% | 7.22% |
| Mean TTFT | Mean client first-token latency | 50.58% | 8.17% |
| Mean E2E latency | Mean client request duration | 7.44% | 6.80% |
| E2E normalized interactivity | `1000 * OSL / mean_request_E2E_ms` | 7.92% | 6.97% |

Throughput/GPU and mean interactivity meet the reference workload's two
at-most-10% targets without fitting either metric. All 24 points participated in
determining the fixed TTFT parameters, so TTFT and derived E2E results are
in-sample comparisons, not independent validation on unseen workloads. No points
are excluded. With the one-way link peak and one local KV payload per pair,
TTFT MAPE moved from 8.10% to 8.17%. The largest point error is 30.74%.

The E2E means use the same 2,016 measured requests. Their AIPerf summaries carry
the original client timings as `request_latency.avg`; metadata identifies the
historical benchmark producer. E2E normalization uses each scenario's fixed
output length. These two reported errors add no new acceptance threshold.

This was a shared-node comparison with sampled scheduler and GPU-process
observations, not continuous isolation or exclusive-hardware timing
qualification. The model still approximates linear attention and PD scheduling;
its full-attention costs cover the attention core, not a complete decoder block.
Matching Graph rows avoid eager substitutions, but do not make every modeled
component a native measurement. Other builds, placements, lengths and serving
workloads require their own evaluation.

The [support matrix](../user/built-in-estimator-support.md#official)
owns the exact Official configuration. Original request records,
effective server settings and measurement
provenance are retained outside Git; the released PerfDB (`perfdb.sqlite`, published
with a SimOpus release and not part of the checkout) contains the runtime
cost data needed for estimation.

The released PerfDB keeps the original collection of this study (MI355X,
SGLang 0.5.22) as one completed run, which started at `2026-11-22T20:11Z`: the
rows of the `generic` Collections `gemm`, `fused_moe`, `allreduce`, `attn_prefill`
and `attn_decode`. Repeating a collection adds a run; it does not
rewrite these measurements.

## DeepSeek-R1 and V3.2

The 24-point DeepSeek-R1 FP8 PD comparison on MI355X / SGLang 0.5.17 uses
its own fixed TTFT parameter set. In the original fit, mean TTFT MAPE changed from
38.52% to 9.18%, with a maximum point error of 21.16%. Throughput/GPU and mean
interactivity were unchanged. Mean E2E MAPE increased from 7.02% to 7.30%, and
E2E normalized interactivity from 6.48% to 6.63%. These are in-sample results:
all 24 points determined the parameters. The original server token budget was
not retained; the 16,384-token batching budget is an assumption recorded with
the parameters.

Earlier MI350X and MI355X studies cover several distinct domains: model forwards,
ragged/prefix-aware work and fixed-length serving. They use different framework releases and comparison boundaries.
Do not combine their populations or carry an acceptance decision to another
release. The [metric reference](reference/simulation-metrics.md) defines the
current comparison rules; [modeling notes](notes/README.md) explain the enduring
cost-model questions.

## V4.1 worker-segment rows

This section is about collections of DeepSeek V4.1 Flash taken with SGLang 0.5.22
from 2026-11-29 to 2026-12-01; the numbers of [V4.1 Fixed](#v41-fixed) and of
[V4.1 AgentX](#v41-agentx) were computed on them. The Fixed and AgentX server examples
name SGLang 0.5.21 and read other collections of the model, taken on MI355X with that
release. The Collector
of this checkout collects the model with the SGLang 0.5.22 of the SimOpus image, and
[V4.1 collection](architecture/collector-v41.md) says where rows of SGLang 0.5.21
differ from those it collects. This checkout holds no record of a served forward
beside the collections of worker segments of SGLang 0.5.21, and no comparison of their
rows with a served forward or with hardware is stated.

The MI355X costs of those collections are six runs of the `dspark_segments`
Collection from the plan of the family, two each at TP2, TP4 and TP8, with SGLang
0.5.22 ([what a row is](architecture/collector-v41.md#run-points)). Each collection at
TP2 and TP4 was followed, on its own GPUs and with the same image, by a real server
under the same acceptance law and kernel arguments; at TP8 one server ran before the
first of the two collections ([MI355X at TP8](#mi355x-at-tp8)). A server was sent a
plan of batches, the anchors, and reported the span of every forward. The spans are
records, one per server, which this checkout does not hold. The forward of every anchor
is priced as a Fixed or AgentX case prices it, a point both collections hold at their
mean, and compared with its span (row / served). A collection is named by the
minute it started, as its record is:

| Served beside | Decode on text | Prefill, no cached prefix | Prefill, cached prefix |
| --- | --- | --- | --- |
| TP2, 2026-11-29 19:05 UTC | 23 anchors, median 1.012, gap median 1.2%, largest 4.4% | 9, median 1.005, largest 3.0% | 15, median 1.014, largest 7.8% |
| TP2, 2026-11-29 19:03 UTC | 23, median 1.002, gap median 1.1%, largest 2.0% | 9, median 1.013, largest 3.3% | 15, median 1.022, largest 9.9% |
| TP4, 2026-11-29 19:05 UTC | 22, median 1.021, gap median 2.1%, largest 3.9% | 5, median 1.004, largest 2.1% | 13, median 1.004, largest 7.1% |
| TP4, 2026-11-29 19:03 UTC | 22, median 1.019, gap median 1.9%, largest 4.1% | 6, median 1.010, largest 2.2% | 16, median 1.009, largest 9.5% |
| TP8, 2026-12-01 13:32 UTC | 23, median 1.024, gap median 2.4%, largest 3.1% | 7, median 1.004, largest 5.9% | 11, median 1.012, largest 4.2% |

The bounds of a record are a decode gap of at most 3% in the median and 6% at an
anchor, and a prefill gap of at most 2% and 6%. The prefill rows are 0.4% to 2.0%
above the served span in the median of a record (1.95% beside the TP2 collection of
19:03), so one offset
takes most of that bound and little is left for noise. A later collection that fails it
by a little is a question about the bound, answered with its numbers.

- From batch 6 the decode median is 0.994 to 1.013. At batch 1 to 5 the rows are 1% to
  3% above the span of the served forward: the 0.18 to 0.24 ms a server spends between
  two forwards when its requests sample, which the worker call holds and the span does
  not. At TP8 the rows stay about 0.2 ms above the span from batch 6 on as well, where
  a step takes 9 to 16 ms: the median is 1.020 there and 1.027 at batch 1 to 5.
- A decode row is the steady step of requests that all answer windows of one text, and
  what the requests of a batch generate moves the step. On MI355X at TP2 and TP4, users
  that read sixteen kinds of text are 2.5% to 2.9% slower at 16 and 32 requests than
  users that read one text, about 2% at 8 and equal at one request; users that all send
  one prompt are about 2% faster; random token ids decoded greedily are up to 11%
  faster. The rows are not corrected for it.
- One kind of prefill anchor is above 6% in every record at TP2 and TP4: one request of 1024 new
  tokens on 786432 or 1015808 cached tokens, row 93.7 to 95.9 ms against 86.7 to 90.4 ms
  served. Something of the worker call grows with the cached prefix that the served span
  does not hold. It is not corrected, and a prefill of at most
  1024 new tokens a request on such a prefix is not held to the 6%.
- A prefill whose requests add different numbers of tokens (256, 256, 1024 and 2560) is
  4% to 10% under the served forward at TP2 and TP4 and 1.4% above it at TP8. It
  is priced and not bounded; no stored point is ragged.
- The row of one collection alone may lie further from its served forward than the
  mean: 8 requests of 256 new tokens on 4096 cached tokens are 88.47 ms in the TP2
  collection of 19:05 against 82.7 ms served beside it (7.0%) and 86.09 ms in that of
  19:03 against 83.8 ms (2.7%).

The two collections of a configuration, point by point: at TP2, 234 decode points
differ by 0.70% in the median and 6.26% at most, 450 prefill points by 0.64% and 9.06%;
at TP4, 192 decode points by 0.48% and 2.88%, 422 prefill points by 0.93% and 5.76%;
at TP8, 235 decode points by 0.33% and 2.50%, 451 prefill points by 0.57% and 5.96%.
One point is beyond 8%: two requests of 128 new tokens on 4096 cached tokens at TP2,
95.52 ms in the collection of 19:05 and 86.86 ms in that of 19:03 (87.71 ms in an
earlier collection). Both
rows are stored and a Fixed or AgentX case reads their mean. The checks of a run point
refused two prefill points in the TP2 collection of 19:05, one decode point in that of
19:03 and one prefill point in the first collection at TP8 (the whole call scattered by
8.3% to 8.7%); those points have the row of the other collection only.

The collections at TP2 and TP4 ran on two nodes at once, each into a PerfDB of its
own, and their runs were stored into one file through the SDK store with
the command, plan, stack, start and end of the real collection.

### MI355X at TP8

This section is about the two collections at TP8 of SGLang 0.5.22 above.

No Fixed or AgentX case runs at TP8: the benchmark serves no configuration of that
size, and the plan of the family gives TP8 the works of TP2, 687 run points. Its two
collections ran one after the other on one node into one PerfDB and
were stored with the runs at TP2 and TP4 through the SDK store. Every run point
ran: none asks for more KV than the Engine holds at TP8. The container was bound to the
CPUs and the memory of one NUMA node, as the server of the anchors was; TP8 uses the
GPUs of both nodes.

The record of the anchors passes the bounds, with little to spare at one
prefill anchor:

- One request of 16 to 8192 new tokens without a cached prefix has rows of 76 to 89 ms
  in both runs, whatever its size. The largest prefill gap of the record is one of
  them, 4096 new tokens: 87.84 ms against 82.92 ms served (5.9%). With the row of run
  186 alone it is 6.2%, beyond the bound.
- Nine of the 28 prefill anchors are not in the record, against two of 28 in each record
  at TP2 and two and six of 26 at TP4: their waves, forwards of 87 to 140 ms, scatter by
  4.3% to 7.0%, and a record keeps an anchor whose waves lie within 4% of their median.
- One request of 1024 new tokens on 1015808 cached tokens, above 6% at TP2 and TP4, is
  3.4% above the served forward at TP8.

These rows are compared with served forwards only, and no time per token, end-to-end
time, throughput or time to the first token is claimed at TP8.

### MI350X at TP2

This section is about the two collections on MI350X of SGLang 0.5.22 above.

The MI350X costs of those collections are two runs of the same Collection from the TP2
plan of the family, collected on one host with SGLang 0.5.22 under the same acceptance
law and stored with the MI355X runs through the SDK store. Each collection was
followed by a real server in the same way. Priced in the same way, the decode steps of
this host are inside the bounds and its small prefills on a cached prefix are not, so
its two records are not held to the bounds (row / served):

| Served beside | Decode on text | Prefill, no cached prefix | Prefill, cached prefix |
| --- | --- | --- | --- |
| TP2, 2026-11-30 02:38 UTC | 23 anchors, median 1.018, gap median 1.8%, largest 5.3% | 8, median 1.009, largest 3.8% | 14, median 1.020, largest 6.5% |
| TP2, 2026-11-30 16:20 UTC | 23, median 1.019, gap median 1.9%, largest 5.5% | 9, median 1.010, largest 3.4% | 16, median 1.035, largest 10.4% |

- The decode gap is 1.8% and 1.9% in the median and 5.3% and 5.5% at its largest
  anchor. From batch 6 the median is 1.013 and 1.014; at batch 1 to 5 it is 1.028 and
  1.027, as on MI355X.
- The prefill gap is 1.5% and 2.3% in the median, where a collection is accepted with
  2%. The row of a small prefill of one request is 5 to 12 ms above the served forward
  at every cached prefix from 65536 tokens on, where MI355X has 0 to 4 ms below 786432
  tokens: 4.4% to 7.2% from 65536 to 393216 cached tokens and 6.5% to 10.4% from 786432
  on, where a collection is accepted with 6% at an anchor. A prefill of 16384 new
  tokens on the same prefixes is within 1.8%. So a Simulator forward of that kind is
  that much too long on this host. It is not corrected.
- Four requests of 256, 256, 1024 and 2560 new tokens are 8.0% and 6.2% under the
  served forward.

The two collections, point by point: 228 decode points differ by 0.62% in the median
and 4.13% at most, 442 prefill points by 0.41% and 7.69%. None is beyond 8%; five
prefill points and one decode point are beyond 4%. The checks of a run point refused
three points in the first collection and four in the second (the whole call scattered
by 8.7% to 27.4%); each of them has the row of the other collection.

Ten run points of the plan have no row on this host. The KV pool of its Engine holds
14738176 tokens and their requests may hold 15.8 to 16.8 million: the decode steps of
32, 20 and 16 requests at prefixes of 524288, 786432 and 1015808 tokens, the prefill of
32 requests on 524288 cached tokens with 128, 256 and 512 new tokens, and that of 16
requests on 1015808 with 128 to 1024. The collector does not run a point the Engine
cannot hold and logs it
([checks of a run point](architecture/collector-v41.md#checks-of-a-run-point)); the
largest point that ran asks for 12.6 million tokens.

No request-level record of DeepSeek V4.1 exists on MI350X: no Fixed or AgentX hardware
run of that host. These rows are compared with served forwards only, and no time per
token, end-to-end time, throughput or time to the first token is claimed for MI350X.
The Fixed and AgentX cases below are hardware records of MI355X and read the MI355X
rows.

### Analytic model against the MI355X rows

The ratios of this section are of the six MI355X collections of SGLang 0.5.22 above.
No ratio is stated of rows of SGLang 0.5.21.

The [analytic model](reference/native-segment-costs.md#explicit-analytic-native-segment-fallback)
with calibration `none` reads no stored point. With `collective_latency_ms` and
`launch_latency_ms` 0 its estimate is the bound of the hardware description for the
[work it counts](reference/native-segment-costs.md#the-principle-of-the-count), and
the distance to the rows is what the implementation spends beyond it. Against the
MI355X runs, a point both collections hold at their mean (estimate / row; median, then
range), with a segment priced as one stage and
[stage by stage](reference/native-segment-costs.md#staged-roofline). A decode step of
one request is its five segments summed, against their five rows summed:

| Work | TP | Points | As one stage | Stage by stage |
| --- | --- | --- | --- | --- |
| `decode_proposal` | 2 | 235 | 0.301, 0.196 to 0.314 | 0.301, 0.196 to 0.314 |
| `decode_proposal` | 4 | 192 | 0.183, 0.110 to 0.206 | 0.183, 0.110 to 0.206 |
| `decode_proposal` | 8 | 235 | 0.114, 0.060 to 0.132 | 0.114, 0.060 to 0.132 |
| `decode_target` | 2 | 235 | 0.797, 0.320 to 0.940 | 0.797, 0.320 to 0.940 |
| `decode_target` | 4 | 192 | 0.483, 0.193 to 0.618 | 0.483, 0.193 to 0.618 |
| `decode_target` | 8 | 235 | 0.340, 0.114 to 0.402 | 0.340, 0.114 to 0.402 |
| `prefill_target` | 2 | 452 | 0.197, 0.062 to 0.273 | 0.232, 0.062 to 0.321 |
| `prefill_target` | 4 | 422 | 0.149, 0.032 to 0.212 | 0.181, 0.032 to 0.254 |
| `prefill_target` | 8 | 452 | 0.109, 0.016 to 0.219 | 0.136, 0.017 to 0.247 |
| Decode step of one request | 2 | 16 | 0.316, 0.301 to 0.320 | 0.316, 0.301 to 0.320 |
| Decode step of one request | 4 | 16 | 0.186, 0.181 to 0.187 | 0.186, 0.181 to 0.187 |
| Decode step of one request | 8 | 16 | 0.107, 0.107 to 0.108 | 0.107, 0.107 to 0.108 |

- No estimate is above its row: none of the 8,614 points of the nine segment kinds,
  as one stage or stage by stage.
- Every stage of a stored decode point is bound by its HBM bytes, so its two
  estimates are the same. The lowest `decode_target` point is one request after
  1016064 tokens at TP2 and TP4 (2.39 ms against 7.48 ms at TP2) and after 131328
  tokens at TP8. The highest is a step of 16 to 20 requests: at TP2 16 requests after
  65792 tokens, 15.16 ms against 16.13 ms, of which 14.07 ms are the weights of the
  routed experts.
- The lowest prefill point is one request of 16 new tokens on a cached prefix: 4.76 ms
  against 76.69 ms at TP2 on 16384 cached tokens. The highest as one stage is, at TP2,
  8 requests of 256 new tokens on 16384 cached ones, 23.52 ms against 86.19 ms, and at
  TP8 16 requests of 1024 new tokens on 1015808 cached ones, 83.05 ms against
  379.85 ms. Compute bounds that point at 66.93 ms, 50.68 ms of them in
  `low_ratio_source`, where every new token scores every compressed entry of its
  prefix: 29.08 ms of matrix products and 21.61 ms of vector arithmetic. Stage by
  stage the highest is, at TP2, 2 requests of 1024 new tokens on 1015808 cached ones,
  29.92 ms against 93.09 ms, and at TP8 two requests of 8192 new tokens without a
  cached prefix, 35.48 ms against 143.67 ms, of which 14.66 ms are the bytes of its
  collectives at the rate of the links of a GPU.
- The counts are leasts of the algorithm of the runtime, with two assumptions: the
  routed experts a layer touches are those expected under uniform routing, and a
  decode step commits one token of a request. The weights of those experts are the
  largest term of every `decode_target` estimate, so the 6% between the highest
  estimate and its row rest on that expectation, not on a least.

These ratios state how far the model is from the rows; they accept no accuracy of
the model.

## Leaf estimates against the MI355X rows

The [estimate of a leaf operation](architecture/perfdb.md#the-estimate-of-an-operation)
reads no stored point and holds no latency: it is the bound of the hardware
description for the work the operation states. Against the MI355X runs of the PerfDB
these ratios were computed on, every point of the operation that a prediction on those
runs reads is compared (estimate / row; median, then range). The FLOPs of a GEMM are
`2 m n k`; the tokens of
an attention are its batch size times its new tokens (prefill) or its context (decode),
and those of a fused MoE are the tokens it routes. The MLA cores and the products
around the decode core have no rows of their own.

| `gemm` rows | Points | Median | Range |
| --- | --- | --- | --- |
| All | 1098 | 0.134 | 0.00166 to 0.626 |
| `aiter`, `bfloat16`, to 1e9 FLOPs | 106 | 0.0163 | 0.00420 to 0.0867 |
| `aiter`, `bfloat16`, 1e9 to 1e12 FLOPs | 244 | 0.269 | 0.0120 to 0.598 |
| `aiter`, `bfloat16`, above 1e12 FLOPs | 34 | 0.604 | 0.545 to 0.626 |
| `aiter`, `fp8_block`, to 1e9 FLOPs | 20 | 0.00505 | 0.00240 to 0.0328 |
| `aiter`, `fp8_block`, 1e9 to 1e12 FLOPs | 248 | 0.0851 | 0.00166 to 0.376 |
| `aiter`, `fp8_block`, above 1e12 FLOPs | 72 | 0.227 | 0.0339 to 0.431 |
| `hipblaslt`, `bfloat16`, to 1e9 FLOPs | 101 | 0.0159 | 0.00407 to 0.0787 |
| `hipblaslt`, `bfloat16`, 1e9 to 1e12 FLOPs | 241 | 0.268 | 0.0214 to 0.597 |
| `hipblaslt`, `bfloat16`, above 1e12 FLOPs | 32 | 0.605 | 0.546 to 0.625 |
| `cuda_graph` | 29 | 0.0482 | 0.0324 to 0.0867 |
| `eager` | 17 | 0.0514 | 0.0120 to 0.594 |
| No recorded execution mode | 1052 | 0.148 | 0.00166 to 0.626 |

| `allreduce` rows | Points | Median | Range |
| --- | --- | --- | --- |
| All | 267 | 0.111 | 0.0000471 to 0.575 |
| TP2, to 1 MiB | 26 | 0.00717 | 0.000301 to 0.0730 |
| TP2, 1 MiB to 64 MiB | 24 | 0.111 | 0.0735 to 0.121 |
| TP2, 64 MiB to 1 GiB | 14 | 0.240 | 0.234 to 0.248 |
| TP2, above 1 GiB | 13 | 0.119 | 0.118 to 0.248 |
| TP3, to 1 MiB | 8 | 0.00405 | 0.000343 to 0.0293 |
| TP3, 1 MiB to 64 MiB | 6 | 0.0938 | 0.0475 to 0.121 |
| TP3, 64 MiB to 1 GiB | 2 | 0.126 | 0.125 to 0.127 |
| TP4, to 1 MiB | 30 | 0.00488 | 0.000129 to 0.0768 |
| TP4, 1 MiB to 64 MiB | 24 | 0.201 | 0.0741 to 0.230 |
| TP4, 64 MiB to 1 GiB | 14 | 0.400 | 0.350 to 0.438 |
| TP4, above 1 GiB | 10 | 0.224 | 0.223 to 0.442 |
| TP6, to 1 MiB | 9 | 0.00203 | 0.000116 to 0.0173 |
| TP6, 1 MiB to 64 MiB | 6 | 0.0434 | 0.0252 to 0.0496 |
| TP6, 64 MiB to 1 GiB | 2 | 0.0527 | 0.0523 to 0.0531 |
| TP8, to 1 MiB | 34 | 0.00380 | 0.0000471 to 0.0860 |
| TP8, 1 MiB to 64 MiB | 24 | 0.350 | 0.0784 to 0.439 |
| TP8, 64 MiB to 1 GiB | 14 | 0.540 | 0.463 to 0.570 |
| TP8, above 1 GiB | 7 | 0.447 | 0.446 to 0.575 |

| `attn_prefill` rows | Points | Median | Range |
| --- | --- | --- | --- |
| All | 466 | 0.0811 | 0.000340 to 0.376 |
| `aiter`, `bfloat16` cache, `eager` | 117 | 0.0775 | 0.000525 to 0.253 |
| `aiter`, `fp8` cache, `cuda_graph` | 116 | 0.0728 | 0.000340 to 0.376 |
| `triton`, `bfloat16` cache, `eager` | 117 | 0.0987 | 0.000637 to 0.239 |
| `triton`, `fp8` cache, `cuda_graph` | 116 | 0.0817 | 0.00184 to 0.162 |
| to 1024 tokens | 112 | 0.00802 | 0.000340 to 0.0766 |
| 1024 to 16384 tokens | 242 | 0.0812 | 0.00636 to 0.329 |
| above 16384 tokens | 112 | 0.146 | 0.0769 to 0.376 |

| `attn_decode` rows | Points | Median | Range |
| --- | --- | --- | --- |
| All | 420 | 0.0117 | 0.00000293 to 0.413 |
| `aiter`, `bfloat16` cache, `cuda_graph` | 66 | 0.0977 | 0.00277 to 0.413 |
| `aiter`, `bfloat16` cache, `eager` | 72 | 0.00246 | 0.00000293 to 0.151 |
| `aiter`, `fp8` cache, `cuda_graph` | 72 | 0.00504 | 0.0000192 to 0.279 |
| `triton`, `bfloat16` cache, `cuda_graph` | 66 | 0.0947 | 0.00337 to 0.357 |
| `triton`, `bfloat16` cache, `eager` | 72 | 0.00193 | 0.00000422 to 0.121 |
| `triton`, `fp8` cache, `cuda_graph` | 72 | 0.00508 | 0.0000176 to 0.127 |
| to 1024 tokens | 148 | 0.000523 | 0.00000293 to 0.0140 |
| 1024 to 16384 tokens | 120 | 0.0111 | 0.000908 to 0.0842 |
| above 16384 tokens | 152 | 0.104 | 0.00627 to 0.413 |

| `fused_moe` rows | Points | Median | Range |
| --- | --- | --- | --- |
| All | 809 | 0.588 | 0.0298 to 4.87 |
| `balanced`, to 16 tokens | 35 | 0.683 | 0.0701 to 3.03 |
| `balanced`, 16 to 1024 tokens | 206 | 1.03 | 0.455 to 4.87 |
| `balanced`, 1024 to 16384 tokens | 181 | 0.360 | 0.118 to 1.60 |
| `balanced`, above 16384 tokens | 91 | 0.203 | 0.112 to 0.341 |
| `power_law_1.5`, to 16 tokens | 192 | 0.393 | 0.0298 to 1.36 |
| `power_law_1.5`, 16 to 1024 tokens | 104 | 0.796 | 0.508 to 1.78 |
| `bfloat16` | 9 | 0.590 | 0.181 to 0.903 |
| `fp4` | 187 | 0.532 | 0.0298 to 1.95 |
| `fp8_block` | 572 | 0.639 | 0.0401 to 4.87 |
| `mxfp4` | 41 | 0.332 | 0.0800 to 0.809 |
| EP1 | 346 | 0.529 | 0.0522 to 1.14 |
| EP2 | 219 | 0.631 | 0.0455 to 1.55 |
| EP4 | 140 | 0.735 | 0.0463 to 2.89 |
| EP8 | 70 | 0.609 | 0.0407 to 4.87 |
| EP16 | 34 | 0.351 | 0.0298 to 1.44 |
| TP1 | 283 | 0.643 | 0.0298 to 4.87 |
| TP2 | 205 | 0.631 | 0.0463 to 2.80 |
| TP3 | 36 | 0.708 | 0.139 to 1.48 |
| TP4 | 158 | 0.537 | 0.0455 to 1.45 |
| TP6 | 19 | 0.688 | 0.155 to 1.02 |
| TP8 | 108 | 0.404 | 0.0522 to 1.00 |
| `cuda_graph` | 12 | 0.514 | 0.0800 to 0.903 |
| `eager` | 12 | 0.361 | 0.218 to 0.608 |
| No recorded execution mode | 785 | 0.601 | 0.0298 to 4.87 |

- Every GEMM estimate is below its row. The lowest is `m=128`, `n=7168`, `k=4224` at
  `fp8_block`, 0.0041 ms against 2.5055 ms; the highest is `m=32768`, `n=12288`,
  `k=6144` at `bfloat16`, 1.979 ms against 3.162 ms, which its FLOPs bound: the
  product ran at 0.63 of the BF16 rate of the description. Up to 1e9 FLOPs every
  estimate is bound by its bytes, above 1e12 FLOPs by its FLOPs.
- An all-reduce of 1024 bytes at TP8 is 0.0000020 ms against 0.0431 ms: the estimate
  holds no latency of the call. Every all-reduce estimate is below its row; the
  highest is 1.75 GiB at TP8, 3.73 ms against 6.48 ms. The estimate prices the bytes
  that enter a GPU, the size of the tensor, at the rate of all the links of the GPU,
  504 GB/s. With the bytes a GPU sends and receives priced at the rate of its links to
  the peers of its group, 72 GB/s a peer, 36 of the 267 estimates were above their
  row: 1 GiB at TP2 in 8.60 ms is 125 GB/s into a GPU, where one Infinity Fabric link
  carries 72 GB/s in each direction
  ([CDNA 4 white paper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf),
  page 13). The rows use more than the direct links, so only the rate of all the
  links of a GPU is a bound.
- Every attention estimate is below its row. The prefill ends are one request of 128
  new tokens (8 heads over 1 key-value head of 128, `aiter`, graph), 0.00007 ms against
  0.2051 ms, and 16 requests of 4096 new tokens (64 heads over 8 of 128, `aiter`,
  graph), 1.869 ms against 4.971 ms. Compute bounds 194 of the 466 prefill estimates,
  and the softmax is 3.0% to 5.8% of each. The decode ends are one request without a
  prefix (4 heads over 1 of 256, `aiter`, eager), 0.0000006 ms against 0.2187 ms, and
  64 requests after 2816 tokens (8 heads over 1 of 256, `aiter`, graph), 0.0231 ms
  against 0.0561 ms. Every decode estimate is bound by its bytes.
- 150 of the 809 fused MoE estimates are above their row, all of 8 to 4096 tokens and
  all bound by HBM bytes, which hold the weights of the experts the tokens are expected
  to touch: 10 at EP1, under `power_law_1.5` routing and at most 1.14 times the row,
  and 140 at EP2 and above, 121 of them under `balanced` routing. The highest is 32
  tokens of `balanced` routing over 16 of 896 experts at EP8 (hidden size 7168,
  intermediate size 3072, `fp8_block`), 0.529 ms against 0.109 ms: the row is shorter
  than the time the described HBM rate needs for the weights of the 64 experts the
  estimate counts for the rank. The lowest is one token of `power_law_1.5` routing at
  EP16 and `fp4`, 0.0012 ms against 0.0397 ms.

These ratios state how far the estimates are from the rows; they accept no accuracy of
the estimates, and no constant of an estimate is fitted to a row. An estimate above
its row is not a bound of that row: either the operation states more work than the
row did, or the row moved its bytes faster than the rate of the description. The
fused MoE points above are recorded as they are.

## V4.1 Fixed

The conditional Fixed test group contains 162 points. It supplies per-point
acceptance inputs; it does not independently predict speculative progress.
Its recorded TTFT accuracy gate remains unmet. Passing other metric gates or
reproducing the simulation does not change that decision.

The [Fixed workflow](../user/sglang-simulator-guide.md)
owns preparation and execution. Its workload and acceptance inputs remain
runtime inputs; the Simulator examples under `docs/examples/simulator/` give those
of the points they run. The separate 293-row native analysis
export and the earlier 40-point real-serving comparison are historical studies,
not additional generally supported configurations.

On the MI355X worker-segment rows above, collections of SGLang 0.5.22,
the 162 cases against the hardware row each
acceptance input names (mean absolute error; the reference before those rows, then
with them):

| Cases | Time per output token | End to end | Throughput per GPU | Time to the first token |
| --- | --- | --- | --- | --- |
| All (162) | 8.8% to 5.0% | 8.5% to 6.5% | 9.3% to 10.2% | 33.5% to 32.1% |
| TP2, no cached prefix (20) | 6.6% to 3.6% | 2.4% to 2.1% | 2.5% to 2.1% | 4.4% to 3.5% |
| TP2, cached prefix (70) | 12.8% to 6.6% | 12.0% to 7.3% | 10.4% to 12.1% | 32.4% to 28.8% |
| TP4, no cached prefix (16) | 1.9% to 1.9% | 2.8% to 1.8% | 2.6% to 1.7% | 4.5% to 3.2% |
| TP4, cached prefix (56) | 6.7% to 4.4% | 7.9% to 8.5% | 12.4% to 13.3% | 53.4% to 54.6% |

Simulated on rows of SGLang 0.5.21, the release the server examples name, the 162
cases differ from their simulation on those
collections (median over the cases, with the range): the mean time per output token by
+15.2% (+6.6% to +25.0%), the mean end-to-end time by +15.8% (+6.6% to +33.0%), the
throughput per GPU by -14.1% (-26.0% to -6.2%) and the mean time to the first token by
+48.0% (-17.8% to +550.4%). The time to the first token has two things that the
simulation on those collections has not. The later collection of the `server_prompt`
rows holds the decoding and the checks of the request body
([prompts before the scheduler](architecture/collector-v41.md#prompts-before-the-scheduler)):
14.2 ms for a request of 131072 token ids, where a row without them holds 1.1 ms. And
the simulated server sends the requests of a wave to the scheduler one after another
([integration](architecture/sglang-simulator-integration.md)), so the scheduler
prefills the first alone and the others after the prefill interval. With the earlier
collection of those rows and the prompts of a wave released together, the four
differences were +12.8% (+6.6%
to +21.5%), +12.9% (+5.8% to +21.0%), -11.5% (-17.4% to -5.5%) and +9.2% (-15.1% to
+33.6%).

One hardware measurement stands beside a simulation on rows of SGLang 0.5.21: 162 Fixed
points with the lengths and the concurrency of the run plan of 2026-11-28, on a real
SGLang 0.5.21 server of the InferenceX runtime on MI355X, with one accepted length
(2.84) for every point. The server had compiled the kernels of every shape before the
measured pass: a point with a cached prefix ran twice in one server process, and the
second pass counts. Mean absolute error of the simulation at that accepted length, the
time to the first token against the clock of the client:

| Points | Time per output token | End to end | Throughput per GPU | Time to the first token |
| --- | --- | --- | --- | --- |
| All (162) | 8.4% | 7.4% | 6.9% | 8.1% |
| Cached prefix (126) | 9.8% | 8.8% | 8.2% | 9.7% |
| No cached prefix (36) | 3.6% | 2.3% | 2.2% | 2.7% |

With the earlier collection of the `server_prompt` rows and the prompts of a wave
released together, the row of all 162 points reads 7.1%, 4.5%, 4.0% and 32.8%: the time to the first token is nearer the hardware,
and the other three are 1.3 to 2.9 points farther. The simulation is slower than that
hardware in the time per output token, by 7.8% in the mean (6.5% before); why is not
known. The points are not the cases of the table above, the client was written for the
measurement and is not AIPerf, and one accepted length stands for all points: the
measurement accepts no accuracy, and the TTFT gate stays unmet.

A Fixed case reproduces the means of a point and not the distribution over its
requests. On the Fixed hardware every request advances by its own number of tokens a
step, and the requests of one point differ by about half of their mean in the time per
output token (standard deviation over mean 40% to 59% by group; p90 1.5 to 2.7 times
the median, p99 2.3 to 3.3 times), at one request at once as at 32. A Fixed case is
given the mean accepted length of its point and advances every request by it, so its
requests are within 1% of one another. Over the 162 cases the median over the requests
of a simulated point lies 22% above that of its hardware point in the time per output
token and 15% in the end-to-end time; the p90 lies 42% and 36% below, the p99 58% and
49% below. The Fixed report states means only; no percentile of a Fixed case is a
prediction. AgentX cases run under the acceptance law on both sides, so this does not
apply to them.

- The throughput of the cached-prefix cases reads worse while their requests are
  nearer. A hardware pass of such a case at 2 to 32 requests at once is idle for 2.6%
  to 6.3% of a request per slot; a simulated pass for 0.3% to 1%, because its requests
  advance alike and a wave ends together. The simulated throughput of such a case reads
  3% to 6% high. With the idle time of the hardware pass added, the mean absolute error
  of the throughput over the 162 cases is 7.0%, against 8.2% for the reference before.
- At TP4 with a cached prefix the time per output token improves and the end-to-end
  time does not: what is short is the time to the first token, a tenth of a request of
  512 or 1024 output tokens.
- The time to the first token of the cached-prefix cases is short by the time a server
  needs for a request before its scheduler sees it. The Fixed cases come by token ids,
  and a simulated request is held by its `server_prompt` row of that path: 0.02 to 72
  ms a request, 3.4% of the time to the first token in the median, and under 0.8% of
  the end-to-end time of any case. Most of what a server spends on a request of token
  ids is the decoding of the request body, which the row does not hold, so these cases
  are as short as before. The table above is of the capture before the hold.
- A server sends the requests of a wave to its scheduler one after another, and the
  simulated server now does
  ([integration](architecture/sglang-simulator-integration.md)): the scheduler sees the
  first request of a wave before the others, prefills it alone and takes the others
  after the prefill interval, as the hardware does. The reference with the hold, then
  the reference of that change, against the same hardware rows:

  | Cases | Time per output token | End to end | Throughput per GPU | Time to the first token |
  | --- | --- | --- | --- | --- |
  | All (162) | 5.0% to 4.0% | 6.4% to 5.0% | 10.5% to 8.1% | 30.4% to 25.1% |
  | TP2, no cached prefix (20) | 3.6% to 3.6% | 2.1% to 2.1% | 2.1% to 2.1% | 3.5% to 3.5% |
  | TP2, cached prefix (70) | 6.6% to 5.2% | 7.1% to 5.9% | 12.4% to 10.6% | 26.2% to 25.9% |
  | TP4, no cached prefix (16) | 1.9% to 1.9% | 1.8% to 1.8% | 1.7% to 1.7% | 3.2% to 3.2% |
  | TP4, cached prefix (56) | 4.3% to 3.3% | 8.4% to 5.8% | 13.5% to 8.9% | 53.1% to 38.1% |

  123 cases changed, every case of more than one request at once but three without a
  cached prefix. Their time to the first token is nearer the hardware in 96 and farther
  in 27: 25 at TP2 with a cached prefix (8 of the 14 cases at 16 and at 32 requests at
  once each, 6 at 8, 3 at 4) and 2 at TP4 with two requests. Over the changed cases it
  is still short, by 27.9% in the mean against 32.3%: the stored `server_prompt` rows
  separate two requests of 131072 token ids by 1.4 ms, and a server by the time it decodes and checks
  the body of a request, which a
  [row collected from now on](architecture/collector-v41.md#prompts-before-the-scheduler)
  holds. The hardware of this group accepted naturally, and a simulated request was too
  fast end to end before this change (below), so a part of what the time per output
  token, the end-to-end time and the throughput gain here is one error against another.
- The Fixed hardware accepted naturally and sent random token ids; the rows are those
  of a server under the acceptance law of the AgentX benchmark that generates from
  text. In the cached-prefix cases the simulated request is 7.5% too fast end to end in
  the median.

### Static configurations

The numbers of this section are of the four collections at TP2 and TP4 on MI355X of
SGLang 0.5.22 above. No static result on rows of SGLang 0.5.21 is compared with
hardware.

The Built-in Estimator prices a Fixed configuration as a static configuration of
DeepSeek V4.1 ([static forward](architecture/deepseek-v41.md#static-forward)): the
requests of the batch start and end together, each advances by the mean accepted
length of its case, and a prefill chunk holds 16384 tokens. On the rows of the four
collections at TP2 and TP4 on MI355X, read in SILICON mode, all 162 configurations are
priced and every cost is a stored or an interpolated point. Against the hardware row each acceptance input
names (mean absolute error; the throughput of a static batch is its input and output
tokens over its end-to-end time):

| Requests at once | Cases | Time per output token | End to end | Throughput per GPU | Time to the first token |
| --- | --- | --- | --- | --- | --- |
| 1 | 36 | 1.5% | 0.9% | 1.4% | 15.3% |
| 2 | 18 | 7.2% | 8.6% | 12.4% | 54.9% |
| 4 | 18 | 12.9% | 10.4% | 16.4% | 40.5% |
| 8 | 36 | 46.3% | 18.8% | 32.8% | 58.3% |
| 16 | 36 | 101.0% | 18.8% | 34.5% | 56.3% |
| 32 | 18 | 170.0% | 14.5% | 26.2% | 32.3% |

- One request at once is what a static result models. The largest error of a case is
  4.2% in the time per output token and 2.9% end to end. The time to the first token
  is 1.6% off on average without a cached prefix (8 cases, 1.5 to 4.5 s) and 9 to 42
  ms short of 98 to 133 ms with one (28 cases): a static result holds no time of a
  request before its first forward.
- Several requests at once are not a static batch. The hardware ran a closed loop, in
  which a slot sends its next request when the last one ended, so its requests are at
  different places of their work; a static batch prefills together and then decodes
  together. Its end-to-end time is below the hardware's in 125 of the 126 cases, and
  without a cached prefix its time per output token is three times the hardware's in
  the median. The Simulator, which runs the scheduler, is the tool for these cases.

## V4.1 AgentX

The frozen nine-case test group retains a 3,600-second measurement horizon and its
original mean-interval definitions. Later upstream runs and CPU optimizations
are separate comparisons; parity between two runs does not erase known
differences from the hardware series of the study. The nine cases are `C01` to `C05` at
TP2, with 1, 4, 8, 16 and 32 users, and `C07` to `C10` at TP4, with 1, 2, 8 and 16 users.

On the MI355X worker-segment rows above, collections of SGLang 0.5.22,
the nine cases at 3,600 seconds against the hardware
series of the retained study (mean absolute error; the reference before those rows,
then with them): time between tokens 4.8% to 2.3%, end to end 9.5% to 6.2%, total
throughput 4.0% to 1.8%, time to the first token 46.2% to 22.2%. By case the time
between tokens is -0.4%, -1.6%, -1.7%, -3.9% and -7.8% (C01 to C05) and +0.3%, -0.7%,
-1.7% and -2.5% (C07 to C10).

No comparison of a simulation on rows of SGLang 0.5.21, the release the server examples
name, with the hardware series is stated. Simulated on
those rows, the nine cases differ from their simulation on the collections of SGLang
0.5.22: the
mean end-to-end time by +6.1% to +22.8% (+6.0% to +24.0% with the earlier collection of
the `server_prompt` rows and the prompts of a wave released together).

A simulated server holds a request for the time its `server_prompt` row gives before
the scheduler sees it. Without that the time to the first token was 27% to 83% short
and the end-to-end time 10.8% off; with it the time to the first token is 10% to 35%
short in every case (31%, 31%, 14%, 10% and 13% at C01 to C05; 35%, 34%, 22% and 11%
at C07 to C10) and no case passes the hardware. What is still short: a part of a
request that does not grow with its prompt (0.1 s in the hardware record of the
one-user case; whose it is, is not known), which the row does not hold, and the
prefill forwards that take several times their row (below).

With the prompts of a simulated server sent one after another, two of the nine cases
leave the tolerances of the reference before: the time to the first token of C02 is
13.4% longer (0.543 s to 0.616 s), and the total throughput of C09 is 2.0% higher with
1.1% more output tokens in the hour. The other metrics of the nine cases move by less
than 2%, and the cases of one user, C01 and C07, not at all.

On the collections of SGLang 0.5.22, every cost query of the measured Fixed passes is
answered by a row: with an analytic
model a thousand times slower all 162 cases give the same numbers. Before requests
were held for their prompt, eight of the nine AgentX cases did the same, and the case
of 32 users had one event of its hour priced by the analytic model, about 4 ms of it,
whose query was not identified. With requests held, the hour of that case takes
another course and no query of it is answered by the analytic model: a run that
writes every such query wrote none, and gave the numbers of the reference. The other
eight cases have not been run that way since. The smallest stored decode work is the
step after a prompt of 128 tokens.

On rows of SGLang 0.5.21 no Fixed case prices a query with the analytic model. Four of the
nine AgentX cases, C04, C05, C09 and C10, price at least one: no stored point has the
coordinates of the query or surrounds it, as the
[fallback summary](architecture/sglang-simulator-integration.md#query-diagnostics) in
their `server.log` reports.

A decode step whose proposal buffer is not yet on the device or does not hold the batch
is priced with the row of its work: on a served MI355X at TP2 the first decode forward
of a new server takes what the same batch takes with the buffer ready, within 0.2 ms at
1 to 32 users.

The hardware beside the rows, at TP2 and an hour a case: the median prefill forward is
its row and a minority takes several times its row (2% of the forwards at 32 users, 85%
of the excess); 41 pauses of 0.1 s to several seconds hold no forward at 32 users (0.9%
of the decode phase); the decode forwards after an admission are 2% to 5% above their
rows and return within about a hundred forwards. The cause of the pauses and of the
decode forwards is not known. With the
larger batches and longer waits that follow from them, the decode phase of a request is
1.1% longer on hardware than simulated at one user, 2.5% at 8, 4.3% at 16 and 9.8% at
32.

A prefill forward that takes several times its row compiles kernels. Triton compiles a
variant of a kernel the first time a forward needs it. Which variants a prefill needs
follows from the number of its new tokens (the power of two above it, and how its
buffers are aligned), the length of its prompt and the requests of its batch, so a
server meets new variants for as long as its prefills have new shapes. On a server of
the InferenceX image (SGLang 0.5.21, MI355X, TP2, trained weights, 131072 cached
tokens), 30 numbers of new tokens the server had not run took 1.07 s to the first
token in the median the first time, 19 of them more than 0.25 s, and 0.138 s the second
time. A server that recorded its compilations compiled 457 variants in 112.5 s, 167 of
them in 63 s while it served. Started again in the same container, where
`/root/.triton/cache` still held them, it needed 1.2 s for 388. In the InferenceX run of
one user 51% of the prefills of the hour took more than 0.25 s, 0.93 s on average,
against 0.135 s for the others. A server of a hardware run starts with an empty cache
directory. The rows are of forwards that compile nothing, and the Simulator charges no
compilation: beside such a run its time to the first token is short by it.

Use the [AgentX workflow](../user/sglang-simulator-guide.md)
and [Simulator support matrix](../user/sglang-simulator-support.md).
The AgentX example in `docs/examples/simulator/agentx-replay` supplies the inputs of C01
and C07 and lists the server limits, the concurrency and the `benchmark_id` of the nine
cases ([other configurations](../examples/simulator/agentx-replay/README.md#other-configurations)).
`simopus simulator --run` runs them; it verifies no source or revision.

## CPU Simulator

A CPU comparison establishes execution and repeatability for the identified
source, image, data and workload. It does not establish new GPU accuracy, and a
comparison without differences does not promote an image. A different image, SDK, upstream
source or data revision needs its own comparison. Host execution time and
simulated serving time are different metrics.

A simulation on rows of SGLang 0.5.21 does not reproduce the simulations of the Fixed and
AgentX studies on the collections of SGLang 0.5.22; [V4.1 Fixed](#v41-fixed) and
[V4.1 AgentX](#v41-agentx) state the differences. Generated
captures, timing comparisons and run logs belong in retained storage outside
Git. The [Docker entry](../../docker/README.md) owns the image, and the
[Simulator environment page](architecture/sglang-simulator-environment.md) describes the
environment a simulation runs in.

A short workload does not replace the nine-case, 3,600-second AgentX
group, and running a few Fixed points does not establish execution of all 162
points.

### Performance and memory

Performance comparisons apply to complete workloads with matching source,
client, data, runtime and host conditions. Preserve the original numerical
outputs and timing boundaries when assessing an optimization. Original reports
and their producer/input identities remain outside Git; no general speedup or
per-case wall-time guarantee follows from an earlier comparison.

The short AgentX workload still prepares the original client dataset before
measurement, so a shorter virtual window does not imply a smaller cold-start
memory requirement. Use the current
[CPU resource requirements](../user/sglang-simulator-setup.md#1-prepare-a-cpu-host),
including memory and output-space budgets, when selecting a host.

### Installed workflow

An earlier installed-wheel execution covered all 162 Fixed and nine AgentX cases
with their complete formal workloads and explicit detailed logging. Independent
readback verified the original lossless archives and reproduced both frozen
numerical comparison reports. This result applies to those recorded SDK and
runtime identities; it does not qualify later revisions or a different output
retention mode.

The [image and commands page](../user/sglang-simulator-cli.md) owns how a simulation
runs: one image built from the checkout and one `simopus simulator` command per
run.

## Analytical memory

The earlier memory studies cover named models, runtime settings and bounded
parameter/holdout sets. They do not establish general allocation or OOM
accuracy. The [resource design](architecture/resource-model.md) owns formulas,
scope and acceptance.

## Collection software

Without a GPU, a dry run checks the format of a job, its models and the Collections it
names ([dry run](../user/reference/cli.md#dry-run)), the SDK plans the work of a model
from a PerfDB, and every Collection is checked for consistency when the catalog of
collection adapters loads. Actual measurement and GPU accuracy require
their own evidence. A completed run establishes that its Collections executed and
that the rows of their reductions were stored. Its rows are prediction input; that a row has the identity prediction
queries and a plausible latency does not establish prediction accuracy.
Follow the [collection guide](../user/collector-guide.md), the
[collector architecture](architecture/collector.md) and the
[collector development constraints](native-implementation-details.md).

### Measured collection domains

Every domain uses `simopus collector --run` inside the SimOpus image and writes
its collection runs to the PerfDB. The
[measurement reference](reference/collector-measurements.md#catalog) lists the
Collection that supplies each operation.

The collection implementation below was exercised on eight MI350X GPUs, with
the former collector image, an SGLang 0.5.22 development build and the collect jobs
of schema version 2. Jobs of the current schema version, on
MI350X or MI355X, and Collections not listed here were not part of this
comparison.
The separate Qwen3.5 BF16 MI355X study above retains its original collection
and serving identities; it does not establish that these jobs were run on MI355X.

| Collection adapter | Executed on MI350X | Stored |
| --- | --- | --- |
| `generic` | `gemm`, `ffn_block`, `attn_prefill`, `attn_decode`, `fused_moe`, `allreduce` (two ranks) and `calibration` | Reduced rows |
| `deepseek-r1` | A TP1 job of DeepSeek-R1: `mla_prefill` and `mla_decode`, graph and eager | Reduced rows |
| `glm-5.2` | A TP1 job of GLM-5.2 | Reduced rows |
| `qwen3.5-397b-a17b` | A TP1 job of Qwen3.5, whose operations the `generic` Collections supply | Reduced rows |
| `kimi-k3` | A TP1 job of Kimi-K3: `kda_prefill`, `kda_decode`, `latent_moe` at TP1, `mla_prefill` and `mla_decode`. At TP8 on eight GPUs with the trained checkpoint: `trace_decode` and `latent_moe` | Reduced rows |
| `deepseek-v4.1-flash` | On two GPUs: `dspark_segments` with one run point and with the fifteen points of the former example job | Reduced rows |

The `dspark_segments` runs that stored reduced rows wrote nine rows for the one
point and 105 rows for the fifteen points of the former example job. Each run was then read
through the prediction side under its run id: `load_native_segment_assets`
found the run, and the stage API answered every row with an exact hit and the
stored latency.

The reduced rows were compared with the rows the
collector of the `main` branch wrote for the same plans and jobs on the
same host and image, including plans that name both execution modes and plans
of the BF16 Qwen3.5 description. Every row has the same identity: all columns
except the latency are equal, and neither side wrote a row the other did not.
The latencies agree within a few percent:

| Rows | Mode | Median ratio of the latency to the `main` row |
| --- | --- | --- |
| `gemm`, BF16 | eager / graph | 1.03 / 1.00 |
| `gemm`, FP8 block | eager / graph | 1.00 / 1.00 |
| `ffn_block` | eager / graph | 1.00 / 1.01 |
| `fused_moe`, FP8 block | eager / graph | 0.99 / 1.00 |
| `fused_moe`, BF16 | eager / graph | 1.02 / 1.00 |
| `mla_module`, prefill and decode | eager / graph | 1.01–1.03 / 0.98–1.00 |
| `kda_module`, prefill and decode | eager / graph | 1.00–1.01 / 1.00–1.02 |
| `attn`, prefill and decode | graph | 1.03 / 1.00 |
| `kimik3_latent_moe_prefill_module` | eager | 1.00 |
| `allreduce` | | 0.96 |
| `calibration` | | 1.01 |

Graph GEMM rows are a few microseconds, and single rows differ by up to a
third between two runs. The eager `attn_decode` point of the AITER
library is not stable on this stack with either collector: six repeated runs
of each gave about 0.17 ms five times and about 0.07 ms once. The Kimi-K3 TP8
`trace_decode` rows were not compared this way.

Not run on hardware:

| Collection | Reason |
| --- | --- |
| DeepSeek-V4-Pro `server_modules` | No checkpoint on the host |
| `mla_extend`, `mla_ragged_extend` | Not run |

Collection coverage follows the authored workload: the grid of a job entry, or the
work items of a complete plan. The attention-module Collections (`mla_*`,
`kda_*`) time one module of a dummy-weight model runner with two layers and load
no trained checkpoint. The `ffn_block` Collection times the gate, up and down GEMMs
of a dense MLP block as one target; it is not a full activation-module cost. A
completed job establishes its collected domain, not coverage of every model
configuration or accuracy of a complete prediction.

The run points of the DeepSeek V4.1 Flash `dspark_segments` Collection come from the
grid of the job that collects it. See
[V4.1 collection](architecture/collector-v41.md).

A collection records the GPU and the installed framework build observed where
it runs; a job names neither. Use `--plan` to collect an existing reviewed
[complete plan](../user/reference/collect-jobs.md#complete-plan), which is
refused on another GPU or framework release; a plan generated for another
release does not adapt a runtime, and a run on one GPU does not transfer
measurements to another.

## Sources and retained material

Original reports, raw measurements, receipts, plots and completed plans are
retained outside Git. The historical source index is available at this
repository revision:

```text
d695767b14bfd536055ee138d9b1cbf31e9cc218
```

An existing full-history checkout can inspect an original without restoring
the old directory into the current tree:

```bash
git show d695767b14bfd536055ee138d9b1cbf31e9cc218:docs/others/validation/README.md
```

Keep the original member names and bytes of a retained validation directory. A
clean public export may not include the original history, and restricted
evidence has no public download promise. Contact the study owner when the
original is needed; do not infer accuracy from an unavailable input.

The Simulator examples under `docs/examples/simulator/` hold the configurations this
checkout retains: the Fixed points they run and the nine AgentX configurations, C01 and
C07 as input files and the other seven as the values that differ from them.
Documentation contains explanations and compact editorial figure inputs.
