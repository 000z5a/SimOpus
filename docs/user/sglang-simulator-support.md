# SGLang Simulator support

These **Official** reproduction paths combine SimOpus costs with SGLang
Simulator for batching, prefix state, request progress and the virtual clock.
Set up the [SGLang Simulator environment](sglang-simulator-setup.md),
then follow the [SGLang Simulator guide](sglang-simulator-guide.md).
Model-forward prediction without a simulator is covered by the
[Built-in Estimator support matrix](built-in-estimator-support.md).

The support unit is **model, GPU, SGLang release of the costs, and case/configuration**.
The image runs the SGLang Simulator on the SGLang of its pinned base image, whatever
release the costs are of, and verifies no source or revision. The checkout the image is
built from names both, the simulator by its commit, so the SimOpus revision that every
result records names them.

The [`simopus simulator` command](sglang-simulator-cli.md) is experimental. Start with the
[first Fixed example](../examples/simulator/first-simulation/README.md).

## Scope and limits

| Limit | Where it is explained |
| --- | --- |
| **Fixed results are conditional.** Each Fixed point uses the mean accepted length measured at it, the mean tokens advanced per request per decode step, and its calibration inputs. The SGLang Simulator does not predict acceptance; changing the given value creates another conditional scenario | This page |
| **Fixed and AgentX are separate experiments.** AgentX keeps its own progress policy, replay protocol and request population; their errors and throughput denominators do not combine | [Comparison scope and accuracy](results.md#comparison-scope-and-accuracy) |
| **Latency and throughput use the virtual clock.** Host wall time measures how long the CPU took to run the simulation | [Choose the time boundary](../developer/reference/simulation-metrics.md#choose-the-time-boundary-first) |
| **A completed run is not an accuracy result.** Accuracy against GPU runs is stated per study | [Comparison scope and accuracy](results.md#comparison-scope-and-accuracy) |
| **A simulated server has compiled its kernels.** A DeepSeek-V4.1-Flash server compiles a kernel variant the first time a prefill needs it, which takes 0.3 s to several seconds, and keeps it in Triton's cache directory. The rows are of forwards after that, so a GPU run whose server starts with an empty cache has a longer time to the first token and a lower throughput than its simulation | [V4.1 AgentX](../developer/validation.md#v41-agentx) |
| **Rows name the SGLang release of the costs.** A row names the release of the collection runs its simulation reads, the `simulation.scheduler.backend_version` of its server configuration: 0.5.21 for DeepSeek-V4.1-Flash, the release its server examples name and read from the released PerfDB (`perfdb.sqlite`, published with a SimOpus release and not part of the checkout). The server that is simulated is the SGLang of the image's base, `lmsysorg/sglang-rocm:v0.5.22-rocm724-mi35x-20261029` (SGLang 0.5.22), with the SGLang Simulator the image build fetches; another SGLang installation is not this environment. No comparison of a simulation on 0.5.21 costs with hardware is stated: the [Fixed and AgentX comparisons](results.md#comparison-scope-and-accuracy) were computed on collections of the model with SGLang 0.5.22. The dimension ranges below neither add support for arbitrary combinations nor supply missing measurements | This page |

## Official

| Model | GPU | SGLang short version / recipe | Supported case/configuration | ISL/OSL or workload scope |
| --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash | MI355X | [0.5.21, conditional Fixed](sglang-simulator-guide.md) | Fixed: the 162 hardware points of the Fixed study, 18 geometries x 9 configurations; TP2 C={1,4,8,16,32}, TP4 C={1,2,8,16}; attention data parallelism (ADP) 1; each point's measured mean accepted length (AL) | Context={131072,262144}; OSL={1024,2048}; cold and cached points below |
| DeepSeek-V4.1-Flash | MI355X | [0.5.21, AgentX](sglang-simulator-guide.md) | The nine TP/concurrency configurations of the AgentX study ([table](../examples/simulator/agentx-replay/README.md#other-configurations)), including the supplied C01 example; 3600-second trace replay; ADP1; DP attention (DPA) off; monokernel off | Trace-defined multi-turn lengths and prefix states; not a fixed ISL/OSL grid |

**C** is client concurrency, **P** is cached-prefix length and **E** is new work
in this forward. Fixed's 18 geometries are:

- Cold, ISL {131072, 262144} x OSL {1024, 2048}: four.
- P=131072 x E {512, 1024, 2048} x OSL {1024, 2048}: six.
- P=262144 x E {512, 1024, 2048, 4096} x OSL {1024, 2048}: eight.
- ISL=P+E. Each geometry has the nine requested configurations above;
  client concurrency does not replace source-profile or buffer-capacity bounds.

Read the
[metric definitions](../developer/reference/simulation-metrics.md)
and [comparison limits](results.md#comparison-scope-and-accuracy) before comparing
these studies.

## User-configurable dimensions

The ranges below describe dimensions for workload studies. The maintained
Fixed and AgentX case sets are defined in the support table.

The checked-in [V4.1 text configuration](../../src/simopus/sdk/estimator/models/configs/deepseek-ai--DeepSeek-V4.1-Flash_config.json)
declares a context bound of **1048576 tokens**. Let **L** be the smaller of that
bound and the configured runtime limit; require **ISL + OSL <= L** for every
request. Suggested sweeps are starting points, not hard product limits, and each
value needs matching cost data in the PerfDB the run reads. Outside that data a run
stops with an explicit data error, or prices a forward with the analytic model,
until matching costs are collected.

| Dimension | Meaningful range | Suggested starting sweep | Combination conditions |
| --- | --- | --- | --- |
| Model / framework / GPU | Compatible V4.1-Flash revisions; reviewed SGLang 0.5-series adapters; MI355X deployments | Start from the supplied examples: costs of SGLang 0.5.21 in the image of SGLang 0.5.22 | Checkpoint structure, adapter/source identity and data realization must agree; a family range does not certify arbitrary unpatched builds |
| TP / EP / attention DP / PP | Valid sharding and placement using positive widths; PP no greater than model layer count | TP 1, 2, 4, 8, 16, 32; EP/DP 1, 2, 4, 8; PP 1, 2, 4 | Start at TP2/TP4 ADP1 references; expanding widths needs valid capacity, communication and progress semantics |
| Input/output lengths | ISL 1 to L-1; OSL 1 to L-ISL | ISL 512 to 262144 and longer where L permits; OSL 1, 128, 512, 1024, 2048, 4096, 8192 | Short and long requests may mix; preserve each request's lengths, not only the mean |
| Prefix reuse | Prefix length 0 through ISL; reuse/hit fractions 0 to 1 | Cold, 25%, 50%, 75%, full reuse | Token identity, cache capacity, eviction and multi-turn state determine actual hits; full reuse is not a zero-cost promise |
| Client concurrency, C | Positive integer counts, separately from server batch limits | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024 | Clients may queue; concurrency above capacity is a valid overload study, not extra GPU capacity |
| Arrival pattern / offered load | Fixed waves, replayed arrivals or explicit generated arrivals; idle periods or positive rates | 0.1, 0.5, 0.9, 1, 1.1, 1.5 times a declared baseline service capacity | Keep rate units and arrival distribution explicit; overload needs finite duration and a declared completion/cancellation policy |
| Scheduler batch / token budgets | Positive request/token limits within runtime context and memory budgets | Batch cap 1, 2, 4, 8, 16, 32, 64, 128, 256; token budget 512 to 32768 initially | Client concurrency, max running requests and actual forward batch are different dimensions |
| Prefill chunking / cache policy | Unchunked or a positive chunk budget; prefix reuse off/on with valid cache budgets | Unchunked; chunks 512, 1024, 2048, 4096, 8192, 16384, 32768 | Chunk and total token limits must be consistent; disabling prefix reuse does not remove decode KV requirements |
| Request mix / trace / duration | Fixed or variable per-request lengths; finite nonnegative request counts and positive replay horizons | Homogeneous, mixed short/long and multi-turn traces; zero-request idle control; 30-second smoke, 360/3600-second studies | No-request controls have no request-latency statistics; a short canary is not a full replay; changing a trace, horizon or seed creates a new workload identity |
| Execution / precision / topology | Eager/graph and checkpoint-consistent weight/KV formats on a realizable homogeneous deployment | Change one execution setting or node layout at a time | Preserve actual rank placement, memory, communication and adapter realization |
| Progress / acceptance assumptions | The selected decoding method's valid progress inputs; any probability is in [0,1] | Retained Fixed or AgentX policy first | Mean accepted length, proposal window and other progress inputs must agree; changing supplied acceptance is a conditional scenario, not an independent acceptance prediction |

Use the [guide](sglang-simulator-guide.md) for executable commands.
A Fixed point is named by its point ID: `isl133120-osl1024-tp2-adp1-c1-p131072` has
133120 input tokens, 131072 of them cached, 1024 output tokens, TP2, ADP1 and one
client. Its run uses the mean accepted length measured at the point. The synthetic
prompt contents and virtual clock limit comparisons with wall-clock serving
measurements.

## Portable CPU environment

The [SimOpus image](../../docker/README.md), built from the
checkout, supplies a public server runtime, the installed SDK, the model
configuration and tokenizer, and the fixed-length and AgentX clients; the Fixed and
AgentX inputs come from the [first simulation](../examples/simulator/first-simulation/README.md)
and the [AgentX replay](../examples/simulator/agentx-replay/README.md) examples of the checkout.
Mount a separately prepared PerfDB with the measurements and calibration inputs
the selected configuration requires. AgentX also needs its dataset/client cache mounted. `simopus simulator --run`
supports complete ten-wave fixed-length workloads, such as the Fixed points, and
complete 3,600-second AgentX workloads on Linux x86-64 hosts without GPU devices or
weights.

Use the [CPU setup guide](sglang-simulator-setup.md) to plan host
resources, build the image and choose a first workload.
Record the actual source, SDK and data versions with each run.
