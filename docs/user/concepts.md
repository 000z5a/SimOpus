# Concepts and terms

Look up a term from a guide, an example or command output. Each entry is one
sentence with a link to the page that owns the details. To run SimOpus first,
start with [Choose a workflow](README.md).

## How the parts fit

SimOpus times a model's operations once on the target GPU and reuses those
measurements on CPU:

1. **Collector** times the operations on the GPU and stores the results in **PerfDB**.
2. **Built-in Estimator** combines the stored costs into latency and throughput
   for one workload and deployment.
3. **Framework Simulator** runs a serving framework's own scheduler on CPU and
   advances a virtual clock with the same costs.

The **Unified Model Description (UMD)** lists the operations of a model, so
collection measures the operations and shapes that prediction later asks for.
The [architecture overview](../developer/architecture/overview.md) shows the
complete flow.

## Requests and metrics

| Term | Meaning | Details |
| --- | --- | --- |
| ISL, OSL | Input and output sequence length of one request, in tokens; `ISL512/OSL512` is a 512-token prompt with 512 output tokens. | [Reading the configurations](built-in-estimator-support.md#reading-the-configurations) |
| Forward | One execution of the model for a batch of requests. | [Static scopes](../examples/estimator/static-modes/README.md) |
| Prefill, decode | The two phases of a request: prefill processes the prompt and produces the first output token; each decode forward then produces one more token. | [Built-in Estimator metric conventions](../developer/reference/simulation-metrics.md#built-in-estimator-metric-conventions) |
| TTFT | Time to first token: the time until a request receives its first output token. | [Latency and interactivity](../developer/reference/simulation-metrics.md#latency-and-interactivity) |
| TPOT | Time per output token: the mean time of each output token after the first. | [Latency and interactivity](../developer/reference/simulation-metrics.md#latency-and-interactivity) |
| E2E latency | End-to-end latency of a complete request, also written E2EL. | [Latency and interactivity](../developer/reference/simulation-metrics.md#latency-and-interactivity) |
| Throughput per GPU | Tokens per second divided by the GPUs allocated to the deployment. | [Throughput](../developer/reference/simulation-metrics.md#throughput) |
| Interactivity | Output tokens per second that one user receives: the reciprocal of the mean interval between tokens. | [Latency and interactivity](../developer/reference/simulation-metrics.md#latency-and-interactivity) |
| Batch size | Requests processed together in one forward, written B; an input of the Built-in Estimator. Bp and Bd are the prefill and decode batch sizes. | [Reading the configurations](built-in-estimator-support.md#reading-the-configurations) |
| Client concurrency | Requests a client keeps active at once in a simulation, written C; the scheduler chooses the batch of each forward. | [SGLang Simulator support](sglang-simulator-support.md#user-configurable-dimensions) |
| KV cache | The attention keys and values kept for tokens already processed, so that later forwards reuse them. | [Prefix reuse and chunking](../examples/estimator/prefix-and-chunking/README.md) |
| Cached prefix | The leading prompt tokens that are already in the KV cache, written P; prefill computes the remaining tokens. | [Prefix reuse and chunking](../examples/estimator/prefix-and-chunking/README.md) |
| Chunked prefill | Prefill of a long prompt split into several forwards under a token budget, `chunked_prefill_size`. | [Prefix reuse and chunking](../examples/estimator/prefix-and-chunking/README.md) |

## Deployment and execution

| Term | Meaning | Details |
| --- | --- | --- |
| Modeled GPU | The GPU whose measurements a prediction uses, such as AMD Instinct MI350X or MI355X; the host that runs the prediction needs no GPU. | [Built-in Estimator support](built-in-estimator-support.md) |
| Static | An estimate for one fixed batch on one group of GPUs that runs both phases; `static_prefill`, `static_decode` and `static_e2e` cover prefill, the decode sequence or both. | [Static scopes](../examples/estimator/static-modes/README.md) |
| PD | Prefill/decode disaggregation: separate prefill and decode pools, each with its own placement and batch size, joined by KV-cache transfer. | [Separate prefill and decode](built-in-estimator-guide.md#separate-prefill-and-decode) |
| TP | Tensor parallelism: one copy of the model sharded across N GPUs that execute each forward together; `TP8` uses eight GPUs. | [User-configurable dimensions](built-in-estimator-support.md#user-configurable-dimensions) |
| EP, MoE TP | Expert parallelism distributes the experts of a mixture-of-experts (MoE) model across N ranks; MoE TP is the tensor-parallel width of the MoE layers. | [User-configurable dimensions](built-in-estimator-support.md#user-configurable-dimensions) |
| PP | Pipeline parallelism: the model's layers divided into N consecutive stages. | [User-configurable dimensions](built-in-estimator-support.md#user-configurable-dimensions) |
| Attention DP | Attention data parallelism, also written ADP: the number of attention groups, each processing its own share of the requests. | [User-configurable dimensions](built-in-estimator-support.md#user-configurable-dimensions) |
| BF16, FP8, MXFP4 | Number formats: 16-bit bfloat, 8-bit floating point and 4-bit microscaling floating point. They describe model weights, attention and the KV cache. | [Match the model precision](collector-guide.md#match-the-model-precision) |
| Eager, CUDA Graph | Execution modes: eager runs each operation as it is called; CUDA Graph replays a captured sequence of GPU operations. Prefill and decode select their mode independently. | [Select phase execution modes](built-in-estimator-guide.md#select-phase-execution-modes) |

## SimOpus components and data

| Term | Meaning | Details |
| --- | --- | --- |
| Built-in Estimator | The CPU workflow that combines measured operation costs with a simplified system model; its command is `simopus estimator`. | [Use the Built-in Estimator](built-in-estimator-guide.md) |
| Framework Simulator | The CPU workflow that runs a serving framework's native scheduling, batching and cache logic with SimOpus costs; its command is `simopus simulator`. | [Use SGLang Simulator](sglang-simulator-guide.md) |
| SGLang Simulator | The Framework Simulator for SGLang. | [Use SGLang Simulator](sglang-simulator-guide.md) |
| Collector | The GPU workflow that times a model's operations and stores them in PerfDB; its command is `simopus collector`. | [Collect measurements](collector-guide.md) |
| PerfDB | The SQLite file `perfdb.sqlite` that holds GPU descriptions, the operation registry, collection runs, their rows and calibration entries. | [PerfDB directory](built-in-estimator-setup.md#perfdb-directory) |
| Released PerfDB | The `perfdb.sqlite` that is published with a SimOpus release and is not part of the checkout; keep it in a directory of your own, which is then your PerfDB directory. | [PerfDB directory](built-in-estimator-setup.md#perfdb-directory) |
| UMD | Unified Model Description: a model's operations, their shapes and how their costs combine, shared by collection and prediction. | [UMD](../developer/architecture/umd.md) |
| CollectPlan | The operations and shapes to measure for a model, derived from UMD. | [Collection and estimation](../developer/architecture/umd.md#collection-and-estimation) |
| Collection adapter | How one model is collected; every model has one collection adapter, and `generic` collects operations that do not depend on a model. | [Collection adapters and Collections](collector-guide.md#collection-adapters-and-collections) |
| Collection | One way of collecting within a collection adapter: the operations it supplies and how they are run and timed. | [Collection adapters and Collections](collector-guide.md#collection-adapters-and-collections) |
| Invocation | One collect command, stored as a row of the table `invocation` with its command line and complete plan; it adds one run per model and one for the operations without a model. | [Complete plan](reference/collect-jobs.md#complete-plan) |
| Run | One SDK `collect` call for a model or model-free operations on a single GPU model, using one or more devices; it holds the rows of its Collections and their software stack. A prediction reads the `completed` runs it names. | [What a run stores](collector-guide.md#what-a-run-stores) |
| Dry run | `simopus collector --run --dry-run`: what a collection does before it registers its run. It assesses the collection, registers no run and stores no row. | [Dry run](reference/cli.md#dry-run) |
| Row | One stored measurement, for example the latency of one operation at one shape. | [Rows](collector-guide.md#rows) |
| Collection time | The UTC minute a collection started, such as `2026-10-20T04:35Z`; a recipe names the runs it reads by it in `perfdb.collected_at`. | [From collection to prediction](collector-guide.md#from-collection-to-prediction) |
| Calibration entry | A name and JSON value stored beside the rows, holding parameters that a prediction applies. | [Calibration](../developer/architecture/perfdb.md#calibration) |
| Database mode | The policy for a cost that PerfDB does not hold: `SILICON` requires measured costs, `HYBRID` permits the implemented alternatives, and `SOL` reads no measurement and uses them alone. | [Database modes](reference/api.md#database-modes-and-fallback-diagnostics) |
| Scratch directory | The directory, named by `SIMOPUS_SCRATCH_DIR`, where a collection and the programs it starts write while it executes; nothing reads it once the collection has ended. | [Scratch and cache directories](../developer/runbooks/standard-collection.md#scratch-and-cache-directories) |
| Cache directory | The directory, named by `SIMOPUS_CACHE_DIR`, that holds what a later collection or prediction uses again, such as compiled kernels and downloaded datasets. | [Scratch and cache directories](../developer/runbooks/standard-collection.md#scratch-and-cache-directories) |
| Work directory | The directory, named by `SIMOPUS_WORK_DIR`, that holds the scratch and cache directories unless their variables name other places; `/work` in the SimOpus image. | [Directories](../developer/reference/environment-variables.md#directories) |

## Predictions and results

| Term | Meaning | Details |
| --- | --- | --- |
| Prediction | One estimate made by the Built-in Estimator or by a simulator. | [Results and validation](results.md) |
| Recipe | A YAML or JSON file for `simopus estimator --run` that names the model, GPU, framework release, the collections it reads, request lengths and the settings to vary. | [Recipe prediction](reference/cli.md#recipe-prediction) |
| Case | One workload and runtime configuration that a recipe expands to; one row of `summary.csv`. | [Recipe prediction](reference/cli.md#recipe-prediction) |
| Release | The result directory of one recipe run: `summary.csv`, the manifest and the detailed costs. | [Read a prediction release](results.md#read-a-prediction-release) |
| Substitution | A cost lookup answered by a different measured configuration than the requested one, reported in `has_substitutions` and `substitutions`. | [Which configuration supplied the costs](results.md#check-which-configuration-supplied-the-costs) |
| Model-forward scope | The time of the model's own computation for a given batch and lengths; the scope of Built-in Estimator results. | [Comparison scope](results.md#comparison-scope-and-accuracy) |
| Serving scope | Model-forward time together with request arrival, queueing, scheduling and cache behavior; the scope of simulator results. | [Comparison scope](results.md#comparison-scope-and-accuracy) |
| Virtual clock | The simulated serving time of a simulator run, advanced by predicted costs; latency and throughput use virtual seconds, separately from the host's wall time. | [Choose the time boundary first](../developer/reference/simulation-metrics.md#choose-the-time-boundary-first) |
| Fixed | A study of 162 hardware points, such as `isl131584-osl1024-tp2-adp1-c4-p131072`. The SGLang Simulator runs each as a fixed-length workload with ten formal waves and the mean accepted length measured at that point. | [SGLang Simulator support](sglang-simulator-support.md#scope-and-limits) |
| AgentX | Replay of a supplied multi-turn agentic trace through AgentX Harness, the AIPerf-derived client. | [Replay an AgentX workload](../examples/simulator/agentx-replay/README.md) |
| Mean accepted length | Tokens that a request advances per speculative decode step. The server configuration of a Fixed point gives the value measured at the point as `mean_acceptance`; also shown as mean tokens/step. | [Compare Fixed workloads](../examples/simulator/fixed-comparison/README.md#understand-the-selected-inputs) |
| Official, Experimental | Support tiers: Official rows are the maintained reference workloads, with `official-support-` recipes; Experimental covers implemented paths outside that set. | [Built-in Estimator support](built-in-estimator-support.md) |
