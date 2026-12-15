# Collector architecture

The collector runs a measured target on a GPU node and stores what it measured
in the PerfDB. One generic flow serves every model. What differs between
models is declared, not coded into the flow.

```python
from simopus.sdk import CollectConfig, collect_measurements

results = collect_measurements(CollectConfig(
    gpu="mi355x", perfdb_dir="/data/perfdb", collect_plan=plan))
results[0].rows         # 4
```

The [measurement reference](../reference/collector-measurements.md) lists every
Collection with what it times and stores.

## Ownership and public entry points

| Owner | Responsibility |
| --- | --- |
| CLI Collector | Collect jobs, worker processes, GPU checks, the assessment before the run, the dry run |
| SDK Collector | The session, collection adapter classes, tasks, timers, attachment, records and reduction |
| PerfDB | The operation registry, the row classes, the SQLite schema derived from them, the store functions, the runs, what a prediction reads of the runs it names, and lookup |
| Shared contracts | CollectPlan |

Applications call named interfaces from `simopus.sdk`: `CollectConfig`,
`collect_measurements`, `CollectResult`, `plan_work`, `list_collections`
and the collection adapter, record and catalog names. The CLI uses them for
`simopus collector --run`. SDK code does not import CLI modules.

`simopus collector --run --config JOB` runs inside the
[collector container](../../../docker/README.md). The
[collect job reference](../../user/reference/collect-jobs.md) owns the job
file, its command-line options and the complete plan. Collection requires
an existing writable PerfDB and never creates one. The
[collection runbook](../runbooks/standard-collection.md) owns the commands; the
[user guide](../../user/collector-guide.md) owns setup.

## Entities

Four entities take part in a collection.

| Entity | Layer | What it holds |
| --- | --- | --- |
| Model | — | Geometry, graph and weight identity. It knows nothing about collection |
| Task | Implementation | How the target is started, driven and stopped |
| Timer | Implementation | How time is recorded, and how a recording becomes records |
| Collection adapter | Decision | How one model is collected: its Collections |

A **collection adapter** (the SDK's `CollectionAdapter` class) has **Collections**. A Collection names:

- the operations it supplies (registry names of the operation registry);
- one task and one timer;
- the region table: region names and the two edges of each;
- the observation table: which CPU-side facts are read at which locations;
- the pass sequence: labels, warmups, repetitions, the window one sample
  spans, which regions a pass marks and, for a pass that measures the target
  without the Collection's timer in it, a timer of its own;
- a reduction (`Collection.reduce`): the function that turns what the
  Collection collected into the [rows it stores](#what-a-run-stores).

The [development constraints](../native-implementation-details.md#a-collection)
list every part, including the optional ones.

There is exactly one collection adapter class per model in the code, plus the model-free
`generic` collection adapter. A runtime instance is one collection adapter with one of its Collections, so
it holds one model, one task and one timer.

Tasks:

| Task | How the target runs |
| --- | --- |
| `simple` | A builder prepares the inputs of a run point and the task calls the prepared callables in its own process. An optional fixture is built once when the task starts, for example a model runner with dummy weights |
| `torchrun` | The same builder runs in every rank of a `torchrun` process group. Run points that need the same number of ranks and the same values of the task's `launch` inputs share one launch; every launch is one start of the target, executed as a unit of its own. A pass with a timer of its own gets a second launch of the same run points within that unit |
| `server` | An SGLang server is started as a child process group and driven over HTTP. The parallel layout the run points of an execution need comes after the job's server arguments, and a server that reports another one is stopped. A server that does not answer its health check within an hour is stopped |
| `engine` | A resident SGLang Engine is built once when the task starts and driven through its own RPC. State is restored between repetitions |

Timers:

| Timer | Recording | Clock stored on each sample |
| --- | --- | --- |
| `simple` | Marks at the two edges of a region | `perf_counter`, `cuda_event` or `graph_event`; `stub` records a fixed value in place of a measurement |
| `profiler` | A `torch.profiler` (Kineto) trace, delimited by named spans | `profiler` |
| `rocprof` | A `rocprofv3` kernel trace, delimited by marker kernels | `rocprof` |

The measurement reference states
[what each clock marks](../reference/collector-measurements.md#how-a-run-point-is-executed).

## Layers

| Layer | Contents | Rule |
| --- | --- | --- |
| Implementation | Tasks, timers, locators, delivery, records and the shared parts of reduction | Shared across models. Names no model and no operation |
| Decision | Collection adapter classes, their Collections and the reduction of each Collection | Chooses among the mechanisms. May hold a small amount of code that only its model needs |

Model-specific code in a collection adapter is limited to hooks the mechanisms call:
`build_config` (rewrite the model configuration before the measured object is
built), `after_load` (patch the loaded object), `inputs` and `run_points` (map
plan work items to run points), `run_environment` (the settings every worker of a
run of the model holds, given the Collections the run executes), edge predicates, observation capture functions,
request builders, server layouts (`ServerTask.layout`: the parallel layout, as
`ServerArgs` fields, that the run points of a server need) and reductions. Through
`run_environment` the Kimi-K3 adapter declares what its server is started with.
`SGLANG_USE_AITER=1` and `SGLANG_MLA_DECODE_TUNE=1` for every run: the model is served
with the Triton attention backend and the tuned geometry of its MLA decode kernel in a
build with AITER on, and its attention modules are measured that way
([one process per kernel source](#one-process-per-kernel-source)).
`AITER_SITUV2_A8W4=1` for every run, so
that its MXFP4 experts run with FP8 activations, the path that supports expert
parallelism, and `SGLANG_AITER_K3_OPT=1` for a run that executes `kimi-k3/trace_decode`.
SGLang reads the last one when its MXFP4 quantization modules are imported: every worker of
that run holds it, those of the generic Collections included, and a run of the module
Collections alone does not. A task receives the collection adapter and the Collection through its
`CollectionContext` and asks them; it never branches on a model name.

Builders and fixtures are implementation-layer code named by reference
(`"package.module:function"`), so declaring a Collection imports no GPU library.

## Attachment

Attachment is how a timer's marks and a Collection's observations reach the code
they concern. It has three independent parts.

### Delivery

Delivery carries collector code into the process where the located code runs.
The task owns it and states which mechanisms it offers:

| Task | Delivery | How |
| --- | --- | --- |
| `simple` | `same_process` | The task calls the target itself |
| `torchrun` | `rank_entry` | `torchrun` starts the collector's rank entry module in every rank |
| `torchrun` | `command_wrap` | A trace timer wraps the launch command, for example with `rocprofv3` |
| `server` | `process_start` | Every Python process in the server tree loads the startup directory first on its `PYTHONPATH`. Its `sitecustomize.py` reads the adapter and Collection names from the adjacent `probe.json` and installs the timer before the framework is imported. A failure stops that process at startup |
| `server` | `http_control` | The timer starts and stops its recording through the server's HTTP endpoints |
| `engine` | `worker_entry` | The Engine starts its scheduler processes through the collector's entry, which wraps the located methods before the framework builds anything |
| `engine` | `rpc_control` | One collection request per pass, executed on every rank inside the scheduler |

`same_process`, `rank_entry` and `worker_entry` put collector code into the
target process. All three install the same `InProcessDelivery`, which wraps the
methods the Collection locates.

### Locators

A locator names a code location without saying what happens there.

| Locator | Location |
| --- | --- |
| `Call(name)` | A callable the task itself calls, by the name the builder prepared it under |
| `Method(owner, name)` | A method or module-level function, by import path. With `scope="context"` the location is the context manager the method returns |
| `ModulePath(pattern)` | `torch.nn.Module` objects of the loaded model whose `named_modules()` path matches. Named groups fill the region name template |
| `GraphNode(owner, name)` | A method whose mark is issued during graph capture, so the mark becomes a node of the graph and replays with it |
| `Marked(in_graph)` | A location no import path can name, for example a class a factory returns. The fixture that builds it calls the marker itself |

An **edge** is the entry or the exit of a located call. A predicate (`when`)
narrows an edge to the calls it accepts, so one location can serve several
regions.

### Markers

A marker is what a timer leaves at an edge. The timer owns it.

| Timer and clock | Marker | Locators it can mark | Delivery it needs |
| --- | --- | --- | --- |
| `simple`, `perf_counter` or `cuda_event` | Event pair | `Call`, `Method`, `Marked` | One of `same_process`, `rank_entry`, `worker_entry` |
| `simple`, `graph_event` | In-graph timing event | `GraphNode`, `Marked` | One of `same_process`, `rank_entry`, `worker_entry` |
| `profiler` | Named span | `ModulePath`, `Method` (of a class) | `process_start` and `http_control` |
| `rocprof` | Marker kernel | `Call`, `Method`, `GraphNode`, `Marked` | `command_wrap` and `rank_entry` |

### Regions and observations

A **region** is a start edge and an end edge. `Region.around(name, locator)`
is the region from the entry to the exit of one location. One occurrence of a
region is one sample.

```python
Region("prefill_preamble",
       Edge(worker_forward, "entry", in_prefill),
       Edge(target_forward, "entry", in_prefill))
```

An **observation** uses the same locators and records CPU-side facts at one
edge: its capture function receives the located call and returns the facts by
key. An observation is located at a `Method` or `GraphNode` location. At an
entry edge it is captured before the marks of that edge, at an exit edge after
them, so the capture stays outside a region that shares the edge.

`check_collection` runs before anything starts. It rejects a Collection whose
parts do not fit together: a timer that cannot mark a region's locator kind, a
task that cannot reach a located edge or offers no delivery the timer needs, a
`graph_event` clock without a `GraphScope` saying where graphs are captured
and replayed. The
[development constraints](../native-implementation-details.md#a-collection)
list every rule.

## The collection flow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/simopus-collector-flow-dark.svg">
  <img alt="Collector lifecycle: route the work to Collections and register one run, start the task of each Collection and execute its passes, reduce what was collected to row objects and store them through the PerfDB, then close the run." src="../../assets/simopus-collector-flow.svg">
</picture>

`collect` in the session module is the one flow every collection follows. It
names no model and no operation.

1. **Route.** `plan_work` turns the configuration into work units, one per
   Collection. A CollectPlan is expanded into work items: one per operation,
   shape and kernel source. An item whose shape names `model_path` goes to that
   model's collection adapter. Any other item goes to `generic` when it supplies the
   operation, and otherwise to the one model of the plan whose collection adapter does; an
   operation that several plan models supply is an error. The Collection that
   supplies the item's operation turns its items into run points; equal inputs
   run once. The `collection_adapter` and `collections` selection is applied while routing,
   so work it excludes does not have to be routable; with `collection_adapter` alone, an
   item of that collection adapter that none of its Collections supplies is still an error.
2. **Check.** Every Collection is checked with `check_collection`. A Collection
   without a reduction is refused here, before the run is registered. So is
   work that reaches the collection adapters of several models: a run holds the
   model-specific rows of one model.
3. **Register.** The call becomes one row of the `run` table with status
   `running`, its GPU, which must be described in the PerfDB, and the
   invocation of the collect command it belongs to, when there is one. A run that belongs to a model gets its
   `run_model` row here: the work of a plan for one model belongs to that
   model, its `generic` operations included. A plan of operations without a model
   belongs to none. A run the caller registered is bound to that model here
   (`store.bind_run_model`), and refused when it belongs to another. Every
   start of a target takes the next place among the starts of the run
   (`store.allocate_starts`), the `position` of its run-level rows: a Collection is one
   unit, and a Collection whose task starts its target once per group of run points (a
   `torchrun` rank group per number of ranks and per value of its `launch` inputs) is one
   unit per start. Steps 4 to 6 follow for every unit, one unit after the other.
4. **Start.** The software stack is probed and recorded on the run: the serving
   framework, its installed build and the operator libraries. The task
   prepares on CPU, then starts the target with the delivery in place.
5. **Execute.** The task executes the pass sequence over the run points. Each
   pass runs its warmups untimed, then its repetitions with the marks armed.
   A timer can disturb what it times: a kernel trace wraps the launch and puts
   marker kernels into the graphs. A pass that names a timer of its own is
   therefore executed in a launch of its own (the `torchrun` task): timed by
   that timer, with the regions the pass marks and nothing of the Collection's
   timer in the ranks or around the command. `kimi-k3/trace_decode` times its
   decode steps that way and traces them in a second launch.
6. **Store.** The records are kept in memory until the run points are
   executed. The reduction of the Collection turns them into
   [row objects](#what-a-run-stores), which are stored through the PerfDB all
   or none. Calibration entries the reduction returns are stored by name. In a
   unit with several workers, every worker does this for the run points it
   executed.
7. **End.** The run ends `completed` when every unit completed. A unit that
   fails stops the session and the run ends `failed`; later Collections are not
   started, and the rows of the units before it stay in the run, with those of
   the workers of the failed unit that completed.

Every `collect` call collects all of its work into one new run. Nothing is resumed,
skipped because the PerfDB already holds it, or compared with stored data. A
caller that registered a run itself names it as `CollectConfig.run_id`: the
call stores its rows under that run and leaves it running.

The CLI calls `collect` once for each part of the
[complete plan](../../user/reference/collect-jobs.md#complete-plan): the plan
of each model and the plan of the operations that belong to no model. Before
the first part it
stores the command line and the complete plan as one row of the `invocation`
table (`start_invocation`), with the runtime image the command measures in and
the commit of the SimOpus that runs it, and every run of the command names
that row.

When the CLI drives the session, each Collection executes in one or more
worker processes. Each worker releases its GPU context when it exits.

```text
python -m simopus.sdk.collector.worker [<process id of the session>]
```

The session stores the unit specification of a worker as a row of the table
`run_worker` before it starts the worker, and the worker reads the same
specification from standard input, a pipe. The session gives the worker its
own process id: a worker that finds another process as its parent executes
nothing ([ending early](#ending-early)). The argument is optional, and a
worker that is started without it compares nothing. What it and the
processes its task
starts write to standard output and standard error appears on the same stream
of the session's process while the worker runs, and is stored in the run
(`run.stdout`, `run.stderr`) when the worker and the workers that ran beside
it have ended. The session writes no file: what a collection produces goes to
the PerfDB directly. The
[worker reference](../reference/api.md#collection-worker-internal) owns the
specification, the streams and the error of a worker that fails.

`collect_measurements` executes the units in the caller's process instead,
except the units that need worker processes: spread units and units whose
task isolates kernel sources or run points. A unit that executes in the caller's process
writes to the caller's standard output and standard error itself, and nothing
of that is stored. What a rank group or a server that its task starts writes is
stored in the run like the output of a worker, and written to the caller's
streams when the unit has ended.

Run points of a Collection whose task allows it (`SimpleTask(spread=True)`)
can be spread over `parallel_workers` worker processes, one device each. A
Collection, or one kernel source of it, with fewer run points than
`parallel_workers` is spread over one worker for each run point: no parallel
worker starts without one. Every worker stores into the same run and reduces
the run points it executed.

### Ending early

A collection starts processes that hold GPUs: its workers, and the target of
each task (an SGLang server with its scheduler processes, a `torchrun` rank
group, the scheduler processes of an Engine). When the collection ends before
its work is done, each process is stopped by the one that started it:

| Who | Stops | How |
| --- | --- | --- |
| The collect command | The session | SIGTERM (`kill`, `docker stop`, a cancelled job) raises the interrupt that Ctrl-C raises. From its first interrupt on, Ctrl-C or SIGTERM, the command takes no notice of SIGTERM until it has ended; it handles the signal and does not ignore it, so what it starts in that time, the check of the GPUs after the Collection, can still be told to end. The session ends its workers, and the run that the command is in ends `failed`. A command that finds SIGINT ignored leaves it ignored |
| The session | Its workers | It tells every worker that still runs to end (SIGTERM) and kills one that has not ended 5 seconds later. A second interrupt during those seconds (Ctrl-C again) kills them at once |
| A worker | Its task | Told to end, the worker ends as on an interrupt, so `stop()` of its task runs on the way out |
| A task | Its target | `simopus.utils.processes.stop` sends SIGTERM to the process group of the server or of `torchrun`, waits until it has ended, 120 or 60 seconds at most, and kills what is left of the group. `torchrun` ends its ranks when it is told to end, and kills them after 30 seconds. An Engine ends its scheduler processes in `shutdown()` |

Two cases do not depend on the process that started another one still
running.

- **A worker that was killed, or a task that left a process.** A worker and
  every process its task starts write to the two streams of the worker. When
  the workers of a unit have ended, the session kills every process whose
  standard output or standard error is one of those streams. It then waits
  until every process it killed has ended, its workers among them, and none
  writes to those streams any more, 30 seconds at most: a process with much
  memory or a GPU context takes seconds to end after its kill, and writes to
  no stream while it does. The session names in a warning the processes that
  have not ended then.
  A resource tracker of Python among the writers is left to end by itself: it
  removes the shared memory that the killed processes had created through
  Python, such as the message queue of an SGLang rank group, and it holds no
  GPU. It ends when the last process that holds its pipe has ended, the
  process that started it or one that got the pipe from it. The session kills
  a tracker that still runs 5 seconds after the processes it killed have
  ended, and every tracker when the 30 seconds are over. A tracker that was
  still starting then has removed nothing, and neither has one whose pipe a
  process holds that the session does not find. An interrupt of the wait
  leaves the trackers to themselves.
  What a killed process had created in `/dev/shm` without Python stays there,
  outside a container until someone removes it.
  A process keeps its standard streams when it leaves the process group
  and the session of the one that started it, as an SGLang server and every
  `torchrun` rank do, and when that one has ended. The environment of a
  process does not identify it: an SGLang scheduler sets its process title
  (`setproctitle`), which overwrites the environment that `/proc` shows.
- **A session that was killed.** A worker asks the kernel for SIGTERM when
  the process that started it has ended (`PR_SET_PDEATHSIG`), and stops its
  target as above. The kernel tells of an end that follows the request: a
  worker whose session had ended before finds that its parent is not the
  process the session named to it, and ends before it reads its
  specification. Nothing ends the run, which stays `running`, and nothing
  kills a worker that does not end: one that is
  busy in native code hears the signal when that code returns.

The session starts a worker in a session of its own: Ctrl-C in a terminal
reaches the collect command, which ends its workers, and not the workers at
the same time. The
[runbook](../runbooks/standard-collection.md#a-collection-that-ends-early)
says what the operator sees.

### One process per kernel source

SGLang reads the settings that select a kernel source, for example
`SGLANG_USE_AITER`, when its adapters are imported, and keeps what it read.
A process that changes the environment afterwards still runs the library it
imported with, so its rows would name one kernel source and hold the timings
of another. A task whose builders import such adapters says so
(`SimpleTask(isolate_sources=True)`), and the session then guarantees that a
process measures one kernel source only:

| Step | What happens |
| --- | --- |
| Group | The run points of the unit are grouped by `kernel_source`, in the order the sources first appear. A run point without one is an error |
| Check | The environment of every source is read from the `kernel_source` table of the PerfDB before any worker starts. A source without an entry, or one whose environment would change the device placement (`HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`), fails the run |
| Start | Each group runs in worker processes of its own, one group after the other; within a group the run points are spread over the parallel workers as usual. The worker's environment holds the settings of its source from the start, and nothing the configuration passes as `environment` replaces them. In a Collection of the model's own collection adapter, a variable that adapter declares (`run_environment`) keeps the declared value and the source does not set it: the model is served that way. A Kimi-K3 attention module therefore runs with AITER on under the kernel source `triton`, which names its attention backend |
| Bind | The worker binds the source before anything else, then its device, then freezes the settings it holds. A builder that asks for another source in that process fails |
| Verify | After the last pass the settings must still be what the worker froze; otherwise the worker stores no row and the run fails |

This also applies with one worker and when the SDK drives the session. A
worker bound to a source receives its logical device in the worker specification.
The first worker uses device 0 by default. The caller can select devices with
`parallel_gpus` or `--parallel-gpus`. The worker calls `torch.cuda.set_device`
before loading the native adapter. Task code receives the GPU model in
`CollectionContext.gpu` and the assigned logical index in `CollectionContext.device`.
The worker also gets private temporary files and a
private copy of every explicit AITER
tuning table (`AITER_CONFIG_*` naming CSV files). A table the environment does
not name is left to AITER's own discovery; no table is guessed.

The [catalog](../reference/collector-measurements.md#catalog) names the
Collections whose task isolates kernel sources. For MLA, DSA and KDA module
Collections (`SimpleTask(isolate_points=True)`), the session starts a fresh
worker for each run point with the source's environment. Each worker builds
one dummy-weight SGLang runner, executes the point's passes and stores its rows
before exiting. These Collections may be spread too: with parallel workers,
each device executes the points it was given one after the other, and the
devices execute at the same time. After a point failed, no further point
starts; the points that run end first.

### Devices and container

A job selects no devices and describes no container. The operator passes the
GPU device nodes to the container and selects the GPUs with
`HIP_VISIBLE_DEVICES`. The ranks a task starts must fit the visible devices;
worker count does not substitute for ranks. The CLI observes the platform of
a collection where the command runs: the GPU from the visible devices and the
framework build from the installed distribution or the local `--framework-build`
option. When the CLI drives the session,
it checks the GPUs with `rocm-smi` before the first Collection of a run and
after each of its Collections (after each start of the target, for a Collection
whose task starts it once per group of run points), and stores every check as
one row of the table
`run_gpu_check` ([GPU check](../runbooks/standard-collection.md#gpu-check)). It
does so as the observer of the session
([`RunObserver`](../reference/api.md#collection-sdk-contracts)), which the
session calls before each unit executes and after it executed. The check
is an observation: a busy GPU or a failing check command alone does not stop
collection; the [assessment](#collection-assessment) before the first run is
what checks the node. A job describes work on the observed platform. The local
`--framework-build` option supplies the exact framework build for planning,
assessment and recording when needed. Otherwise the installed distribution
must supply it. The worker receives any explicitly declared library versions
in its specification, and detects the remaining components locally. Of the
environment of a worker process, its specification (`run_worker.spec`) holds
what the collection added: `environment`, the variables of
`CollectConfig.environment` and those the collection adapter of the model
declares, and `source_environment`, the settings of the kernel source the
worker is bound to, without a variable the adapter declares for a Collection of
its own. What the worker inherits from the collect process
(`HIP_VISIBLE_DEVICES`, the `ENV` of the image, `docker run -e`) is not stored.

### Working files

A task writes what has to be a file while it executes into a working
directory of its own (`CollectionContext.work_dir`):
`run-<run_id>/<adapter>/<collection>/<execution>/` in the scratch directory, with
a random `<execution>`. These files are the specification and the records of
the ranks of a `torchrun` launch, the run points and the pass records of an
Engine, the startup directory of a server, what a fixture needs as files, such as the model directory the runner
of a `simple` task is built from, and the trace files of a trace timer. None
of them is stored in the PerfDB, and neither the task nor the session removes
them: they stay when the run has ended, and nothing reads them again. A trace
file is extracted into records and stays where it was written. Every worker
process has a private directory beside them, `w<shard>-<random>/` in the
directory of the run. Its `tmp/` is the temporary directory of the worker and
of the processes it starts, and a worker that is given a device keeps its
copies of tuning tables in `aiter_configs/` of its private directory. Before
it imports a GPU library, the worker
also names the cache directory of each piece of software it runs, whatever
its environment or the environment of the collection named for them before:
in the cache directory for the two caches that collections can share, so that
a later collection uses again what this one compiles, and among the files of
the run or of the worker for the others. A unit that executes in the process of the session keeps the
temporary directory and the caches of that process.
Each worker logs its working directory. The runbook owns the
[scratch and cache directories](../runbooks/standard-collection.md#scratch-and-cache-directories)
and [lists the working files](../runbooks/standard-collection.md#logs-and-run-files)
of each task.

## What a run stores

A run stores what the reductions of its Collections return: row objects of the
PerfDB row classes and, for a Collection that derives parameters for
prediction, calibration entries. The records a reduction reads (samples, GPU
kernel events and facts) stay in the collector's memory and are
not stored.
Beside its rows a run holds
[what it records about itself](perfdb.md#what-a-run-records-about-itself): what
its workers were given to execute, their run points included, the output of its
workers and the GPU checks around its Collections, which no prediction reads.

A reduction is the function a Collection names as `reduce`. It runs once per
execution of the Collection, after the last pass, and receives a `Collected`:
the run points, the records of every pass and rank, the GPU and the backend,
the run id and the model of the collection adapter. `Collected.earlier`
returns the rows of a row class that the run holds already: those the Collections
executed before this one stored, in this `collect` call or in an earlier call into
the same run. The reduction returns a `Reduction`: the `rows`,
each naming its run, and the `calibration` entries by name.

A reduction that stores one row per run point, the mean time per call of the
region `kernel`, has this shape:

```python
def reduce_block(collected: Collected) -> Reduction:
    return Reduction(rows=[
        collected.row(
            point.op,
            point.inputs,
            latency_ms=collected.latency_ms(point, "kernel", inner="mean"),
        )
        for point in collected.points
    ])
```

`Collected.row` builds the row object of an operation's point, whose columns
carry the plan field names. Which statistic a row holds, and whether a row is
a statistic over many samples or one sample as observed, are decisions of the
collection adapter that declares the Collection; the reduction module holds
only what every reduction shares. The
[measurement reference](../reference/collector-measurements.md#what-a-run-stores)
lists those shared parts and, for each Collection, its row class and its
statistic.

A reduction sees everything one execution collected, so it can combine passes
and ranks. The
session stores the rows of one reduction together through the view
`collection_<row>` of their row class. The PerfDB refuses a point stored twice
in one run and a model that differs from the model of the run
([what an insert enforces](perfdb.md#what-an-insert-enforces)); a refused row
leaves no row of that reduction. A run therefore holds the model-specific rows
of one model. A reduction that raises stores no row and
ends the run `failed`. [Calibration entries](perfdb.md#calibration) are stored
by name after the rows; the `calibration` Collection of the `generic`
collection adapter returns them and stores no row.

A prediction reads the rows of the `completed` runs it names through the same
view. The
[PerfDB design](perfdb.md#row-classes) owns the row classes, tables and views,
including [which run answers](perfdb.md#what-a-prediction-reads).

## Dry run

`simopus collector --run --dry-run` does what a collection of the CLI does
before it stores its invocation, and stops. It reads the job, observes the
platform, requires the PerfDB, turns the job into its complete plan or reads
the complete plan, routes and checks the work (steps 1 and 2 of
[the flow](#the-collection-flow)) and makes the
[collection assessment](#collection-assessment) of every part of the plan,
which it prints. Nothing after that happens: no invocation and no run is
registered, no worker process and no target is started, no weights are loaded,
and nothing is measured or reduced. A model whose Collections read its
checkpoint, the trained weights or the tokenizer, and whose entry names no
`checkpoint` directory is refused here, as in a collection.

In a dry run SimOpus writes nothing but the plan `--write-plan` names. It
opens the PerfDB for reading only and creates no other file: no working
directory in the scratch directory, nothing in the cache directory, and no
temporary file (the plan of a job is generated in memory). The process that
observes the GPUs for the assessment imports PyTorch and opens the devices:
what that software writes is
[not in these directories](../runbooks/standard-collection.md#scratch-and-cache-directories),
as in a collection. The report goes to standard
output, and the exit status says whether a collection would start; the
[CLI reference](../../user/reference/cli.md#dry-run) owns both.

Where no GPU is visible, on a CPU machine, there is no platform to plan for,
so a dry run of a job checks what it can and exits 2: the format of the job,
its models against the support registry, the Collections named under
`collections` and, when the command names a PerfDB, the `op` entries
exactly as planning does. It prints `The job is valid as far as it was
checked.` and one `[not checked]` line for each thing it could not check. A
GPU without an installed SGLang distribution is not such a machine: the
command refuses.

## Catalog

`list_collections()` returns the catalog from the code: every
Collection with its model, task, timer, clock, operations and regions. Plan
work items reach a Collection by operation.

The [measurement reference](../reference/collector-measurements.md#catalog)
lists every collection adapter with its model and every Collection with its
operations, task, timer and row class, and states what each Collection times
and what its rows hold.
[DeepSeek V4.1 Flash collection](collector-v41.md) describes the Collections
of that model.

## Collection assessment

`simopus collector --run` calls `assess_collection` for every part of the
complete plan before it registers its first run, for a job and for a complete
plan; a [dry run](#dry-run) ends with those assessments. The assessment routes the work to Collections as collection
would and reports findings with the status `ok`, `blocked` or `unknown`:

| Area | What is assessed |
| --- | --- |
| Node | The collection runtime imports and ROCm devices are visible |
| Framework | A framework build is resolved from the execution setting `framework_build` or the installed distribution |
| Host memory, output | Observed memory; the PerfDB and its directory are writable, and the PerfDB describes the GPU |
| Implementation | Every work item is supplied by a Collection, every Collection is consistent, and the work reaches the collection adapter of at most one model |
| Checkpoint | Each model directory, including a separate Engine draft, contains `config.json`. A directory needs every indexed shard if any model using it loads weights. See [Collect without weights](../../user/reference/collect-jobs.md#collect-without-weights) |
| Per Collection | Devices a run point occupies against the visible devices; known allocations against device memory |
| Device identity | The visible devices are the GPU SKU of the configuration |

A task states how many devices a run point occupies and may describe the
allocations of one run point; a Collection whose task describes none is
reported as unknown, not as zero. Run points are assessed on the device of the
worker that executes them: a Collection that isolates kernel sources spreads
the run points of each source separately, and different workers on one device
are added as a planning budget. Exceeding a requested pool cap is advisory,
while a necessary allocation larger than device memory is a blocker. The
[assessment reference](../reference/api.md#collection-assessment-details) owns
the task declarations, the memory stages and the report fields.

A report is `blocked`, `incomplete` or `no_known_blocker`, and names the
Collections the work is routed to with their run points. A collection stops on
a blocker and continues, with the unknowns printed, on an incomplete report. A
dry run prints the whole report of every part and exits 1, 2 or 0 for those
three statuses, respectively; one blocked part makes it 1. The assessment loads no weights, measures nothing, stores
nothing and does not establish that a graph will capture. The SDK calls
`collect` and `collect_measurements` do not assess; their caller calls
`assess_collection`.

## Plans

UMD derives the same work for prediction and collection from the family's
operation graph, and a CollectPlan lists that work as operations with shapes
and kernel sources. The collector reads the plan through the CollectPlan contract
and adds no field names or defaults of its own. The plan of DeepSeek V4.1 Flash
also lists `server_prompt`, which is no node of a graph
([prompts before the scheduler](collector-v41.md#prompts-before-the-scheduler)).

The CLI turns a job into its complete plan in
`src/simopus/cli/collector/jobs/planning.py`. A model entry sets the
[model grid axes](../../user/reference/collect-jobs.md#model-grid): each
phase the entry names is planned alone with `generate_collect_plan` over the
axes of that phase, and `merge_collect_plans` joins the phases and the
entries of one model into one plan. An authored grid takes no default of the
model family and the planner adds no point to it: it scopes the model's graph
expansion and appends no independent prefix or ragged catalog workload. A
GEMM and a fused MoE are planned per execution mode. The `op` entries of a
job become one plan without a model (`operation_collect_plan`): a shape is
planned on the kernel source it names, or on every kernel source the dispatch
rows select for it; `allreduce` is planned on `rccl`.

A plan names operations, not Collections, and no GPU or framework version. The CLI
generates the plan of a model for the GPU and the framework release it observes
(`Platform.release`, the release of the installed build). Routing fails with `CollectionError` when
no Collection of the owning collection adapter supplies an operation, before the run is
registered. `supplied_operations()` returns the operations the catalog
supplies. Generating a plan measures nothing. See
[dispatch](../reference/coverage.md) and the
[UMD design](umd.md).

## Add a model or a Collection

A new model needs one collection adapter class with `name` and `model`,
exported in its module's `ADAPTERS`; the module is listed in `_MODULES` of the
catalog module. A new Collection is declared in the collection adapter that
owns it:

1. Choose its task and timer from what has to be reached and marked: see the
   [delivery](#delivery) and [marker](#markers) tables.
2. For a `simple` or `torchrun` task, write the builder that prepares one run
   point.
3. Give it a row class when no existing one fits
   ([add a row class](perfdb.md#add-a-row-class)) and write its reduction.
4. Check a job that reaches it with a [dry run](#dry-run), and state what it times
   and stores in the [measurement reference](../reference/collector-measurements.md).

The
[development constraints](../native-implementation-details.md#add-a-collection-or-a-collection-adapter)
own the complete steps and the rules a change must keep.

## Validation scope

A completed run establishes that the tasks of its Collections executed every pass
over their run points and that the rows and calibration entries of their
reductions were stored. It does not establish timing
neutrality, coverage of a model configuration or prediction accuracy. The
[validation record](../validation.md#collection-software) owns those claims.

## Implementation map

| Responsibility | Implementation |
| --- | --- |
| Session: routing, runs, worker processes, storing rows | `src/simopus/sdk/collector/session.py`, `src/simopus/sdk/collector/worker.py` |
| Configuration and result contracts, public functions | `src/simopus/sdk/collector/contracts.py`, `src/simopus/sdk/collector/api.py` |
| Records: run points, samples, kernel events, facts | `src/simopus/sdk/collector/records.py` |
| Reduction to rows: `Collected`, `Reduction` | `src/simopus/sdk/collector/reduce.py` |
| Collection adapter, Collection, region, observation, pass, `check_collection` | `src/simopus/sdk/collector/adapters/base.py` |
| Catalog and plan routing | `src/simopus/sdk/collector/adapters/catalog.py` |
| Collection adapter classes | `src/simopus/sdk/collector/adapters/generic.py`, `src/simopus/sdk/collector/adapters/qwen.py`, `src/simopus/sdk/collector/adapters/deepseek_r1.py`, `src/simopus/sdk/collector/adapters/deepseek_v32.py`, `src/simopus/sdk/collector/adapters/kimi_k3.py`, `src/simopus/sdk/collector/adapters/deepseek_v4_pro.py`, `src/simopus/sdk/collector/adapters/deepseek_v41_flash.py`, `src/simopus/sdk/collector/adapters/glm53_flash.py`, `src/simopus/sdk/collector/adapters/qwen38_flash_next.py` |
| Decisions shared by several collection adapter classes | `src/simopus/sdk/collector/adapters/mla_family.py`, `src/simopus/sdk/collector/adapters/server_modules.py` (request cases and rows of the Collections that time modules inside a server) |
| The Kimi-K3 Collections that need a rank group, `latent_moe` and `trace_decode` | `src/simopus/sdk/collector/adapters/kimi_k3_collections.py` |
| Run-point check, observations and reduction of the DeepSeek V4.1 Flash `dspark_segments` Collection | `src/simopus/sdk/collector/adapters/deepseek_v41_dspark.py` |
| Locators, edges, method hooks | `src/simopus/sdk/collector/attach/locators.py` |
| In-process delivery, patching on import | `src/simopus/sdk/collector/attach/delivery.py`, `src/simopus/sdk/collector/attach/on_import.py` |
| Task base, Collection context | `src/simopus/sdk/collector/tasks/base.py` |
| Simple task | `src/simopus/sdk/collector/tasks/simple.py` |
| Torchrun task and its rank entry | `src/simopus/sdk/collector/tasks/torchrun.py`, `src/simopus/sdk/collector/tasks/rank_entry.py` |
| Server task and its process-start entry | `src/simopus/sdk/collector/tasks/server.py`, `src/simopus/sdk/collector/tasks/server_entry.py`, `src/simopus/sdk/collector/tasks/server_site/sitecustomize.py` |
| Engine task and its scheduler-process entry | `src/simopus/sdk/collector/tasks/engine.py`, `src/simopus/sdk/collector/tasks/engine_worker.py` |
| Engine session | `src/simopus/sdk/collector/sglang/engine/session.py` |
| Timer base, simple timer, in-graph events | `src/simopus/sdk/collector/timers/base.py`, `src/simopus/sdk/collector/timers/simple.py`, `src/simopus/sdk/collector/timers/graph_events.py` |
| Trace timers and trace extraction | `src/simopus/sdk/collector/timers/profiler.py`, `src/simopus/sdk/collector/timers/rocprof.py`, `src/simopus/sdk/collector/timers/trace.py` |
| Builders and fixtures on SGLang | `src/simopus/sdk/collector/sglang/` |
| Collection assessment | `src/simopus/sdk/collector/assessment/` |
| Environment and stack probes; the private directory and the cache directories of a worker process, parallel workers | `src/simopus/sdk/collector/execution/host.py`, `src/simopus/sdk/collector/execution/stack.py`, `src/simopus/sdk/collector/execution/parallel.py` |
| The scratch and cache directories | `src/simopus/utils/directories.py` |
| Kernel-source binding of a worker process | `src/simopus/sdk/collector/execution/native_environment.py` |
| Job declaration: the job file and the command-line options | `src/simopus/cli/collector/jobs/config.py` |
| Complete plan: from a job to the plans of its runs, the observed platform | `src/simopus/cli/collector/jobs/planning.py` |
| The `--run` action: checks, dry run, assessment, invocation and collection | `src/simopus/cli/collector/jobs/workflow.py` |
| Worker processes and GPU checks from the CLI | `src/simopus/cli/collector/jobs/run.py` |
| Report of the assessment: before a collection, and of a dry run | `src/simopus/cli/collector/assessment.py` |
| The actions of `simopus collector` and their handlers | `src/simopus/cli/collector/parser.py`, `src/simopus/cli/collector/commands.py` |
| Operation identity | The operation registry of the PerfDB (`src/simopus/sdk/perfdb/schema/registry.py`), looked up through `src/simopus/sdk/perfdb/op_registry.py` |
| Model work and plans | `src/simopus/sdk/estimator/models/umd/` |
| Row classes, store functions and initialization of the PerfDB | `src/simopus/sdk/perfdb/`; see the [PerfDB implementation map](perfdb.md#implementation-map) |
| The SimOpus image, which collections run in | `docker/Dockerfile` |

## Procedures

- [Run a collection](../runbooks/standard-collection.md)
- [Model-driven collection](../../user/collector-guide.md)
- [Measurement reference](../reference/collector-measurements.md)
- [DeepSeek V4.1 Flash collection](collector-v41.md)
