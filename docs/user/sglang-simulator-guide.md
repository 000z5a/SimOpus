# Use SGLang Simulator

Study how requests, batching, scheduling and cache state affect serving
performance. A Framework Simulator runs a serving framework's native logic on
CPU, using SimOpus forward costs and a virtual clock in place of GPU
execution; SGLang Simulator does this for SGLang.

| You want to | Follow |
| --- | --- |
| Complete a first run | [Setup](sglang-simulator-setup.md) → [one V4.1-Flash workload](../examples/simulator/first-simulation/README.md) |
| Reproduce supplied configurations | [Fixed comparisons](../examples/simulator/fixed-comparison/README.md) |
| Replay a multi-turn agentic workload | [AgentX example](../examples/simulator/agentx-replay/README.md) |
| Compare throughput trade-offs | [Five-point Pareto plot](../examples/simulator/pareto-scan/README.md) → [deployment study](../examples/simulator/deployment-study/README.md) |

After the first run, continue in order:
[Fixed comparisons](../examples/simulator/fixed-comparison/README.md) →
[Pareto plot](../examples/simulator/pareto-scan/README.md).

Fixed and AgentX reuse supplied inputs; a workload of your own needs no case
registration. Check the [support matrix](sglang-simulator-support.md)
for their respective model, data and validation scope. The
[command reference](sglang-simulator-cli.md) owns arguments, mounts and outputs.

## 1. Build the image

Complete [SGLang Simulator setup](sglang-simulator-setup.md) once: step 2
explains how to prepare a separate SQLite PerfDB and step 3 builds `simopus` from the
checkout.

## 2. Run a fixed-length workload

Run the example DeepSeek-V4.1-Flash workload with the
[first fixed-length simulation](../examples/simulator/first-simulation/README.md). It shows
the complete `docker run` command and the result fields; the workload keeps its
full ten formal request waves.

The same server configuration runs any fixed-length workload: change the lengths,
prefix and concurrency in the workload file, and the mean accepted length in the server
configuration. Cache reuse reduces new prefill work; chunking can split one request into
several forwards.

The [Fixed comparison](../examples/simulator/fixed-comparison/README.md) shows how to
edit the two files for four points of the Fixed study and compare their formal
results. Give each run its own output directory.

## 3. Run AgentX

Follow the [AgentX replay example](../examples/simulator/agentx-replay/README.md)
to prepare persistent dataset/client caches, run with network access the first
time, then replay offline. It shows the complete commands for the **3,600-second
virtual horizon** and an optional **30-second startup exercise**.

The workload sets the duration: `agentx.json` replays the complete 3,600 virtual
seconds, and the 30-second exercise checks startup, not a complete replay. Wall time
depends on host resources.

## 4. Review results

Every `simopus simulator --run` writes into the output directory `--out` names, which
must not exist yet: the two configurations as given, what the server read
(`server-args.json`, `simulation.json`), `server.log` and `client.log`, the
simulator's own files under `simulator/`, what the workload wrote under `result/`, and
`run.json`. Mount a host directory and give `--out` a new directory in it to keep the
files.

`result/` of a fixed-length workload holds `request-timings.jsonl`, one row per
request, and `result.json`, whose `formal` section holds the virtual-clock metrics.
`result/` of an AgentX workload holds the Harness exports, such as
`profile_export_aiperf.json`. The
[metric reference](../developer/reference/simulation-metrics.md) defines virtual
latency, host execution time, token numerators and GPU denominators.

If a run fails, read the command's console output, `server.log` and `client.log`, then
check [troubleshooting](troubleshooting.md#sglang-simulator).

## Scope and limits

The SGLang Simulator reports how a workload behaves under SGLang's native scheduling
and cache logic, in virtual serving time. The
[support matrix](sglang-simulator-support.md#scope-and-limits) owns its limits: Fixed
results are conditional on the supplied progress and calibration inputs,
metrics use the virtual clock instead of host CPU wall time, and a completed
run is not a new accuracy result against GPU measurements.
