# Replay an AgentX workload

**Level: Intermediate**

Run a complete supplied multi-turn trace after the
[first Fixed simulation](../first-simulation/README.md). AgentX Harness is the
AIPerf-derived client installed in the SimOpus image.

Use the [SGLang Simulator environment](../../../user/sglang-simulator-setup.md)
and its `simopus` image. No GPU devices or model weights are needed. The replay
needs a PerfDB directory that holds the collection runs the simulated server reads
([run a fixed-length workload](../../../user/sglang-simulator-cli.md#run-a-fixed-length-workload)
lists them): set `PERFDB_DIR` in the commands below to its absolute path.
Run the commands below in **Bash on the host, from the repository root**.

## The selected workload

Two inputs beside this page describe configuration C01 of the AgentX benchmark.
[`agentx-server-tp2.json`](agentx-server-tp2.json) configures the simulated
server and [`agentx.json`](agentx.json) configures the native AgentX Harness replay.

| Input | Value |
| --- | --- |
| Model / modeled GPU | DeepSeek-V4.1-Flash / MI355X |
| Modeled placement | TP2, attention DP1 |
| Client concurrency / server running-request limit | 1 / 2 |
| Workload | Supplied multi-turn trace, request relationships, delays and progress policy |
| Profiling horizon | 3600 virtual seconds, with the retained warmup and grace behavior |

The horizon is simulated serving time, not a CPU wall timeout. A full replay can
take substantial host time. It does not have a fixed completed-request count:
completion and grace behavior determine which requests enter the final export.

## First run: download and keep the caches

The first run downloads `semianalysisai/cc-traces-weka-062126` and the tokenizer
snapshot of `deepseek-ai/DeepSeek-V4.1-Flash`, and builds its client cache. Allow
about 10 GB for the two caches together and keep them for
later runs. The image keeps both in its
[cache directory](../../../../docker/README.md#directories), `/perfdb/cache`, as
`huggingface/` and `aiperf/`. Create one host directory to mount there and a fresh host
output directory:

```bash
PERFDB_DIR="<path of perfDB>"
CACHE_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/simopus/agentx"
mkdir -p "$CACHE_ROOT"
RUNS=$(mktemp -d "${TMPDIR:-/tmp}/simopus-agentx.XXXXXX")

docker run --rm --user "$(id -u):$(id -g)" \
  --volume "$PERFDB_DIR:/perfdb" \
  --env HF_HUB_OFFLINE= --env HF_DATASETS_OFFLINE= --env TRANSFORMERS_OFFLINE= \
  --volume "$PWD/docs/examples/simulator/agentx-replay:/inputs:ro" \
  --volume "$CACHE_ROOT:/perfdb/cache" \
  --volume "$RUNS:/runs" \
  simopus simopus simulator --run --server-config /inputs/agentx-server-tp2.json \
    --workload-config /inputs/agentx.json --out /runs/C01
```

`simopus simulator` gives its client offline Hugging Face defaults. This run clears
those switches and gives the client network access to fill the caches.

## Later runs: reuse caches offline

Use the same cache directory and a fresh output directory:

```bash
PERFDB_DIR="<path of perfDB>"
RUNS=$(mktemp -d "${TMPDIR:-/tmp}/simopus-agentx.XXXXXX")

docker run --rm --network none --user "$(id -u):$(id -g)" \
  --volume "$PERFDB_DIR:/perfdb" \
  --volume "$PWD/docs/examples/simulator/agentx-replay:/inputs:ro" \
  --volume "$CACHE_ROOT:/perfdb/cache" \
  --volume "$RUNS:/runs" \
  simopus simopus simulator --run --server-config /inputs/agentx-server-tp2.json \
    --workload-config /inputs/agentx.json --out /runs/C01
```

Separate containers can reuse this cache directory concurrently. Give each run
a fresh output directory; its temporary client state is kept there and removed
when the run ends.

For an optional **startup exercise**, write a copy of the workload whose profiling
phase lasts 30 seconds. The `agentx` scenario refuses a phase below 900 seconds unless
`unsafe_override` is true:

```bash
python3 - docs/examples/simulator/agentx-replay/agentx.json "$RUNS/agentx-30s.json" <<'PY'
import json
from pathlib import Path
import sys

workload = json.loads(Path(sys.argv[1]).read_text())
workload["benchmark"]["phases"][0]["duration"] = 30
workload["benchmark"]["unsafe_override"] = True
Path(sys.argv[2]).write_text(json.dumps(workload, indent=2))
PY
```

Then run the offline command above with `--workload-config /runs/agentx-30s.json` and
`--out /runs/C01-30s`. This checks startup and request completion over the short
window; it does not replace the complete replay.

## Other configurations

To replay C07, use the supplied `agentx-server-tp4.json`. It models four GPUs
and includes C07's server limits and cost profile. C07 also uses one client
for 3600 virtual seconds. Make a copy of the full C01 workload on the host.

```bash
cp docs/examples/simulator/agentx-replay/agentx.json "$RUNS/agentx-c07.json"
```

In the copy, set the top-level `benchmark_id` to `"3c0a24e6a43e"`. The Harness
uses the ID to generate reproducible cache-bust markers in the prompts. Repeat
the offline command with `--server-config /inputs/agentx-server-tp4.json`,
`--workload-config /runs/agentx-c07.json` and `--out /runs/C07`.

The AgentX study has nine configurations. Each uses the server file of its TP size
and the same workload, with the values of its row:

| Configuration | TP | `concurrency` | `max_total_tokens` | `max_running_requests` | `mem_fraction_static` | `prefill_decode_interval` | `schedule_policy` | `swa_prefix_tails` | `benchmark_id` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| C01 | 2 | 1 | 25499136 | 2 | 0.7 | 192 | `lpm` | 128 | `af342ae329cc` |
| C02 | 2 | 4 | 24694016 | 8 | 0.7 | 192 | `lpm` | 256 | `935668e5cc4f` |
| C03 | 2 | 8 | 23150080 | 16 | 0.7 | 192 | `lpm` | 512 | `4f8d880a4040` |
| C04 | 2 | 16 | 37986560 | 32 | 0.8 | 96 | `fcfs` | 1024 | `4b8b4d92f3af` |
| C05 | 2 | 32 | 33239040 | 64 | 0.8 | 32 | `fcfs` | 2048 | `24a656c5a295` |
| C07 | 4 | 1 | 58032128 | 2 | 0.7 | 192 | `lpm` | 128 | `3c0a24e6a43e` |
| C08 | 4 | 2 | 57999104 | 4 | 0.7 | 192 | `lpm` | 128 | `38fe06817d17` |
| C09 | 4 | 8 | 55683072 | 16 | 0.7 | 192 | `lpm` | 512 | `0ad3eb5c15e0` |
| C10 | 4 | 16 | 52591360 | 32 | 0.7 | 96 | `fcfs` | 1024 | `9aa77593b441` |

The supplied files hold C01 and C07. For one of the other seven, write a copy of the
server file of its TP size and a copy of the workload into `$RUNS`:

- In the copy of the server file, set the six `server_args` of the row. Set
  `graph_capture_batches`, under `simulation.predictor.native_capture_profile`, to the
  decode batch sizes the server captures graphs for: those of 1 to 8, 10 to 32 in
  steps of 2 and 40 to 64 in steps of 4 that do not exceed `max_running_requests`.
- In the copy of the workload, set `benchmark_id` and, in the first entry of
  `benchmark.phases`, `concurrency`.

Then repeat the offline command with the two copies and an output directory of the
configuration: for C03, `--server-config /runs/agentx-server-c03.json`,
`--workload-config /runs/agentx-c03.json` and `--out /runs/C03`.

## Read the result

The command prints the path of its `run.json`. Open the original client export on
the host:

```bash
cat "$RUNS/C01/result/profile_export_aiperf.json"
```

Keep the complete `$RUNS/C01/` directory. It holds the two inputs as given, what the
server read (`server-args.json`, `simulation.json`), `run.json` with the SimOpus
revision, `server.log` and `client.log`, and `result/` with the original client exports.
`result/phase_windows.json` records the profiling and grace boundaries.

The [metric definitions](../../../developer/reference/simulation-metrics.md)
state the units and the request population of the metrics in this export. A
completed replay is not an accuracy result against real GPUs; see
[scope and limits](../../../user/sglang-simulator-support.md#scope-and-limits).
