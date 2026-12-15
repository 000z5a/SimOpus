# First serving simulation

**Level: Beginner**

Run one complete V4.1-Flash serving workload on CPU and read its results.
Complete [SGLang Simulator setup](../../../user/sglang-simulator-setup.md)
first; it explains how to prepare a compatible PerfDB and build `simopus`.
Use Bash from the repository root.

## The workload

The two inputs beside this page describe one serving workload:
[`server-tp2.json`](server-tp2.json) configures the simulated server and
[`fixed-length.yaml`](fixed-length.yaml) sets the request lengths, concurrency and wave count.

| Input | Value |
| --- | --- |
| Model / modeled GPU | DeepSeek-V4.1-Flash / MI355X |
| Input / cached prefix / new input | 131584 / 131072 / 512 tokens |
| Output length | 1024 tokens per request |
| Placement | TP2, attention DP1: tensor parallelism across two GPUs, one attention group |
| Client concurrency | 4 requests active at a time |
| Execution | Ten formal request waves: 40 completed requests |
| Given mean accepted length | 2.05 tokens per decode request-step (`mean_acceptance`) |

The cached prefix is the part of the prompt already in the KV cache, so prefill
computes only the new input. It is prepared before the formal waves. The mean accepted
length is a given input, measured on the hardware at this point. Keep it and the
calibration inputs unchanged for this exercise. TP2 describes the modeled deployment and
needs no GPU devices on this CPU host. [Concepts and terms](../../../user/concepts.md)
defines each input.

## Run and keep the output

Create a fresh host directory, then mount it with the two inputs and your PerfDB
directory. Set `PERFDB_DIR` to the absolute path of the PerfDB directory:

```bash
PERFDB_DIR="<path of perfDB>"
RUNS=$(mktemp -d "${TMPDIR:-/tmp}/simopus-first-run.XXXXXX")
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --volume "$PERFDB_DIR:/perfdb" \
  --volume "$PWD/docs/examples/simulator/first-simulation:/inputs:ro" \
  --volume "$RUNS:/runs" \
  simopus simopus simulator --run --server-config /inputs/server-tp2.json \
    --workload-config /inputs/fixed-length.yaml --out /runs/first
```

The command starts the server, sends the workload and prints the path of its
`run.json`. The `$RUNS` directory keeps the files after `--rm` removes the container.
Run again with another `--out`: the command does not replace an existing directory.

## Read the results

```bash
cat "$RUNS/first/result/result.json"
```

Start with the `formal` section:

| Field | Read it as |
| --- | --- |
| `completed_requests`, `failed_requests` | Expect 40 completed and 0 failed |
| `cached_tokens` | Expect 40 x 131072: every formal request found its prefix in the cache |
| `mean_ttft_seconds` | Mean time to the first output token (TTFT), in virtual seconds |
| `mean_tpot_seconds` | Mean time per subsequent output token (TPOT), in virtual seconds |
| `mean_e2el_seconds` | Mean complete request latency (end-to-end latency), in virtual seconds |
| `output_throughput_tokens_per_second` | Output tokens per virtual second across the deployment |
| `total_throughput_tokens_per_second_per_gpu` | Input plus output tokens per virtual second per modeled GPU |

Keep the whole `first/` directory. It holds the two inputs as given, what the server read
(`server-args.json`, `simulation.json`), `run.json` with the SimOpus revision,
`server.log` and `client.log`, and `result/`, with `request-timings.jsonl`, one row per
request. Read `server.log` and `client.log` if the command fails.

## Scope and limits

Virtual seconds are simulated serving time on the modeled deployment, counted
by the simulator's virtual clock; host CPU wall time is separate. This
result is conditional on the given mean accepted length and calibration
inputs: the SGLang Simulator does not predict them, and completing the run is not a
new accuracy result against GPU measurements. The
[support matrix](../../../user/sglang-simulator-support.md#scope-and-limits) owns these limits;
[metric definitions](../../../developer/reference/simulation-metrics.md) defines
each metric.

## Next

Continue with [compare Fixed serving workloads](../fixed-comparison/README.md):
it runs four workloads and compares their formal results. To choose your own
inputs or replay AgentX instead, see the
[SGLang Simulator guide](../../../user/sglang-simulator-guide.md).
