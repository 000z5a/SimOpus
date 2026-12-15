# Compare Fixed serving workloads

**Level: Intermediate**

Compare four complete DeepSeek-V4.1-Flash workloads after the
[first fixed-length run](../first-simulation/README.md). Use Bash on the Linux host,
from the repository root, with the
`simopus` image built in [SGLang Simulator setup](../../../user/sglang-simulator-setup.md)
and a PerfDB directory that holds the collection runs the four simulations read, with
rows of TP2 and of TP4
([run a fixed-length workload](../../../user/sglang-simulator-cli.md#run-a-fixed-length-workload)).

## Understand the selected inputs

All four configurations model MI355X with attention DP1 and 1024 output tokens per
request, on costs of SGLang 0.5.21 (the `backend_version` of the two server files).
The cold workload prefills all 131072 input tokens.
The other three reuse a prepared prefix of 131072 tokens and prefill 2048 more.

Choose the server file for the point's TP size to keep its calibration inputs.
Set `simulation.predictor.mean_acceptance` to the mean measured at that point
on hardware. It counts tokens advanced per request per speculative decode step,
including the target token. The cold and cached runs have different given means,
so their latency difference includes both effects. Changing TP also changes
the number of GPUs used to normalize throughput.

## Run the four workloads

On the **host**, mount the Simulator examples, your PerfDB directory and a fresh
results directory. Replace `<path of perfDB>` with the absolute path of the PerfDB
directory.
The TP2 server and the workload are the inputs of the
[first simulation](../first-simulation/README.md); the TP4 server,
[`server-tp4.json`](server-tp4.json), is beside this page.

```bash
RUNS=$(mktemp -d "${TMPDIR:-/tmp}/simopus-fixed-comparison.XXXXXX")
docker run --rm -it --network none --user "$(id -u):$(id -g)" \
  --volume "<path of perfDB>:/perfdb" \
  --volume "$PWD/docs/examples/simulator:/inputs:ro" \
  --volume "$RUNS:/runs" --workdir /tmp simopus bash
```

**Inside the container**, make one pair of inputs per run. The workload's `isl`
includes its cached prefix. For the cold run, disable the server's radix cache
as well as setting `prefix_len` to zero.

```bash
python - <<'PY'
import json
from pathlib import Path

import yaml

inputs = Path("/inputs")
servers = {
    2: inputs / "first-simulation/server-tp2.json",
    4: inputs / "fixed-comparison/server-tp4.json",
}
for name, tp, concurrency, isl, prefix_len, mean in [
    ("cold",       2, 1, 131072,      0, 3.71),
    ("cached",     2, 1, 133120, 131072, 2.96),
    ("cached-c4",  2, 4, 133120, 131072, 2.50),
    ("cached-tp4", 4, 1, 133120, 131072, 2.86),
]:
    server = json.loads(servers[tp].read_text())
    server["simulation"]["predictor"]["mean_acceptance"] = mean
    if prefix_len == 0:
        server["server_args"]["disable_radix_cache"] = True
    workload = yaml.safe_load((inputs / "first-simulation/fixed-length.yaml").read_text())
    workload["fixed_length"].update(isl=isl, prefix_len=prefix_len, concurrency=concurrency)
    Path(f"{name}.json").write_text(json.dumps(server, indent=2))
    Path(f"{name}.yaml").write_text(yaml.safe_dump(workload))
PY

for name in cold cached cached-c4 cached-tp4; do
  simopus simulator --run --server-config "$name.json" \
    --workload-config "$name.yaml" --out "/runs/$name" || exit 1
done
exit
```

Each invocation starts a fresh server. The client sends two warmup requests per
client slot, prepares one prefix per slot for the cached runs, then sends ten
formal waves. All four use the seed and sampling parameters in `fixed-length.yaml`.

## Compare the original results

Back on the **host**, open the TP2, single-client cached result.

```bash
cat "$RUNS/cached/result/result.json"
```

Read `formal`, which excludes warmup and prefix preparation. In run order,
expect 10, 10, 40 and 10 completed requests, each with zero failures.
Check `cached_tokens` against the prefix length times the formal request count,
then compare mean TTFT, TPOT and request latency.

`total_throughput_tokens_per_second_per_gpu` includes the full cached prompt in
its numerator; use `output_throughput_tokens_per_second` to compare generated
tokens. Use the same statistic and numerator for every comparison. Keep
each point's directory, with its configurations, logs and `result/`, together.

See [scope and limits](../../../user/sglang-simulator-support.md#scope-and-limits) for what these
conditional results support.

## Next

Continue with the [SGLang Simulator Pareto plot](../pareto-scan/README.md), which runs five
cached-prefix configurations and plots their trade-off.
