# SGLang Simulator Pareto plot

**Level: Intermediate**

Run five complete DeepSeek-V4.1-Flash serving simulations on CPU, then plot
their output throughput against mean-based interactivity. The modeled
deployment uses two MI355X GPUs. The host running the simulation needs no GPU,
ROCm or model weights.

The [video chapter at 04:28](../../README.md?start=268.208#walkthrough) shows the
earlier image and its `simulator --fixed` command. Follow the commands below
to generate a plot with the current image and `simopus simulator --run`.

## Prepare the image and data

Use [SGLang Simulator setup](../../../user/sglang-simulator-setup.md) on a Linux
CPU host to prepare a compatible PerfDB and build the `simopus` image.
Keep the checkout for the plotting step, which uses Python 3.10 or later on
the host.

## Choose the comparison

Each fixed-length workload uses TP2, attention DP1 and the costs selected by
`server-tp2.json`. Of its 133120 input tokens, 131072 are cached and 2048 are new.
Each request generates 1024 output tokens.

Each server uses the mean tokens advanced per request per decode step measured
on hardware, including the target token. The comparison varies client
concurrency and this [given mean](../../../user/sglang-simulator-support.md#scope-and-limits)
together. SGLang chooses the actual forward batch sizes.

The TP2 profile uses the `HYBRID` cost policy. It uses measured native costs
from the PerfDB where available and the configured analytical model otherwise.

## Run all five configurations

On the **host**, from the repository root, mount the inputs of the
[first simulation](../first-simulation/README.md), your PerfDB directory and a fresh
directory for the five results. Set `PERFDB_DIR` to the absolute path of the PerfDB
directory.

```bash
PERFDB_DIR="<path of perfDB>"
RUNS=$(mktemp -d "${TMPDIR:-/tmp}/simopus-serving-pareto.XXXXXX")
docker run --rm -it --network none --user "$(id -u):$(id -g)" \
  --volume "$PERFDB_DIR:/perfdb" \
  --volume "$PWD/docs/examples/simulator/first-simulation:/inputs:ro" \
  --volume "$RUNS:/runs" --workdir /tmp simopus bash
```

**Inside the container**, set the total input length in the example workload.
Pair each client concurrency with its measured mean tokens/step in the server.

```bash
python - <<'PY'
import json
from pathlib import Path

import yaml

inputs = Path("/inputs")
server = json.loads((inputs / "server-tp2.json").read_text())
workload = yaml.safe_load((inputs / "fixed-length.yaml").read_text())
workload["fixed_length"]["isl"] = 133120
for concurrency, mean in [(1, 2.96), (4, 2.50), (8, 2.97), (16, 2.31), (32, 2.94)]:
    workload["fixed_length"]["concurrency"] = concurrency
    server["simulation"]["predictor"]["mean_acceptance"] = mean
    Path(f"c{concurrency}.json").write_text(json.dumps(server, indent=2))
    Path(f"c{concurrency}.yaml").write_text(yaml.safe_dump(workload))
PY

for name in c1 c4 c8 c16 c32; do
  simopus simulator --run --server-config "$name.json" \
    --workload-config "$name.yaml" --out "/runs/$name" || exit 1
done
exit
```

Each run starts a fresh server, sends two warmup requests per client slot, prepares
one prefix per slot and runs ten formal waves. The five output directories hold
the input copies, server configuration, logs and results.

## Plot the original results

Back on the **host**, install the plotting dependency and pass the five run
directories to the helper.

```bash
python3 -m venv .venv-plot
source .venv-plot/bin/activate
python -m pip install -e '.[analysis]'

python docs/examples/simulator/pareto-scan/plot_fixed_pareto.py \
  "$RUNS"/c{1,4,8,16,32} --out "$RUNS/pareto.png"
```

Open `$RUNS/pareto.png`. The helper reads `result/result.json`,
`workload-config.yaml` and `simulation.json` from each run. In order, expect
10, 40, 80, 160 and 320 completed formal requests with zero failures. The helper
also prints mean TTFT, mean TPOT and the plotted coordinates.

| Axis | Formula and scope |
| --- | --- |
| Mean-based interactivity | Original `mean_interactivity_tokens_per_second_per_user`, the reciprocal of mean TPOT; output tokens/s/user |
| Output throughput per modeled GPU | Original `output_throughput_tokens_per_second` divided by `gpu_count`; includes all formal output tokens |

Both axes use the virtual serving clock and exclude warmup and prefix
preparation. Cached input tokens do not count as output throughput.

Higher is better on both axes. A point belongs to the highlighted Pareto set
when no other plotted point is at least as good on both axes and better on one.
The frontier applies to these five configurations. Read TTFT alongside the
curve before making a latency decision.

This is a conditional serving simulation; see
[scope and limits](../../../user/sglang-simulator-support.md#scope-and-limits).
Its output-throughput numerator differs from the Built-in Estimator's static
decode-token throughput; keep their plots separate.

## Next

Continue with [choose a serving configuration](../deployment-study/README.md), which
turns recorded results and explicit mean targets into a candidate for hardware
testing.
