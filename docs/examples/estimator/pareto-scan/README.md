# Built-in Estimator Pareto plot

**Level: Intermediate**

The [recorded Kimi-K3 scan](../../README.md?start=0#walkthrough) shows the seven
batch sizes and their saved plot. Use the Linux commands below with the current
image.

Compare seven Kimi-K3 batch sizes on CPU and draw their throughput trade-off.
The modeled deployment uses eight MI355X GPUs; the computer running this
example needs no GPU, ROCm, SGLang or model weights.

## Prepare the environment

Complete [Built-in Estimator setup](../../../user/built-in-estimator-setup.md) and run
the two estimations below in its container, from `/workspace`, the repository
root, with your compatible PerfDB mounted. Both recipes name two Kimi-K3 collections
in `perfdb.collected_at`: use a data release that contains them, or set it to the
matching completed collections of your own database. The image does not hold
Matplotlib, so the plot at the end is drawn on the host, in an environment of its own;
that step needs Python 3.10 or later there.

## Run one explicit workload

Run the [first-run recipe](../first-prediction/recipe.yaml),
the workload of the [first estimation](../first-prediction/README.md#the-workload):
Kimi-K3 on MI355X / SGLang, TP8/EP1, batch 1, input and output 512
tokens.

```bash
simopus estimator --run \
  --recipe docs/examples/estimator/first-prediction/recipe.yaml \
  --perfdb-dir "<path of perfDB>" --output results/estimator-demo --release-id first
```

The CLI prints the result directory, `results/estimator-demo/first`, and its
`summary.csv`. `--output` names the parent directory; `--release-id` gives
this result its explicit name. Keep the complete result directory so it can be
reopened with the public SDK.

## Scan batch size

The [scan recipe](recipe.yaml) changes
only `search_space.static.batch_size` to `[1, 2, 4, 8, 16, 32, 64]`.
The workload lengths and TP8 placement stay fixed.

```bash
simopus estimator --run \
  --recipe docs/examples/estimator/pareto-scan/recipe.yaml \
  --perfdb-dir "<path of perfDB>" --output results/estimator-demo --release-id scan
```

The run completes seven cases under
`results/estimator-demo/scan`. Use a new output directory or release name when
repeating the exercise.

## Plot and read the result

Leave the container and create a plotting environment on the host, from the
repository root. This environment is separate from the SimOpus image; the
analysis extra adds Matplotlib to it:

```bash
python3 -m venv .venv-plot
source .venv-plot/bin/activate
python -m pip install -e '.[analysis]'

python docs/examples/estimator/pareto-scan/plot_pareto.py results/estimator-demo/scan \
  --out results/estimator-demo/pareto.png
```

Open `results/estimator-demo/pareto.png`. The helper reads the complete saved
release through `load_prediction_release`, uses `pareto_frontier` from
`simopus.sdk`, and prints the same points as a compact table.

| Axis | Interpretation |
| --- | --- |
| Output tokens/s/GPU | Modeled output throughput per allocated GPU |
| Output tokens/s/user | Modeled output rate per user in the static workload |

Higher is better on both axes. A point is dominated when another scanned point
is at least as good on both axes and better on one. The highlighted Pareto set
contains the remaining points: all seven here, because each larger batch
raises throughput per GPU and lowers the rate per user. The set describes this
scan, not a global optimum or an SLA guarantee. The connecting line guides the
eye; it does not predict unmeasured batch sizes.

These throughput metrics count output tokens after the first. Read `ttft_ms`
and mean `tpot_ms` alongside throughput before choosing a configuration.
Batch describes aggregated model work, not client concurrency or a serving
queue; see [comparison scope](../../../user/results.md#comparison-scope-and-accuracy).

The plot reports how many points record substitutions. With the supplied
PerfDB the recording has none; the details of any substitution stay in
`summary.csv` and the release, as [result reading](../read-results/README.md) shows.

To explore a different scan, edit the visible recipe fields. Use compatible
data for changes to hardware, framework, precision or placement. If plotting
a release with multiple scenarios or precisions, select one comparable group
using `--scenario` and `--precision`. Serving scheduling and changing client
loads are covered by the [SGLang Simulator examples](../../README.md#explore-serving-workloads).

## Next

This is the last exercise of the Built-in Estimator path. Choose a further input from
[the Built-in Estimator guide](../../../user/built-in-estimator-guide.md#explore-other-inputs).
