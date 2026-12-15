# Export results for comparison

**Level: Intermediate**

Export the complete result directory from the
[first estimation](../first-prediction/README.md) with the existing CLI:

```bash
RELEASE=/path/to/prediction-release
simopus estimator --export-aiperf --result "$RELEASE" \
  --out results/examples/aiperf-export
python -m json.tool results/examples/aiperf-export/index.json
```

Choose a new destination outside the source release. The exporter reads the
saved release as it is and prints the destination; it does not rerun
prediction or benchmark a model.

## Open one exported case

`index.json` reports `case_count` and lists one entry per case. Open the
entry's `path` to find:

```text
aiperf-export/
  index.json
  isl512-osl512-bs1-tp8-ep1-chunk16384--000000/
    profile_export_aiperf.json
```

| Field | Exported meaning |
| --- | --- |
| `time_to_first_token.avg` | Model-forward TTFT in ms |
| `inter_token_latency.avg` | Mean modeled decode TPOT in ms |
| `request_throughput.avg` | Modeled request capacity |
| `output_token_throughput.avg` | Request capacity times all OSL output tokens, including the first |
| `metadata.prediction_metrics` | Original prediction metrics and their original denominators |
| `metadata.case`, `metadata.input_binding` | Workload, placement and identified inputs |

The export observes no request latency, request counts or percentiles:
`request_latency`, `request_count` and `output_token_throughput_per_user` are
null. Do not interpret null as zero, or fill P50/P99 with the representative
prediction.

The export's all-output-token numerator differs from the static SDK's
post-first-token throughput convention. Read
[the metric reference](../../../developer/reference/simulation-metrics.md) before
comparing throughput fields from different interfaces.

## Compare only matching means

Use a real-run summary only when its original metadata establishes the same
model/revision, GPU, framework, placement, precision, workload and timing
boundary. Compare `time_to_first_token.avg` with its model-forward
prefill/first-token mean and `inter_token_latency.avg` with its decode-token
mean, keeping units and populations equal, and record the measured source
beside the comparison. A serving TTFT mean can contain scheduling and frontend
time; a serving P50 or P99 is not the Built-in Estimator's mean cost. This
example generates no real-run values: without a matching measurement it ends
with reading the generated file.

Use [result reading](../read-results/README.md) to inspect substitutions before treating
the requested precision or execution mode as measured.
