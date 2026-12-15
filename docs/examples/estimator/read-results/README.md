# Read a Built-in Estimator result

**Level: Intermediate**

Start with the complete release directory printed by the
[first Kimi estimation](../first-prediction/README.md). Keep its CSV, manifest and
`prediction-results/` together.

```bash
RELEASE=/path/to/prediction-release
python docs/examples/estimator/read-results/run.py "$RELEASE"
```

The [reader](run.py) calls
`load_prediction_release`, prints the cases, and reads the first point with
`PredictionPointEvidence`. It uses saved results without executing prediction.

## Follow one row to its costs

| Read | What it answers |
| --- | --- |
| `summary.csv` | Which workload ran, and what are its TTFT, mean TPOT and throughput? |
| `prediction-run-manifest.json` | Which recipe, code and database identities produced the release? |
| The point's `evidence_path` under `prediction-results/` | Which prefill/decode composition and queries produced this point? |

For each phase of the first point, `prefill` and `decode_sequence`, the
program prints the phase cost, the first five nodes with their repeat counts,
one ordinary query and a substituted query when one is recorded.

Read the saved `composition` for the calculation rather than adding every
displayed query: queries can include diagnostic or delegated work. The decode
sequence here retains its first and last steps: `sampling.total_steps` is 511
and `sampling.recorded_steps` is `[0, 510]`.

## Read the actual data source

Every query records what was requested and which data answered it:

| Field | Meaning |
| --- | --- |
| `requested_key` | The requested operation shape and configuration |
| `resolved_key` | The data bucket actually selected |
| `substitutions` | Changed fields, their requested/used values and the reason |
| `source` | The kind of cost that answered, such as `silicon` for a measurement or `mixed` for a composition of several kinds |
| `resolution` | How the shape was resolved within that bucket |

Substitutions depend on the selected measurements. The
[prefix exercise](../prefix-and-chunking/README.md) can show one when an
FP8-KV decode lookup at `prefix_len` 32768 uses a BF16 KV row. Such a query can have
an `exact` resolution and a `silicon` source, so neither field shows that
every requested configuration field was measured. Inspect the row's
`has_substitutions` and `substitutions` before comparing runs.

`mixed` means that different source kinds contributed to the composition.
It is separate from a configuration substitution, which the
[result guide](../../../user/results.md#check-which-configuration-supplied-the-costs)
explains.

The reader lists every case of a release but details only the first point.
Open another point's JSON under `prediction-results/` to inspect it. These are
model-forward costs; see
[comparison scope](../../../user/results.md#comparison-scope-and-accuracy).

## Next

Continue with [change batch and input length](../batch-and-length/README.md), which
compares four workloads. To hand a release to another tool,
[export the result](../export-results/README.md).
