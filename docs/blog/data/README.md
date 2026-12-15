# Blog curve data

These are derived plotting inputs for the [SimOpus introduction](../introducing-simopus.md).
The K3 plotting input uses mean request TPOT from the retained raw results, with the original
throughput normalization. The V4.1 inputs use
[reviewed simulations and published hardware cohorts](#end-to-end-source-and-test-group-selection).
Current figures derive per-chip rates at render time. The K3 study was measured in December 2026 on
SGLang 0.5.22 and replaces the earlier one on SGLang 0.5.19. The cached-prefix Fixed figure reads
the hardware cohort of 2026-11-28, which reran the 162 Fixed settings, in place of the one of
2026-10-30, and the cold comparison still reads the latter. Figure 3 uses the December 10
Replay simulation and AMD internal hardware runs alongside the October 15 InferenceX results.
Sanitizing this editorial projection
does not grant redistribution permission for its source bundles; public release still requires
approved evidence destinations and clearance.

## Studies and metric boundaries

| Plot | Complete data | Displayed subset | Horizontal coordinate | Vertical coordinate |
| --- | --- | --- | --- | --- |
| [Kimi-K3 static](../figures/kimi-k3-static-pareto.svg) | [35 paired settings](kimi-k3-static-curves.json) | Four length pairs, all seven batches each: 28 paired settings | 1000 / source TPOT in milliseconds; measured TPOT is the request mean | Per-chip input plus output tokens/s over the original interval |
| [V4.1 fixed prefix reuse](../figures/v41-fixed-prefix-pareto.svg) | [18 configurations, 36 source points](fixed-prefix-curves.json) | 128K/256K prefix reuse with 512 new tokens: all nine TP2/TP4 configurations per source; the simulation has 512 more cached tokens | Reciprocal P90 request TPOT | Per-chip input plus output tokens/s, including cached input |
| V4.1 cold comparison, no figure | [36 geometry-matched settings](end-to-end-curves.json) | None; retained comparison, not shown or quoted in the article | Reciprocal source mean TPOT | Input plus output tokens/s/allocated GPU |
| [V4.1 AgentX](../figures/v41-agentx-pareto.svg) | [27 Replay points](end-to-end-curves.json) | Nine configurations each for Simulation, Measurement, and InferenceX | Reciprocal P90 full-response ITL | Per-chip input plus output tokens/s over the observed benchmark duration |

All three main-article curves use the exact label **Total Token Throughput per Chip (tok/s/chip)** on Y.
On X, AgentX and Fixed use **P90 Interactivity (tok/s/user)**: the statistic the AgentX scenario
focuses on, and for Fixed the P90 drawn against a
[hardware cohort that advances as the simulation does](#cached-prefix-illustration-and-reference-geometry).
K3 uses **Mean Interactivity (tok/s/user)**: a Built-in Estimator result
[holds no request percentiles](../../user/results.md#comparison-scope-and-accuracy).
A chip is one allocated GPU in these studies.
K3 derives total-token rates from its stored output-token rates; Fixed retains its original
per-GPU total-token rates, and AgentX divides deployment totals by each point's recorded GPU
count. Values are displayed directly in tok/s/chip, without a thousand-token divisor or
scientific-notation multiplier. Input-plus-output conventions include cached prompts where present.
Interactivity is a reciprocal of a source-defined interval statistic, not the mean of per-request
reciprocal rates. Errors from different boundaries, statistics, or studies are not pooled.

## Displayed workloads and complete test groups

The figures select complete workload sweeps from the numeric projections.
The [original selection manifest](figure-selection.json) is a historical record of the original
settings, frontier counts, and subset statistics. Its K3 statistics describe
the earlier study on SGLang 0.5.19 with median TPOT; its V4.1 frontier counts and error
statistics describe the simulation points of the original selection, its
`v41-fixed-cold-pareto` entry describes a cold-input figure that is not rendered, and its
`v41-fixed-prefix-pareto` entry describes the earlier S06/S16 selection. Current coordinates, frontier membership, K3
complete/displayed error statistics and the AgentX and Fixed comparison statistics are recorded in
[plot-presentation.json](../figures/plot-presentation.json). The selected K3 and AgentX workloads are unchanged.
Each selected workload/layout sweep retains
every tested batch or concurrency value, including dominated points. No individual samples are
removed to improve agreement, and no new samples or smoothed curves are introduced.

The K3 figure omits the 8,192-input/1,024-output scenario from the article's visual examples.
That scenario has an interactivity MAPE of 3.2724%, the displayed four have 4.4139%. This is an
editorial omission, not a scientific exclusion from the study or its whole-test group error
statistics. The remaining four panels each retain batch/concurrency settings 1, 2, 4, 8, 16, 32,
and 64.

The Fixed figure selects the cached scenarios that `fixed-prefix-curves.json` labels
`128K / 2K · E 512` and `256K / 2K · E 512`, S08 and S18 of the hardware cohort. Each panel retains all
nine configurations: TP2 at concurrency 1, 4, 8, 16, and 32; TP4 at 1, 2, 8, and 16. The
simulation has 512 more cached tokens
([reference geometry](#cached-prefix-illustration-and-reference-geometry)), so the overlay
is not a same-input accuracy test.

Neither editorial selection defines a new accuracy result or establishes the superiority of a
particular layout.

AgentX includes the same nine configurations from the 0.5.21 simulation, the December 10
AMD internal measurements, and InferenceX.
TP2 and TP4 are overlaid on one AgentX axis, using circles and squares respectively.
TP2/TP4 points are pooled for frontier selection within each source, producing three curves.
The main article quotes complete-test group K3 MAPE and coordinate MAPE over every
matched 0.5.21 AgentX and prefix-reuse configuration pair. The cold Fixed comparison is
retained with the source data but is not presented in the article. The cached Fixed
illustration uses another simulation capture and hardware cohort.

## K3 source and normalization

The two retained releases are prediction release
`prediction-kimi-k3-mi355x-sglang-0522-tp8-20261208` and real-serving release
`realrun-kimi-k3-mi355x-sglang-0522-tp8-20261208-all`. The model is Kimi-K3 revision
`a590ce090cb049c93a33dfe8c208ec652aa20503`, on eight MI355X GPUs with TP8/EP1/PP1,
SGLang 0.5.22, graph execution, BF16 attention and FP8 KV cache. The JSON records the source
release IDs, code/data revisions and exact joined workload identities.

The prediction reads a collection of 2026-12-07 on that SGLang build; the recipe of both releases
names it `perfdb-local`. The serving sweep of 2026-12-08 ran at the commit the
JSON records; its server fills a prefill forward with waiting requests up to the 16,384-token chunk.
Both releases are retained outside the repository. The study replaces the earlier one on
SGLang 0.5.19, whose releases were `prediction-v2026.09.15.1-kimi-k3-mi355x-sglang-0519-tp8` and
`realrun-kimi-k3-mi355x-sglang-0519-tp8-20260910-all`.

The real-run release uses median aggregation. The current blog input derives each
case's **mean request TPOT** from that release's verified raw `tpot_ms_mean` field.
There is one run per case, so no reduction across runs is
needed. The `reference_projection` record identifies this derived input as
`kimi-k3-static-mean-tpot-v1` and names that release. Release IDs, measured case
IDs, prediction values, throughput values, and evidence bytes are preserved. The release's
median TPOT is not relabeled as a mean. Interactivity is `1000 / mean TPOT (ms)`, not the mean
of individual request rates. The mean-field change does not affect throughput.

This is the default model-forward calibration, without the optional serving overlay. Its serving
reference includes work outside the static model. It is a cross-boundary diagnostic comparison,
not an independent model-forward holdout. See the
[K3 validation report](../../developer/validation.md#built-in-estimator).

The static estimator's numerator is `OSL - 1`. The serving source counts all `OSL` output tokens.
The measured throughput is projected by multiplying it by `(OSL - 1) / OSL`.
This projection preserves the original benchmark
time denominator. The JSON retains both the original measured throughput and the projected value.
It does not reconstruct throughput from rounded request rates.

For the displayed total-token axis, divide each stored decode-output rate by `OSL - 1`
and multiply by `ISL + OSL`. This changes the token numerator while preserving each
source's original time denominator. Both sides receive the same positive factor within
a setting, so throughput percentage errors are unchanged. The source output rates remain
in the JSON; `summary.total_tps_gpu` and the presentation record report the total-token errors.

With this normalization, complete-test group coordinate MAPE is 4.1856% for interactivity and 3.9968% for
throughput. Median coordinate APE is 2.0462% and 2.0990%; maximum APE is 12.8437% and 13.6179%.
TPOT MAPE itself is 3.9998%; taking the reciprocal changes relative error, so this
is different from interactivity MAPE.

## End-to-end source and test group selection

The cold Fixed points of `end-to-end-curves.json` are those of
`upstream-baseline-fixed.json`
(162 Fixed cases) at revision `8fd92345cb8269d9473d7fea1f1cbfacce9e9c7c`: SDK
`3b029327849ddc0dae846951348da85eb5d98b72` and, for every case used here, an image built from
`docker/simulator/Dockerfile` at that revision. Fixed interactivity is `1 / mean_tpot_seconds`
and Fixed throughput `total_throughput_tokens_per_second_per_gpu`.

Fixed uses supplied per-point mean acceptance. Simulation
temperature 1/top-k 1 and hardware temperature 0 remain different sampling conditions. Of the
162 cases, only the 36 cold ones match the hardware reference's input geometry. Admission to that
comparison test group uses the geometry flag and is independent of prediction error. Cached-prefix
cases remain outside this same-input comparison; the
[cached-prefix figure](#cached-prefix-illustration-and-reference-geometry) reads its own sources.
The [Fixed report](../../developer/validation.md#v41-fixed) states the errors of the same cold
cases by layout, as time per output token rather than its reciprocal. Its acceptance outcome
is not changed by this article's metric selection.

Figure 3 uses the Dashboard Pages deployment from CI run `48514648959` at commit
`1716018310059fdfe7ccfb99fee9d8507e7f58df`. The simulation uses the reviewed Replay
publication at SDK revision `9b592c18030e2a9d4ce3c1196b1502b4f3500a7c`, with SGLang 0.5.21 and
MI355X PerfDB data collected on 0.5.21. The measured series is the default December 10 AMD internal
Replay cohort of that Dashboard deployment, on
`0.5.21.dev20261013+g74e0a47863`. Both series use the same model revision and match by TP and
session concurrency. Each closed-loop replay completes requests according to its own timing.

The simulation coordinates are
`stats.interactivity_tokens_per_second_per_user.p90` and `total_tokens_per_second_per_gpu`
from `data/prediction-ci/reviewed-agentx/dashboard-statistics.json`. The AMD internal coordinates
are `stats.interactivity.p90` and `perGpu` from the catalog-selected member
of `data/realrun-versions/`. The InferenceX coordinates
are `point.percentiles.interactivity.p90` and `point.y_per_gpu` from
`data/verified-public-replay/v41-replay-oct15.json`.
All three series use the reciprocal of the P90 full-response ITL in seconds. The projection stores
deployment-total throughput, and the renderer divides by the allocated GPU count.
Over all nine pairs, MAPE is 3.4534% for P90 interactivity and 2.2119% for per-chip throughput.

## Cached-prefix illustration and reference geometry

[fixed-prefix-curves.json](fixed-prefix-curves.json) holds the two scenarios at P90 interactivity.
Only the required scalar and configuration fields are exported;
source files remain unchanged. No points are copied from a screenshot or reconstructed from
plotted pixels.

The simulation points are those of
`upstream-baseline-fixed.json`
as revision `fffdc4dc699603f048658aa27a3d8f9791cb82c3` captured it. That reference holds means:
its `total_throughput_tokens_per_second_per_gpu` is the throughput. The P90 of a case is
`stats.interactivity_tokens_per_second_per_user.p90` of `dashboard-statistics.json` in artifact
`sglang-simulator-fixed-47736113269-1`, the full run of 2026-12-07 on `main` (run
47736113269), whose mean TPOT and throughput are those of the reference in all 162 cases.
The artifact is not in this repository.

The hardware points are `percentiles.interactivity.p90` and `y_per_gpu` of the cohort
`v41-aiperf-single10-20261128`, in the source file the JSON names,
`realrun-versions/v41-synthetic-aiperf-20261128.json`. The cohort is
DeepSeek-V4.1-Flash revision `5254448103b6254fc646dacbca1cbbf20e9216c1` on MI355X,
SGLang `0.5.22.dev20261021+g2815eed49c`, TP2 and TP4, non-streaming requests from AIPerf 0.13.0,
and ten formal requests per concurrent client, 10 to 320 a case.

On both sides P90 interactivity is `1 / P90(TPOT)` over the formal requests of a case, by linear
interpolation, and the TPOT of a request is its time after the first token over its output
tokens after the first. The hardware server of this cohort ran each case at a set mean
acceptance length, the one the simulation of that case is given; the observed length is within
0.4% of it in all 18 cases. The requests of a point therefore advance alike on both sides,
which they do not on the hardware of 2026-10-30, where each request accepted naturally. The [Fixed report](../../developer/validation.md#v41-fixed)
states means against that earlier hardware and states no percentile error.

Simulated and hardware requests add 512 new input tokens and generate 2,048 output tokens.
Their cached history lengths differ:

| Scenario | Simulated total input | Simulated cached prefix | Hardware total input | Hardware cached prefix |
| --- | ---: | ---: | ---: | ---: |
| `128K / 2K · E 512` | 131,584 | 131,072 | 131,072 | 130,560 |
| `256K / 2K · E 512` | 262,656 | 262,144 | 262,144 | 261,632 |

Coordinate MAPE over the nine pairs of a panel is 5.64% for P90 interactivity and 12.36% for
throughput at 128K, 6.02% and 13.74% at 256K. The largest P90 errors,
21.37% and 16.38%, are at TP2 with 32 requests at once; the largest throughput errors, 39.34%
and 37.31%, at TP4 with 8.

All 18 configuration pairs explicitly mark the two geometries in the source data.
The figure overlays both sources, with the geometry difference stated in its caption.
No coordinate is rescaled to make the histories appear equal, and the curves are not presented
as a same-input accuracy test. Each simulation retains its supplied mean acceptance length;
the curve is not a controlled experiment that changes only concurrency.
Throughput includes reused input tokens, so it is a serving-workload rate, not the rate of newly
computed prompt tokens.

The plot pools TP2 and TP4 by per-chip rate under the
[Pareto rule below](#empirical-pareto-envelopes). The deployments allocate different total GPU counts. This envelope does
not estimate capacity under a fixed total GPU budget, account for fleet packing, or establish
an optimum over untested layouts.

## Empirical Pareto envelopes

For Pareto selection, higher values are preferred on both axes. A point is dominated only when
another comparable point is at least as high on both coordinates and strictly higher on one.
K3 groups by source and workload.
AgentX and the cached-prefix illustration pool TP2 and TP4 within each workload and source
to compare deployment options. Source series are never pooled. The K3 and end-to-end JSON record
frontier membership under the rule each states; that of `end-to-end-curves.json` keeps TP layouts
separate. Every sample within a displayed sweep remains visible even when dominated. The figures
show membership recomputed with per-chip throughput; the plotted values are in
`figures/plot-presentation.json`.

The figures use filled markers for non-dominated points and hollow markers for dominated points.
Prediction and measurement have distinct line styles in comparison figures.
The cached-prefix figure uses marker shapes for TP2/TP4 and one
envelope across layouts per source. Panel labels, axis units, and per-figure legends identify
the comparison groups. A few shared labels link the same tested configuration
across sources: `C` is concurrency; in the K3 figure, `B` is the Estimator's
fixed batch size and `C` is serving concurrency. Leader lines only identify
samples; they do not change the frontier or add data points.

Lines connect the observed non-dominated points in horizontal-coordinate order. They are not
interpolated predictions, confidence intervals, a complete configuration search or proof of a
continuous optimum. The source numbers and original experimental acceptance remain unchanged.

## Light and dark presentation

The article is delivered as Markdown with relative image links. Each plot has light and dark
PNG/SVG assets. Theme variants preserve the same selected coordinates, axis ranges, labels, and
frontier membership. The Markdown embeds high-resolution, opaque light and dark PNGs, so text and colors
remain stable across Markdown viewers without JavaScript, custom CSS, or a separate HTML page.

Method and metric definitions live
in the Markdown text and captions; each plot carries a one-line note on its interactivity.
SVG plot labels remain text for validation;
PNGs and descriptive Markdown alt text remain the primary
reading format. Dark colors are explicitly chosen, with no image-inversion filter.

| Study | Light vector | Dark vector |
| --- | --- | --- |
| Kimi-K3 static | [SVG](../figures/kimi-k3-static-pareto.svg) | [SVG](../figures/kimi-k3-static-pareto-dark.svg) |
| V4.1 fixed prefix reuse | [SVG](../figures/v41-fixed-prefix-pareto.svg) | [SVG](../figures/v41-fixed-prefix-pareto-dark.svg) |
| V4.1 AgentX | [SVG](../figures/v41-agentx-pareto.svg) | [SVG](../figures/v41-agentx-pareto-dark.svg) |

The article embeds static PNGs of the
[cost framework](../figures/simopus-cost-model.svg) and
[AgentX integration](../figures/simopus-agentx-sglang-integration.svg) in both themes;
the linked SVGs provide vector alternatives for export. Their line art, icons
and tinted surfaces follow the architecture overview while retaining the detailed
collection and Simulator flows. Result curves use red
for SimOpus estimates and blue for measurements. Figure 3 uses green for InferenceX.

The article pairs light and dark figures; the ROCm publishing template
needs its own theme integration.
