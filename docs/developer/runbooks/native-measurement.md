# Native prediction and calibration checks

Use this runbook to check a V4.1 native-segment prediction policy, a decode
calibration model and a memory calibration. Start with
[native segment data and prediction inputs](native-inputs.md) for lookup and
fallback rules and the [collector development constraints](../native-implementation-details.md)
for how measurements are collected. Store generated evidence outside Git.

The checks below apply to the worker-segment rows prediction reads from the PerfDB: the
`DsparkSegmentPrefill` and `DsparkSegmentDecode` rows of the `dspark_segments` Collection.

## Prediction policy checks

For native V4.1 segment costs, explicit HYBRID operation options may supply a typed
`NativeSegmentAnalyticModel` for numeric data misses. Preserve the model's version,
canonical model-config/profile/TP binding, declared hardware rates, calibration-anchor
identity and per-segment contribution evidence. Keep SILICON as the strict default;
invalid source/material and unsupported capture or progress semantics must still fail.
Analytic `sol` estimates and resulting `mixed` totals are predictions, not new PerfDB
rows, qualification, exact silicon initial-state witnesses or accuracy acceptance.
See the [native-segment analytic contract](../architecture/deepseek-v41.md#explicit-analytic-native-segment-fallback).
Segment B1 costs do not admit complete-forward B2 costs; each source/domain keeps
its own collection run and scope.

Pass an explicit typed analytic model through the UMD operation options for
HYBRID missing-data estimates, including B>1. Do not turn identity failures into
missing data, or label theory and residual estimates as measured interpolation.

For profile-aware decode, ordered SDK histories and the anchor histories of a decode calibration
include the current token. The decode rows of `mla_module` exclude it. Require the `whole_forward_anchor_plus_mla_contrast_v2`
calibration model for new history-contrast fits. `v1` profiles keep their original
component coordinates and predictions; they are not reinterpreted as corrected fits.
Regenerate and independently validate a v2 calibration rather than relabeling an existing artifact.

## Memory calibration acceptance

For memory calibration, follow the [resource-budget reference](../reference/resource-budget.md). Verify
resident tensors and cache/state differentials before fitting system parameters or a cache auxiliary
slope. Freeze fit/holdout cases and thresholds before GPU execution; use fresh native processes at
the proposed capacity. Keep nested allocator peaks apart from synchronized device
boundary samples; do not combine peaks and unattributed residuals from different times. Preserve
failed runs; store optional parameter sets and exact diagnostic profiles in
run-owned storage outside the committed PerfDB until review. `load_memory_parameters` requires explicit artifact,
entry and runtime/domain selection; verify the supplied values against the actual deployment and
enforce EP/PP, cache-layout and backend restrictions absent from its schema. Ordinary formula use
needs no profile. A successful fit/holdout does not validate unmeasured configurations or promote
global defaults; exact profiles remain bounded diagnostic replay.

The [MI355X report](../validation.md#analytical-memory)
records one executed scope and does not authorize other stacks or models.
