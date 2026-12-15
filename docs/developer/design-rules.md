# Design rules

Apply these rules when a change touches shared costs, moves behavior between
components or integrates a model. The
[architecture overview](architecture/overview.md) describes the components
and data flow they protect.

| Your change | Read |
| --- | --- |
| Changes a shared measurement or a model-forward cost | [Accuracy changes and generalization](#accuracy-changes-and-generalization) |
| Moves behavior or adds a helper, adapter or abstraction | [Cohesion and interface review](#cohesion-and-interface-review) |
| Adds or extends a model | [Uniform model integration](#uniform-model-integration) |

## Accuracy changes and generalization

Accuracy improvements must correct attributable measurement or modeling mechanisms in their
shared owner. Preserve the UMD -> CollectPlan -> Collector -> PerfDB -> prediction path. Model
families and dispatch may describe different real execution paths; benchmark case identity
must not select an alternative formula just to reduce its error.

A common collection command does not make all measured costs interchangeable. Account for the
executed work, timing boundary, eager/graph realization, fusion and communication ownership when
defining compatible costs. Include each required operation once. Device execution time, host
submission time and request latency have different scopes; a change of timer alone does not prove
their equivalence. Graph capture does not establish that communication is free or independent
operations overlap. A changed measurement boundary requires newly identified evidence, not
relabeling existing rows.

For model-forward costs, do not introduce model/GPU/case-specific multipliers,
offsets, batch breakpoints, selected exclusions or fitted forward anchors merely
to improve an evaluation score. Exposing such values
through a generic calibration interface does not establish generalization. Fix omitted work,
double counting, incompatible realizations and collector perturbation before considering
calibration. Any proposed calibration must have an explained mechanism, independently measured
parameters, an explicit domain and frozen held-out validation; its evaluation references must not
also determine those parameters. Existing calibrations keep their original evidence and scope.

The [empirical PD serving TTFT estimate](notes/prefill-ttft.md#with-fixed-parameters) is a separate,
explicitly empirical use of supplied parameters. Its reference workloads may
also supply those parameters; report such comparisons as same-sample agreement,
not independent validation or evidence of transfer. This exception does not
permit changes to measured rows, model-forward costs or Simulator costs.

Before implementing a shared measurement or numerical prediction change, freeze the complete
affected maintained-model/case inventory, including built-in and Simulator consumers. Refresh
measurements whose execution or measurement semantics change through ordinary collection, then
compare before/after predictions against matched real measurements for every affected case. Keep
the collection, prediction and reference identities, per-case errors, aggregate errors and
improved/regressed/unchanged/incomplete outcomes reviewable. Missing resources or references and
failed runs remain incomplete; they do not authorize silently reducing the acceptance matrix.
Justify any unaffected cases through the changed call path rather than their observed error.

Validate corrected components and their composition against matched model forwards before using
serving results to assess request behavior. A whole-forward reference is an independent check,
not an automatic residual term. Use held-out workloads across the claimed model/GPU/topology/mode
domain, report regressions and unresolved residuals, and distinguish verified defects from
unmeasured causal hypotheses. Lower aggregate MAPE, predictions that did not change and errors
that cancel each other do not establish physical correctness or generalization. Acceptance
requires the complete matrix and an explicit assessment of regressions, not improvement on the
triggering case alone or an assumption that every case must improve.

## Cohesion and interface review

Place behavior with the domain that owns its state and lifecycle. Keep model
computation, source preparation, storage and process orchestration independently
changeable through explicit contracts. A shared helper belongs in the component
whose policy it implements; generic utilities should not become a second domain layer.
Introduce an abstraction for a stable semantic boundary or concrete reuse.

Adapters translate domain values and results. Keep CLI namespaces, framework
workers, scheduler objects and presentation state outside SDK contracts. Preserve
public units, defaults, errors, serialization and source identities when moving
implementation. Numerical and structured-evidence paths share preparation and
cost selection; diagnostic and cache lifetimes follow their domain inputs and
resource ownership.

## Uniform model integration

These rules apply to every model, ordinary decoder models and V4.1/DSpark alike, and
to both consumers of a cost: the Built-in Estimator and the Framework Simulator. No
change adds code that departs from them; a path that predates them is brought under
them.

1. **One cost path.** The cost of a forward comes from a UMD graph, registered
   operations, the rows of the PerfDB and the shared lookup. A model family declares
   its graph and has no cost engine or row reader of its own. Model and source
   variation belongs in family and operation registries and execution profiles.
   Simulator adapters own no cost formula, graph assembly, interpolation, calibration
   or source validator.
2. **An operation is a measured boundary.** It declares the work it includes. A
   kernel, a fused module, a segment of a worker call and a complete forward are all
   valid boundaries, and models need not share one granularity. Nested boundaries are
   alternatives: a graph adds only boundaries that do not overlap, and never adds a
   boundary to one that encloses it.
3. **A row is identified by the coordinates of its work.** The coordinates are what
   the state and the input of the work reduce to, with the discrete facts of its
   realization: parallel layout, execution mode, captured graph. The name of a run or
   a profile, a request id, a serialized document and a field that does not change
   the cost are not part of the identity.
4. **One reduction.** The SDK reduces the ordered requests of a forward to
   coordinates once (`summarize_extend_batch`). An operation selects its coordinates
   from that reduction.
5. **One lookup.** A measured point answers exactly, a point inside the measured
   range is interpolated and a point outside it is extrapolated; the result says
   which of the three happened. An operation declares its axes and has no lookup
   code of its own.
6. **An estimate is explicit.** An analytic or fitted estimate is a separate source
   that the caller selects. It never answers in place of a measurement unnoticed,
   and it defines neither an identity nor coverage.
7. **Collection covers prediction.** Collection and prediction share the definitions
   of operations and coordinates. A Collection samples a grid over a declared range
   that is wider than the predictions it serves, and the measured range of an
   operation can be read.
8. **The named runs select the data.** A prediction reads the completed runs it names,
   where the run that ended last answers a point.
9. **One forward entry.** A forward is an ordered list of stages, each priced once;
   an ordinary model has one stage. Token progress belongs to the Simulator: shared
   SDK readers validate observations, a Simulator-side progress model produces
   declared outcomes, and the Simulator applies them and advances time. The latency
   provider neither samples progress nor mutates scheduler state, and conditional
   workload information stays explicit in evaluation provenance.
10. **Replace, then remove.** A change that replaces a path removes it in the same
    change. A refactor leaves the predictions and simulations of the same recipes and
    cases as they were before it; a change that moves a number reports the values
    before and after against held-out measurements
    ([accuracy changes](#accuracy-changes-and-generalization)).

Each consumer retains its own system behavior and verification scope. A cost call
alone does not qualify native scheduling, cache or speculative progress; record
missing consumer capabilities explicitly. Collector shared contracts must not depend
transitively on prediction implementations.

Adding a model preserves supported models, public calls, CollectPlan paths and result
readers, and does not require existing data to be rewritten or recollected.

See [simulator integration](architecture/sglang-simulator-integration.md) for
request translation, cost calls and clock updates.
