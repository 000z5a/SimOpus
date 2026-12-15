"""Explicit analytic costs for missing native segments, never measured rows.

What a segment does is its stages
(:mod:`simopus.sdk.estimator.operations.compute.segment.stages`). The model holds the
parameter document of a caller: the policy that prices the stages as one or as the
steps of the segment, the latency of a collective call and of a launch, and the
residual calibrations. It prices on the description of a GPU and on the geometry of
the model as they are when it is built, and does not predict token acceptance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import math

from simopus.utils.serialization import canonical_json_bytes
from simopus.sdk.estimator.operations.compute.segment.prefill import (
    UNIFORM_PREFILL_CALIBRATION,
    uniform_cached_prefill_domain,
    uniform_prefill_stencil,
)
from simopus.sdk.estimator.operations.compute.segment.stages import (
    as_steps,
    as_work,
    segment_geometry,
    segment_stages,
    segment_workload,
)
from simopus.sdk.estimator.operations.work import price, price_steps
from simopus.sdk.contracts.runtime.forward_input import NATIVE_LAYOUTS
from simopus.sdk.perfdb.dspark_segment import NativeSegmentQuery
from simopus.sdk.perfdb.system_spec import SystemSpec

POLICY = "dsv41_native_region_roofline_v5"
EXTEND_STAGE_POLICY = "dsv41_native_extend_stage_roofline_v5"
BATCH_RESIDUAL_CALIBRATION = "qualified_batch_launch_residual_v1"
RESIDUAL_CALIBRATIONS = ("qualified_launch_residual", BATCH_RESIDUAL_CALIBRATION)


# Conditional source semantics, not an attestation of loaded aliases or timing.
def _anchor_shape_key(shape):
    """Snapshot every scalar once, with the same bounded full-input cache scope."""
    if type(shape) is not dict:
        return None
    size = 0
    for key, value in shape.items():
        if type(key) is not str or type(value) not in (str, int):
            return None
        size += len(key) + (len(value) if type(value) is str else 32)
        if size > 64 * 1024:
            return None
    # Input order may cause an extra cache miss, but never changes canonical
    # tie-breaking bytes or drops a coordinate from the key.
    return tuple(shape.items())


@dataclass(frozen=True, slots=True, eq=False)
class _FrozenAnalyticAnchors(Sequence):
    """Complete immutable calibration arguments; not measurement qualification.

    The snapshot holds the stored points of one segment, however many a run has: what an
    estimate needs of them is compiled once for the snapshot, not once for every query.
    """

    rows: tuple
    _keys: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.rows) is not tuple:
            raise ValueError("complete analytic anchor snapshot required")
        keys = []
        for row in self.rows:
            if type(row) is not tuple or len(row) != 2:
                raise ValueError("immutable anchor row required")
            items, latency = row
            if type(items) is not tuple:
                raise ValueError("immutable anchor coordinates required")
            shape = dict(items)
            if (
                len(shape) != len(items)
                or not {"segment_kind", "phase"} <= shape.keys()
                or _anchor_shape_key(shape) != items
                or any(type(v) is int and v.bit_length() > 256 for v in shape.values())
                or type(latency) not in (int, float)
                or type(latency) is int
                and latency.bit_length() > 256
                or not math.isfinite(latency)
                or latency <= 0
            ):
                raise ValueError("complete finite analytic anchor required")
            keys.append((shape["segment_kind"], shape["phase"]))
        object.__setattr__(self, "_keys", tuple(keys))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple((dict(items), latency) for items, latency in self.rows[index])
        items, latency = self.rows[index]
        return dict(items), latency

    def __iter__(self):
        return ((dict(items), latency) for items, latency in self.rows)


def _freeze_analytic_anchors(anchors):
    """Keep optional preparation outside data admission and the legacy API."""
    if type(anchors) is not tuple or any(
        type(shape) is not dict for shape, _ in anchors
    ):
        return None
    try:
        return _FrozenAnalyticAnchors(
            tuple((tuple(shape.items()), latency) for shape, latency in anchors)
        )
    except (TypeError, ValueError):
        return None  # Original query-time validation remains authoritative.


def _anchor_distance(phase, batch, extend, prefix, shape, coordinates):
    anchor_extend, anchor_prefix, shape_bytes = coordinates
    return (
        abs(shape["batch_size"] - batch),
        abs(anchor_extend - extend) if phase == "prefill" else 0,
        abs(anchor_prefix - prefix),
        shape_bytes,
    )


@dataclass(frozen=True, slots=True)
class NativeSegmentAnalyticModel:
    """The parameter document of a caller, the description of a GPU and source-bound analytic assumptions."""

    schema_version: int
    policy: str
    tp_size: int
    collective_latency_ms: float
    launch_latency_ms: float
    system_spec: SystemSpec
    calibration: str = BATCH_RESIDUAL_CALIBRATION
    _geometry: tuple = field(init=False, repr=False, compare=False)
    _parameters: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if (
            type(self.schema_version) is not int
            or self.schema_version != 2
            or self.policy not in (POLICY, EXTEND_STAGE_POLICY)
            or type(self.tp_size) is not int
            or (self.tp_size, 1) not in NATIVE_LAYOUTS
            or self.calibration
            not in ("none", *RESIDUAL_CALIBRATIONS, UNIFORM_PREFILL_CALIBRATION)
        ):
            raise ValueError("native analytic model version/topology differs")
        if (
            self.calibration == UNIFORM_PREFILL_CALIBRATION
            and self.policy != EXTEND_STAGE_POLICY
        ):
            raise ValueError(
                "uniform prefill residual requires the staged segment policy"
            )
        for name in ("collective_latency_ms", "launch_latency_ms"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"native analytic model invalid latency: {name}")
        object.__setattr__(self, "_geometry", segment_geometry())
        spec = self.system_spec
        rates = {
            "hbm_bandwidth_bytes_per_second": spec.hbm_bandwidth_bytes_per_second,
            "link_bandwidth_bytes_per_second": spec.link_bandwidth_bytes_per_second,
            **{
                f"{dtype}_flops_per_second": spec.matrix_flops_per_second(dtype)
                for dtype in ("bf16", "fp8", "fp4", "fp32")
            },
            "vector_flops_per_second": spec.vector_flops_per_second,
        }
        # What an estimate reports as its parameters: the document, with the rates
        # of the description in the place of the description.
        parameters = {}
        for name, f in self.__dataclass_fields__.items():
            if name == "system_spec":
                parameters.update(rates)
            elif f.init:
                parameters[name] = getattr(self, name)
        object.__setattr__(self, "_parameters", parameters)

    @classmethod
    def from_dict(cls, value: Mapping, system_spec: SystemSpec):
        """Build the model of the parameter document ``value`` on the GPU ``system_spec`` describes.

        The document holds ``schema_version``, ``policy``, ``tp_size``, the two
        latencies and ``calibration``; the rates are those of the description. The
        GPUs its link connects hold a tensor-parallel group, and the link rate is that
        of all the links of one GPU.

        Example:
            ``NativeSegmentAnalyticModel.from_dict({"schema_version": 2, "policy":
            "dsv41_native_region_roofline_v5", "tp_size": 2, "collective_latency_ms": 0.0,
            "launch_latency_ms": 0.0, "calibration": "none"}, database.system_spec)``
        """
        document = {
            name
            for name, f in cls.__dataclass_fields__.items()
            if f.init and name != "system_spec"
        }
        if not isinstance(value, Mapping) or set(value) != document:
            raise ValueError(
                "native analytic model requires its exact versioned fields"
            )
        tp_size, connected = value["tp_size"], system_spec.num_gpus_per_node
        if type(tp_size) is not int or not 0 < tp_size <= connected:
            raise ValueError(
                f"the link of {system_spec.gpu_sku} connects {connected} GPUs, which "
                f"hold no tensor-parallel group of {tp_size!r}"
            )
        return cls(**value, system_spec=system_spec)

    def to_dict(self):
        """Return the parameter document with the rates of the description."""
        payload = _model_parameter_payload(self)
        if payload is not None:
            # Public evidence must never alias cached parameter storage.
            return dict(payload[0])
        return dict(self._parameters)

    @property
    def canonical_json(self):
        """The canonical JSON text of the model parameters; it keys the anchor caches.

        Example:
            ``'{"bf16_flops_per_second":2500000000000000,...,"tp_size":2}'``
        """
        payload = _model_parameter_payload(self)
        if payload is not None:
            return payload[1]
        return canonical_json_bytes(self.to_dict()).decode()

    def _terms(self, workload):
        """Return the terms of the price of ``workload`` as one stage: a segment, or a stage of it."""
        _, terms = price(
            as_work(workload),
            self.system_spec,
            collective_latency_ms=self.collective_latency_ms,
            launch_latency_ms=self.launch_latency_ms,
        )
        return terms

    def _price(self, query, *, evidence=True):
        """Return the workload of the segment of ``query``, the terms of its price and its stage evidence.

        What the segment does is its stages. The region policy prices their sum as
        one stage. The staged policy prices the stages of a network segment as the
        steps of the segment, one after the other. Under either the segment launches
        one kernel a synchronization point. Without ``evidence`` only the terms are
        returned.
        """
        if query._runtime_coordinates().tp_size != self.tp_size:
            raise ValueError("native analytic query TP differs from model")
        stages = segment_stages(query, self._geometry)
        staged = self.policy == EXTEND_STAGE_POLICY and len(stages) > 1
        whole = None if staged and not evidence else segment_workload(stages)
        if staged:
            _, terms = price_steps(
                as_steps(stages),
                self.system_spec,
                collective_latency_ms=self.collective_latency_ms,
                launch_latency_ms=self.launch_latency_ms,
            )
            steps = terms.pop("steps")
        else:
            terms = self._terms(whole)
        if not evidence:
            return None, terms, None
        if not staged:
            return whole, terms, None
        aggregate = self._terms(whole)
        return (
            whole,
            {**aggregate, **terms},
            dict(
                policy=EXTEND_STAGE_POLICY,
                aggregate_roofline_ms=aggregate["roofline_ms"],
                serial_stage_roofline_ms=terms["roofline_ms"],
                stages=[
                    dict(name=name, workload=stage, contributions_ms=step)
                    for (name, stage), step in zip(stages, steps)
                ],
                scope="the stages of the forward by kind of operator; not a measured kernel timeline",
            ),
        )

    @staticmethod
    def _branch(query):
        native = query.native_input
        if native.phase == "prefill":
            return (
                "prefill",
                all(r.prefix_len == 0 for r in native.requests),
            )
        runtime = query._runtime_coordinates(native)
        return (
            "decode",
            runtime.target_attention_variant,
            runtime.buffer_device_matches,
            runtime.buffer_capacity >= len(native.requests),
            runtime.planner is None,
            tuple(
                sorted(
                    {
                        "windowed" if r.prefix_len >= 128 else "short"
                        for r in native.requests
                    }
                )
            ),
        )

    @lru_cache(maxsize=256)
    def _anchor_query(self, model_json, shape_items):
        # Full scalar keys retain original types/strings, including module_variant.
        # The model text also distinguishes serialized rates such as 1 and 1.0.
        query = NativeSegmentQuery.from_shape(dict(shape_items))
        return query, self._branch(query)

    @lru_cache(maxsize=256)
    def _anchor_base(self, model_json, shape_items):
        query, _ = self._anchor_query(model_json, shape_items)
        _, terms, _ = self._price(query, evidence=False)
        return terms["roofline_ms"] + terms["collective_ms"] + terms["launch_ms"]

    @lru_cache(maxsize=256)
    def _anchor_coordinates(self, model_json, shape_items):
        """Immutable ranking inputs, keyed by the complete qualified shape."""
        query, _ = self._anchor_query(model_json, shape_items)
        requests = query.native_input.requests
        return (
            sum(r.extend_len for r in requests),
            sum(r.prefix_len for r in requests),
            canonical_json_bytes(dict(shape_items)),
        )

    @lru_cache(maxsize=128)
    def _compiled_anchor_candidates(self, model_json, anchors, kind, phase, branch):
        candidates = []
        for items, latency in anchors.rows:
            shape = dict(items)
            if shape["segment_kind"] == kind and shape["phase"] == phase:
                _, anchor_branch = self._anchor_query(model_json, items)
                if anchor_branch != branch:
                    continue
                base = self._anchor_base(model_json, items)
                candidates.append(
                    (
                        shape,
                        float(latency),
                        base,
                        self._anchor_coordinates(model_json, items),
                    )
                )
        return tuple(candidates)

    @staticmethod
    def _anchor_residual(row):
        return max(0.0, row[2] - row[3])

    @staticmethod
    def _anchor_evidence(row):
        _, shape, observed, base = row
        return dict(
            shape=dict(shape) if type(shape) is dict else shape,
            observed_ms=observed,
            analytic_ms=base,
            nonnegative_launch_residual_ms=NativeSegmentAnalyticModel._anchor_residual(
                row
            ),
            negative_residual_not_fitted=observed < base,
        )

    @classmethod
    def _batch_residual(cls, query, eligible, *, _include_metadata=True):
        """Bracket existing SOL residuals, without broadening their eligibility.

        Query work retains every P/Q and the actual physical graph padding. The
        existing analytic branch is an approximation, not a source-work equality
        proof. A bracket must not turn it into measured interpolation evidence.
        """
        if query.segment_kind != "decode_target":
            return None
        batch = len(query.native_input.requests)
        by_batch = {}
        for row in eligible:
            size = row[1]["batch_size"]
            if size not in by_batch or row[0] < by_batch[size][0]:
                by_batch[size] = row
        if batch in by_batch:
            return None  # Same-B calibration keeps its previous exact ordering.
        lower = max((size for size in by_batch if size < batch), default=None)
        upper = min((size for size in by_batch if size > batch), default=None)
        if lower is None or upper is None:
            return None  # No residual extrapolation is added.
        weight = (batch - lower) / (upper - lower)
        lo_row, hi_row = (by_batch[size] for size in (lower, upper))
        residual = (1 - weight) * cls._anchor_residual(
            lo_row
        ) + weight * cls._anchor_residual(hi_row)
        if not _include_metadata:
            return residual, None
        lo, hi = (cls._anchor_evidence(row) for row in (lo_row, hi_row))
        return residual, dict(
            policy=BATCH_RESIDUAL_CALIBRATION,
            axis=dict(
                name="logical_batch_size",
                value=batch,
                lower=lower,
                upper=upper,
                upper_weight=weight,
            ),
            anchors=[lo, hi],
            nonnegative_launch_residual_ms=residual,
            scope="analytic same-branch residual approximation, not measured cost interpolation",
        )

    def _uniform_prefill_residual(self, query, eligible):
        domain = uniform_cached_prefill_domain(query)
        evidence = dict(policy=UNIFORM_PREFILL_CALIBRATION, status="unsupported_work")
        if domain is None:
            return None, evidence
        target, category = domain
        points = {}
        for _, shape, observed, base in eligible:
            if type(shape) is dict and all(
                type(k) is str and type(v) in (str, int) for k, v in shape.items()
            ):
                anchor, _ = self._anchor_query(
                    self.canonical_json, tuple(sorted(shape.items()))
                )
            else:
                anchor = NativeSegmentQuery.from_shape(shape)
            candidate = uniform_cached_prefill_domain(anchor)
            if candidate is None or candidate[1] != category:
                continue
            coordinate = candidate[0]
            entry = (shape, observed, base)
            if coordinate in points and (
                canonical_json_bytes(points[coordinate][0])
                != canonical_json_bytes(shape)
                or points[coordinate][1:] != entry[1:]
            ):
                return None, {**evidence, "status": "ambiguous_full_anchor_keys"}
            points[coordinate] = entry
        stencil = uniform_prefill_stencil(tuple(sorted(points)), target)
        if stencil is None:
            return None, {
                **evidence,
                "status": "outside_matching_FIT_convex_hull",
                "coordinates": list(target),
                "matching_geometries": len(points),
            }
        anchors = []
        for coordinate, weight in stencil:
            shape, observed, base = points[coordinate]
            anchors.append(
                dict(
                    coordinates=list(coordinate),
                    shape=dict(shape),
                    weight=str(weight),
                    observed_ms=observed,
                    analytic_ms=base,
                    nonnegative_launch_residual_ms=max(0.0, observed - base),
                    negative_residual_not_fitted=observed < base,
                )
            )
        residual = math.fsum(
            float(weight) * row["nonnegative_launch_residual_ms"]
            for (_, weight), row in zip(stencil, anchors)
        )
        return residual, {
            **evidence,
            "status": "applied_estimated_residual",
            "coordinates": list(target),
            "anchors": anchors,
            "assumption": "piecewise affine residual in uniform logical B/per-request P/Q; no extrapolation or measured work equivalence",
        }

    def estimate(self, query: NativeSegmentQuery, *, anchors: Sequence = ()):
        """Return an estimate plus evidence; anchors must already be qualified."""
        return self._estimate(query, anchors=anchors)

    def _estimate_numeric(self, query, *, anchors=()):
        return self._estimate(query, anchors=anchors, _include_metadata=False)[0]

    def _estimate(self, query, *, anchors=(), _include_metadata=True):
        if type(query) is not NativeSegmentQuery:
            raise TypeError("native analytic cost requires a typed native query")
        work, terms, stage_evidence = self._price(query, evidence=_include_metadata)
        calibrated = None
        uniform_evidence = None
        residual = 0.0
        if (
            self.calibration in (*RESIDUAL_CALIBRATIONS, UNIFORM_PREFILL_CALIBRATION)
            and anchors
        ):
            query_branch = None
            model_json = None
            # Older constructors allow subclasses here; do not newly cache them.
            cacheable_model = (
                type(self) is NativeSegmentAnalyticModel
                and type(self.policy) is str
                and type(self.calibration) is str
            )
            eligible = []
            native = query.native_input
            phase = native.phase
            requests = native.requests
            batch_size = len(requests)
            extend_tokens = sum(r.extend_len for r in requests)
            prefix_tokens = sum(r.prefix_len for r in requests)
            if type(anchors) is _FrozenAnalyticAnchors:
                if cacheable_model and _frozen_anchors_standard():
                    # Do not evaluate the query branch when no source/phase can
                    # match; preserve the original lazy failure/selection order.
                    matching = any(
                        kind == query.segment_kind and anchor_phase == phase
                        for kind, anchor_phase in anchors._keys
                    )
                    if matching:
                        query_branch = self._branch(query)
                        for (
                            shape,
                            latency,
                            base,
                            coordinates,
                        ) in self._compiled_anchor_candidates(
                            self.canonical_json,
                            anchors,
                            query.segment_kind,
                            phase,
                            query_branch,
                        ):
                            distance = _anchor_distance(
                                phase,
                                batch_size,
                                extend_tokens,
                                prefix_tokens,
                                shape,
                                coordinates,
                            )
                            eligible.append((distance, shape, latency, base))
                    anchors = ()
                else:
                    anchors = tuple(anchors)
            for shape, latency in anchors:
                if (
                    shape["segment_kind"] == query.segment_kind
                    and shape["phase"] == phase
                ):
                    if (
                        type(latency) not in (int, float)
                        or not math.isfinite(latency)
                        or latency <= 0
                    ):
                        raise ValueError(
                            "native analytic calibration anchor is invalid"
                        )
                    # Nonstandard mappings/values retain the original parser path.
                    # Never normalize unknown objects into a valid cached shape.
                    shape_items = _anchor_shape_key(shape) if cacheable_model else None
                    cacheable = shape_items is not None
                    if cacheable:
                        if model_json is None:
                            model_json = self.canonical_json
                        a, anchor_branch = self._anchor_query(model_json, shape_items)
                    else:
                        a = NativeSegmentQuery.from_shape(shape)
                        anchor_branch = self._branch(a)
                    if query_branch is None:
                        query_branch = self._branch(query)
                    if anchor_branch != query_branch:
                        continue
                    if cacheable:
                        base = self._anchor_base(model_json, shape_items)
                    else:
                        _, at, _ = self._price(a, evidence=False)
                        base = at["roofline_ms"] + at["collective_ms"] + at["launch_ms"]
                    # Prefill work depends on Q as well as P. Prefer a matching
                    # amount of new work before a nearby cached prefix. Decode
                    # retains its existing batch/prefix ordering.
                    # No observed latency participates in this ranking.
                    # Bound retained serialized text independently of the existing
                    # anchor parser cache. Unusual/large shapes use the same
                    # uncached arithmetic and canonical tie-break bytes.
                    if cacheable:
                        anchor_extend, anchor_prefix, shape_bytes = (
                            self._anchor_coordinates(model_json, shape_items)
                        )
                    else:
                        anchor_requests = a.native_input.requests
                        anchor_extend = sum(r.extend_len for r in anchor_requests)
                        anchor_prefix = sum(r.prefix_len for r in anchor_requests)
                        shape_bytes = canonical_json_bytes(shape)
                    distance = _anchor_distance(
                        phase,
                        batch_size,
                        extend_tokens,
                        prefix_tokens,
                        shape,
                        (anchor_extend, anchor_prefix, shape_bytes),
                    )
                    eligible.append((distance, shape, float(latency), base))
            if eligible:
                selected = min(eligible, key=lambda row: row[0])
                residual = self._anchor_residual(selected)
                if _include_metadata:
                    calibrated = self._anchor_evidence(selected)
                if self.calibration == BATCH_RESIDUAL_CALIBRATION:
                    bracket = (
                        self._batch_residual(query, eligible)
                        if _include_metadata
                        else self._batch_residual(
                            query, eligible, _include_metadata=False
                        )
                    )
                    if bracket is not None:
                        residual, calibrated = bracket
            if self.calibration == UNIFORM_PREFILL_CALIBRATION:
                interpolated, uniform_evidence = self._uniform_prefill_residual(
                    query, eligible
                )
                if interpolated is not None:
                    residual = interpolated
                    calibrated = None  # Multi-anchor evidence is retained below.
        total = (
            terms["roofline_ms"]
            + terms["collective_ms"]
            + terms["launch_ms"]
            + residual
        )
        if not math.isfinite(total) or total <= 0:
            raise ValueError(
                "native analytic model produced nonpositive/nonfinite cost"
            )
        if not _include_metadata:
            return total, None
        metadata = dict(
            analytic_policy=self.policy,
            model_parameters=self.to_dict(),
            workload=work,
            contributions_ms={**terms, "calibrated_launch_residual_ms": residual},
            calibration_anchor=calibrated,
            estimate_scope="one coordinated TP-group source segment; not a token-progress model",
            assumptions=[
                "the least work of the runtime's algorithm for the forward, at the peak rates of the hardware description; nothing measured or fitted",
                "routed experts a layer touches: the expectation under uniform routing, not an observed route",
                "a decode step commits one token of each request; no current outcome or mean-acceptance speedup",
                "no EP/ADP2; the bytes a collective brings into one GPU, over all the links of that GPU",
                "a stage takes the larger of its compute and its HBM time; its matrix products at each precision and its vector arithmetic compute one after the other",
                "geometry extrapolation is analytic, not qualified silicon or measured kernel equivalence",
            ],
            measured_row_created=False,
            performance_qualified=False,
        )
        if self.policy == EXTEND_STAGE_POLICY:
            metadata["stage_composition"] = stage_evidence
        if self.calibration == UNIFORM_PREFILL_CALIBRATION:
            metadata["uniform_prefill_calibration"] = uniform_evidence or dict(
                policy=UNIFORM_PREFILL_CALIBRATION, status="no_qualified_anchors"
            )
        return total, metadata


@lru_cache(maxsize=256)
def _cached_model_parameter_payload(typed_items):
    items = tuple((name, value) for name, _, value, _ in typed_items)
    return items, canonical_json_bytes(dict(items)).decode()


def _model_parameter_payload(model):
    # Subclasses and custom scalar objects keep the uncached serialization
    # path. Typed scalar values preserve JSON 1 versus 1.0; the extra float
    # identity also distinguishes accepted 0.0 from -0.0 despite equal hashes.
    if type(model) is not NativeSegmentAnalyticModel:
        return None
    items = tuple(
        (name, type(value), value, value.hex() if type(value) is float else None)
        for name, value in model._parameters.items()
    )
    if any(kind not in (str, int, float) for _, kind, _, _ in items):
        return None
    return _cached_model_parameter_payload(items)


def _frozen_anchor_interfaces():
    methods = (
        NativeSegmentAnalyticModel._branch,
        NativeSegmentAnalyticModel._anchor_query,
        NativeSegmentAnalyticModel._anchor_base,
        NativeSegmentAnalyticModel._anchor_coordinates,
        NativeSegmentAnalyticModel._anchor_evidence,
        NativeSegmentAnalyticModel._anchor_residual,
        NativeSegmentAnalyticModel._batch_residual,
        NativeSegmentAnalyticModel._uniform_prefill_residual,
        NativeSegmentAnalyticModel._compiled_anchor_candidates,
        NativeSegmentQuery.from_shape,
    )
    functions = tuple(
        getattr(
            getattr(method, "__func__", method),
            "__wrapped__",
            getattr(method, "__func__", method),
        )
        for method in methods
    )
    return (
        *functions,
        *(getattr(function, "__code__", None) for function in functions),
    )


_FROZEN_ANCHOR_INTERFACES = _frozen_anchor_interfaces()


def _frozen_anchors_standard():
    return all(
        current is original
        for current, original in zip(
            _frozen_anchor_interfaces(), _FROZEN_ANCHOR_INTERFACES, strict=True
        )
    )
