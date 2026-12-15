"""Opt-in, context-local recorder for structured prediction evidence."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from simopus.schema import (
    PREDICTION_QUERY_RESOLUTIONS,
    PREDICTION_QUERY_ROLES,
    PREDICTION_RESULT_SOURCES,
    SchemaValidationError,
)
from simopus.sdk.estimator.results.performance_result import PerformanceResult

_RECORDER: ContextVar[PredictionEvidenceRecorder | None] = ContextVar(
    "simopus_prediction_evidence_recorder",
    default=None,
)
_NODE_ID: ContextVar[str | None] = ContextVar(
    "simopus_prediction_evidence_node_id",
    default=None,
)
_PHASE: ContextVar[str | None] = ContextVar(
    "simopus_prediction_evidence_phase",
    default=None,
)
_STEP: ContextVar[int | None] = ContextVar(
    "simopus_prediction_evidence_step",
    default=None,
)


@dataclass(slots=True)
class PredictionEvidenceRecorder:
    nodes: list[dict[str, Any]] = field(default_factory=list)
    record_steps: frozenset[int] | None = None
    runtime_by_step: dict[int | None, dict[str, Any]] = field(default_factory=dict)
    phase_result: PerformanceResult = field(
        default_factory=lambda: PerformanceResult(0.0, source="silicon")
    )
    dropped_queries: int = 0
    _queries: dict[tuple[str, int | None, str], list[dict[str, Any]]] = field(
        default_factory=dict
    )

    def add_query(self, query: dict[str, Any]) -> None:
        node_id = _NODE_ID.get()
        phase = _PHASE.get()
        if node_id is None or phase is None:
            self.dropped_queries += 1
            return
        step = _STEP.get()
        if (
            self.record_steps is not None
            and step is not None
            and step not in self.record_steps
        ):
            return
        self._queries.setdefault((phase, step, node_id), []).append(query)

    def add_node(
        self,
        *,
        node_id: str,
        phase: str,
        op: str,
        shape: Mapping[str, Any],
        layer_group: str,
        repeat: int,
        count: int,
        result: PerformanceResult,
        status: str,
    ) -> None:
        step = _STEP.get()
        if (
            self.record_steps is not None
            and step is not None
            and step not in self.record_steps
        ):
            return
        queries = tuple(self._queries.pop((phase, step, node_id), []))
        self.nodes.append(
            {
                "node_id": node_id,
                "phase": phase,
                "step": step,
                "op": op,
                "shape": dict(shape),
                "layer_group": layer_group,
                "repeat": repeat,
                "count": count,
                "latency_ms": float(result),
                "energy_mj": result.energy_mj,
                "source": result.source,
                "status": status,
                "queries": list(queries),
            }
        )

    def add_runtime(self, runtime: Mapping[str, Any]) -> None:
        step = _STEP.get()
        if self.record_steps is None or step is None or step in self.record_steps:
            self.runtime_by_step.setdefault(step, dict(runtime))

    def add_phase_result(self, result: PerformanceResult) -> None:
        self.phase_result += result


@contextmanager
def capture_prediction_evidence(
    *, record_steps: frozenset[int] | None = None
) -> Iterator[PredictionEvidenceRecorder]:
    """Capture evidence in this context; an inner capture shadows its outer capture."""
    recorder = PredictionEvidenceRecorder(record_steps=record_steps)
    token = _RECORDER.set(recorder)
    try:
        yield recorder
    finally:
        _RECORDER.reset(token)


def evidence_active() -> bool:
    """Return whether structured evidence is active in the current context."""
    return _RECORDER.get() is not None


def linear_axis(
    name: str,
    requested: int | float,
    lower: int | float,
    upper: int | float,
    weight: float,
) -> dict[str, object]:
    """Describe one axis of a linear lookup.

    ``linear_clamped`` interpolates between ``lower`` and ``upper``, or answers from the
    one point ``lower == upper`` when the request lies outside the measured range;
    ``linear_extrapolated`` continues the end slope. ``requested``, ``lower`` and
    ``upper`` say whether the lookup left the range.
    """
    if requested == lower == upper:
        method = "exact"
    elif lower == upper:
        method = "linear_clamped"
    elif requested < min(lower, upper) or requested > max(lower, upper):
        method = "linear_extrapolated"
    else:
        method = "linear_clamped"
    return {
        "name": name,
        "method": method,
        "requested": requested,
        "lower": lower,
        "upper": upper,
        "weight": weight,
    }


def linear_resolution(axes: Sequence[Mapping[str, Any]]) -> str:
    """Return the query resolution implied by a set of lookup axes.

    A linear axis whose requested coordinate lies outside its bracket makes the query
    extrapolated, whether one measured point answered or the end slope was continued.
    A ``nearest`` axis selects the measured configuration and has no part in the range.
    """
    if not axes:
        return "exact"
    for axis in axes:
        if axis["method"] in ("linear_clamped", "linear_extrapolated"):
            low, high = sorted((axis["lower"], axis["upper"]))
            if not low <= axis["requested"] <= high:
                return "extrapolated"
    if all(axis.get("method") in ("exact", "nearest") for axis in axes):
        return "exact"
    return "interpolated"


@contextmanager
def prediction_step(step: int | None) -> Iterator[None]:
    token = _STEP.set(step)
    try:
        yield
    finally:
        _STEP.reset(token)


@contextmanager
def prediction_node(node_id: str, phase: str) -> Iterator[None]:
    node_token = _NODE_ID.set(node_id)
    phase_token = _PHASE.set(phase)
    try:
        yield
    finally:
        _PHASE.reset(phase_token)
        _NODE_ID.reset(node_token)


def record_node(
    *,
    node_id: str,
    phase: str,
    op: str,
    shape: Mapping[str, Any],
    layer_group: str,
    repeat: int,
    count: int,
    result: PerformanceResult,
    status: str,
) -> None:
    recorder = _RECORDER.get()
    if recorder is not None:
        recorder.add_node(
            node_id=node_id,
            phase=phase,
            op=op,
            shape=shape,
            layer_group=layer_group,
            repeat=repeat,
            count=count,
            result=result,
            status=status,
        )


def record_runtime(runtime: Mapping[str, Any]) -> None:
    recorder = _RECORDER.get()
    if recorder is not None:
        recorder.add_runtime(runtime)


def record_phase_result(result: PerformanceResult) -> None:
    recorder = _RECORDER.get()
    if recorder is not None:
        recorder.add_phase_result(result)


def record_query(
    *,
    query_id: str,
    component: str,
    role: str = "leaf",
    requested_key: Mapping[str, Any],
    resolved_key: Mapping[str, Any],
    source: str,
    resolution: str,
    latency_ms: float,
    kernel_source: str | None = None,
    exec_mode: str | None = None,
    axes: Sequence[Mapping[str, Any]] = (),
    substitutions: Sequence[Mapping[str, Any]] = (),
    miss_detail: str | None = None,
    row_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Record one lookup when capture is active; otherwise do nothing."""
    recorder = _RECORDER.get()
    if recorder is None:
        return
    if source not in PREDICTION_RESULT_SOURCES:
        raise SchemaValidationError(
            f"prediction evidence source must be one of "
            f"{sorted(PREDICTION_RESULT_SOURCES)}, got {source!r}"
        )
    if resolution not in PREDICTION_QUERY_RESOLUTIONS:
        raise SchemaValidationError(
            f"prediction evidence resolution must be one of "
            f"{sorted(PREDICTION_QUERY_RESOLUTIONS)}, got {resolution!r}"
        )
    if role not in PREDICTION_QUERY_ROLES:
        raise SchemaValidationError(
            f"prediction evidence role must be one of "
            f"{sorted(PREDICTION_QUERY_ROLES)}, got {role!r}"
        )
    recorder.add_query(
        {
            "query_id": query_id,
            "component": component,
            "role": role,
            "requested_key": dict(requested_key),
            "resolved_key": dict(resolved_key),
            "kernel_source": kernel_source,
            "exec_mode": exec_mode,
            "source": source,
            "resolution": resolution,
            "latency_ms": float(latency_ms),
            "axes": [dict(axis) for axis in axes],
            "substitutions": [dict(substitution) for substitution in substitutions],
            "miss_detail": miss_detail,
            "row_metadata": dict(row_metadata or {}),
        }
    )
