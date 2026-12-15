"""Versioned prediction evidence produced by real UMD PerfDB queries."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from simopus.schema import (
    PREDICTION_RESULT_SCHEMA_VERSION,
    PREDICTION_QUERY_RESOLUTIONS,
    PREDICTION_QUERY_ROLES,
    PREDICTION_RESULT_SOURCES,
    SchemaValidationError,
    require_exact_fields,
    require_schema_version,
    require_string,
)
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.results.performance_result import PerformanceResult

RESULT_SOURCES = PREDICTION_RESULT_SOURCES
QUERY_SOURCES = RESULT_SOURCES
RESOLUTION_KINDS = PREDICTION_QUERY_RESOLUTIONS
AXIS_METHODS = frozenset({"exact", "linear_clamped", "linear_extrapolated", "nearest"})
NODE_STATUSES = frozenset({"resolved", "skipped"})
NODE_PHASES = frozenset({"prefill", "decode"})
QUERY_ROLES = PREDICTION_QUERY_ROLES
OPERATIONS = frozenset({"prefill", "decode_forward", "decode_sequence"})
SAMPLING_POLICIES = frozenset({"single", "first_last", "all"})


@dataclass(frozen=True, slots=True)
class InterpolationAxis:
    name: str
    method: str
    requested: Any
    lower: Any
    upper: Any
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "method": self.method,
            "requested": self.requested,
            "lower": self.lower,
            "upper": self.upper,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InterpolationAxis":
        require_exact_fields(
            data,
            contract="prediction_result.axis",
            required={"name", "method", "requested", "lower", "upper", "weight"},
        )
        method = _require_enum(
            data["method"],
            AXIS_METHODS,
            contract="prediction_result.axis",
            field_name="method",
        )
        weight = _require_number(data["weight"], "prediction_result.axis.weight")
        for field_name in ("requested", "lower", "upper"):
            _require_json_value(
                data[field_name],
                f"prediction_result.axis.{field_name}",
            )
        return cls(
            name=require_string(
                data["name"],
                contract="prediction_result.axis",
                field_name="name",
            ),
            method=method,
            requested=data["requested"],
            lower=data["lower"],
            upper=data["upper"],
            weight=weight,
        )


@dataclass(frozen=True, slots=True)
class SubstitutionEvidence:
    field: str
    requested: Any
    used: Any
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "requested": self.requested,
            "used": self.used,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SubstitutionEvidence":
        require_exact_fields(
            data,
            contract="prediction_result.substitution",
            required={"field", "requested", "used", "reason"},
        )
        _require_json_value(
            data["requested"], "prediction_result.substitution.requested"
        )
        _require_json_value(data["used"], "prediction_result.substitution.used")
        return cls(
            field=require_string(
                data["field"],
                contract="prediction_result.substitution",
                field_name="field",
            ),
            requested=data["requested"],
            used=data["used"],
            reason=require_string(
                data["reason"],
                contract="prediction_result.substitution",
                field_name="reason",
            ),
        )


@dataclass(frozen=True, slots=True)
class QueryEvidence:
    query_id: str
    component: str
    role: str
    requested_key: Mapping[str, Any]
    resolved_key: Mapping[str, Any]
    kernel_source: str | None
    exec_mode: str | None
    source: str
    resolution: str
    latency_ms: float
    axes: tuple[InterpolationAxis, ...] = ()
    substitutions: tuple[SubstitutionEvidence, ...] = ()
    miss_detail: str | None = None
    row_metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "component": self.component,
            "role": self.role,
            "requested_key": dict(self.requested_key),
            "resolved_key": dict(self.resolved_key),
            "kernel_source": self.kernel_source,
            "exec_mode": self.exec_mode,
            "source": self.source,
            "resolution": self.resolution,
            "latency_ms": self.latency_ms,
            "axes": [axis.to_dict() for axis in self.axes],
            "substitutions": [
                substitution.to_dict() for substitution in self.substitutions
            ],
            "miss_detail": self.miss_detail,
            "row_metadata": dict(self.row_metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QueryEvidence":
        require_exact_fields(
            data,
            contract="prediction_result.query",
            required={
                "query_id",
                "component",
                "role",
                "requested_key",
                "resolved_key",
                "kernel_source",
                "exec_mode",
                "source",
                "resolution",
                "latency_ms",
                "axes",
                "substitutions",
                "miss_detail",
                "row_metadata",
            },
        )
        requested = _require_mapping(
            data["requested_key"], "prediction_result.query.requested_key"
        )
        resolved = _require_mapping(
            data["resolved_key"], "prediction_result.query.resolved_key"
        )
        row_metadata = _require_mapping(
            data["row_metadata"], "prediction_result.query.row_metadata"
        )
        _require_json_value(requested, "prediction_result.query.requested_key")
        _require_json_value(resolved, "prediction_result.query.resolved_key")
        _require_json_value(row_metadata, "prediction_result.query.row_metadata")
        axes = _require_list(data["axes"], "prediction_result.query.axes")
        substitutions = _require_list(
            data["substitutions"], "prediction_result.query.substitutions"
        )
        latency = _require_number(
            data["latency_ms"], "prediction_result.query.latency_ms"
        )
        return cls(
            query_id=require_string(
                data["query_id"],
                contract="prediction_result.query",
                field_name="query_id",
            ),
            component=require_string(
                data["component"],
                contract="prediction_result.query",
                field_name="component",
            ),
            role=_require_enum(
                data["role"],
                QUERY_ROLES,
                contract="prediction_result.query",
                field_name="role",
            ),
            requested_key=dict(requested),
            resolved_key=dict(resolved),
            kernel_source=_optional_string(
                data["kernel_source"], "prediction_result.query.kernel_source"
            ),
            exec_mode=_optional_string(
                data["exec_mode"], "prediction_result.query.exec_mode"
            ),
            source=_require_enum(
                data["source"],
                QUERY_SOURCES,
                contract="prediction_result.query",
                field_name="source",
            ),
            resolution=_require_enum(
                data["resolution"],
                RESOLUTION_KINDS,
                contract="prediction_result.query",
                field_name="resolution",
            ),
            latency_ms=latency,
            axes=tuple(
                InterpolationAxis.from_dict(_require_mapping(axis, "axis"))
                for axis in axes
            ),
            substitutions=tuple(
                SubstitutionEvidence.from_dict(
                    _require_mapping(substitution, "substitution")
                )
                for substitution in substitutions
            ),
            miss_detail=_optional_string(
                data["miss_detail"],
                "prediction_result.query.miss_detail",
                allow_empty=True,
            ),
            row_metadata=dict(row_metadata),
        )


@dataclass(frozen=True, slots=True)
class NodeEvidence:
    node_id: str
    phase: str
    step: int | None
    op: str
    shape: Mapping[str, Any]
    layer_group: str
    repeat: int
    count: int
    latency_ms: float
    energy_mj: float
    source: str
    status: str
    queries: tuple[QueryEvidence, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "phase": self.phase,
            "step": self.step,
            "op": self.op,
            "shape": dict(self.shape),
            "layer_group": self.layer_group,
            "repeat": self.repeat,
            "count": self.count,
            "latency_ms": self.latency_ms,
            "energy_mj": self.energy_mj,
            "source": self.source,
            "status": self.status,
            "queries": [query.to_dict() for query in self.queries],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NodeEvidence":
        require_exact_fields(
            data,
            contract="prediction_result.node",
            required={
                "node_id",
                "phase",
                "step",
                "op",
                "shape",
                "layer_group",
                "repeat",
                "count",
                "latency_ms",
                "energy_mj",
                "source",
                "status",
                "queries",
            },
        )
        phase = _require_enum(
            data["phase"],
            NODE_PHASES,
            contract="prediction_result.node",
            field_name="phase",
        )
        step = data["step"]
        if step is not None and (
            not isinstance(step, int) or isinstance(step, bool) or step < 0
        ):
            raise SchemaValidationError(
                "prediction_result.node.step must be null or a non-negative integer"
            )
        queries = _require_list(data["queries"], "prediction_result.node.queries")
        shape = _require_mapping(data["shape"], "prediction_result.node.shape")
        _require_json_value(shape, "prediction_result.node.shape")
        return cls(
            node_id=require_string(
                data["node_id"],
                contract="prediction_result.node",
                field_name="node_id",
            ),
            phase=phase,
            step=step,
            op=require_string(
                data["op"],
                contract="prediction_result.node",
                field_name="op",
            ),
            shape=dict(shape),
            layer_group=require_string(
                data["layer_group"],
                contract="prediction_result.node",
                field_name="layer_group",
            ),
            repeat=_require_int(
                data["repeat"], "prediction_result.node.repeat", minimum=0
            ),
            count=_require_int(
                data["count"], "prediction_result.node.count", minimum=1
            ),
            latency_ms=_require_number(
                data["latency_ms"], "prediction_result.node.latency_ms"
            ),
            energy_mj=_require_number(
                data["energy_mj"], "prediction_result.node.energy_mj"
            ),
            source=_require_enum(
                data["source"],
                RESULT_SOURCES,
                contract="prediction_result.node",
                field_name="source",
            ),
            status=_require_enum(
                data["status"],
                NODE_STATUSES,
                contract="prediction_result.node",
                field_name="status",
            ),
            queries=tuple(
                QueryEvidence.from_dict(_require_mapping(query, "query"))
                for query in queries
            ),
        )


@dataclass(frozen=True, slots=True)
class DatabaseProvenance:
    """The PerfDB data a prediction read, as recorded in the result document.

    ``run_ids`` are the runs the prediction read, the one that ended first first.
    ``backend`` and ``version`` are the framework and the framework release of their
    stack.
    """

    system: str
    profile: str
    backend: str | None
    version: str | None
    database_mode: str
    run_ids: tuple[int, ...]

    @classmethod
    def from_database(cls, database: PerfDB) -> "DatabaseProvenance":
        return cls(
            system=database.system,
            profile=database.profile.value,
            backend=database.stack["framework"],
            version=database.framework_version,
            database_mode=database.default_mode.value,
            run_ids=tuple(database.run_ids),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "profile": self.profile,
            "backend": self.backend,
            "version": self.version,
            "database_mode": self.database_mode,
            "run_ids": list(self.run_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DatabaseProvenance":
        require_exact_fields(
            data,
            contract="prediction_result.database",
            required={
                "system",
                "profile",
                "backend",
                "version",
                "database_mode",
                "run_ids",
            },
        )
        return cls(
            system=require_string(
                data["system"],
                contract="prediction_result.database",
                field_name="system",
            ),
            profile=require_string(
                data["profile"],
                contract="prediction_result.database",
                field_name="profile",
            ),
            backend=_optional_string(
                data["backend"], "prediction_result.database.backend"
            ),
            version=_optional_string(
                data["version"], "prediction_result.database.version"
            ),
            database_mode=require_string(
                data["database_mode"],
                contract="prediction_result.database",
                field_name="database_mode",
            ),
            run_ids=tuple(
                _require_int(run_id, "prediction_result.database.run_ids", minimum=1)
                for run_id in _require_list(
                    data["run_ids"], "prediction_result.database.run_ids"
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class CalibrationProvenance:
    """Portable calibration inputs capable of affecting this prediction."""

    values: Mapping[str, int | float]

    @classmethod
    def from_values(cls, values: Mapping[str, int | float]) -> "CalibrationProvenance":
        portable = {key: values[key] for key in sorted(values)}
        return cls(
            values=portable,
        )

    def __post_init__(self) -> None:
        if not self.values:
            raise SchemaValidationError(
                "prediction_result.calibration.values must not be empty"
            )
        for key, value in self.values.items():
            require_string(
                key,
                contract="prediction_result.calibration.values",
                field_name="key",
            )
            _require_number(value, f"prediction_result.calibration.values.{key}")

    def to_dict(self) -> dict[str, Any]:
        return {"values": dict(self.values)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationProvenance":
        require_exact_fields(
            data,
            contract="prediction_result.calibration",
            required={"values"},
        )
        values = _require_mapping(
            data["values"], "prediction_result.calibration.values"
        )
        return cls(
            values=dict(values),
        )


@dataclass(frozen=True, slots=True)
class SamplingInfo:
    policy: str
    total_steps: int
    recorded_steps: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.policy not in SAMPLING_POLICIES:
            raise SchemaValidationError(
                "prediction_result.sampling.policy must be one of "
                f"{sorted(SAMPLING_POLICIES)}, got {self.policy!r}"
            )
        if (
            not isinstance(self.total_steps, int)
            or isinstance(self.total_steps, bool)
            or self.total_steps < 0
        ):
            raise SchemaValidationError(
                "prediction_result.sampling.total_steps must be non-negative"
            )
        if tuple(sorted(set(self.recorded_steps))) != self.recorded_steps:
            raise SchemaValidationError(
                "prediction_result.sampling.recorded_steps must be unique and sorted"
            )
        if any(step < 0 or step >= self.total_steps for step in self.recorded_steps):
            raise SchemaValidationError(
                "prediction_result.sampling.recorded_steps must be within total_steps"
            )
        if self.policy == "single" and (
            self.total_steps != 1 or self.recorded_steps != (0,)
        ):
            raise SchemaValidationError(
                "prediction_result single sampling must record exactly step 0"
            )
        if self.policy == "all" and self.recorded_steps != tuple(
            range(self.total_steps)
        ):
            raise SchemaValidationError(
                "prediction_result all sampling must record every step"
            )
        if self.policy == "first_last":
            expected = (
                ()
                if self.total_steps == 0
                else (0,)
                if self.total_steps == 1
                else (0, self.total_steps - 1)
            )
            if self.recorded_steps != expected:
                raise SchemaValidationError(
                    "prediction_result first_last sampling must record exactly "
                    "the first and last steps"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "total_steps": self.total_steps,
            "recorded_steps": list(self.recorded_steps),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SamplingInfo":
        require_exact_fields(
            data,
            contract="prediction_result.sampling",
            required={"policy", "total_steps", "recorded_steps"},
        )
        steps = _require_list(
            data["recorded_steps"], "prediction_result.sampling.recorded_steps"
        )
        recorded = tuple(
            _require_int(step, "prediction_result.sampling.recorded_step", minimum=0)
            for step in steps
        )
        return cls(
            policy=_require_enum(
                data["policy"],
                SAMPLING_POLICIES,
                contract="prediction_result.sampling",
                field_name="policy",
            ),
            total_steps=_require_int(
                data["total_steps"],
                "prediction_result.sampling.total_steps",
                minimum=0,
            ),
            recorded_steps=recorded,
        )


@dataclass(frozen=True, slots=True)
class PredictionResult:
    operation: str
    model: str
    architecture: str
    family: str
    backend: str
    runtime_input: Mapping[str, Any]
    runtime_resolved: Mapping[str, Any]
    database: DatabaseProvenance
    latency_ms: float
    energy_mj: float
    source: str
    composition: Mapping[str, Any]
    nodes: tuple[NodeEvidence, ...]
    sampling: SamplingInfo
    calibration: CalibrationProvenance | None = None

    def __post_init__(self) -> None:
        _require_json_value(self.runtime_input, "prediction_result.runtime_input")
        _require_json_value(self.runtime_resolved, "prediction_result.runtime_resolved")
        _require_number(self.latency_ms, "prediction_result.latency_ms")
        _require_number(self.energy_mj, "prediction_result.energy_mj")
        if self.operation not in OPERATIONS:
            raise SchemaValidationError(
                f"prediction_result.operation is invalid: {self.operation!r}"
            )
        if self.source not in RESULT_SOURCES:
            raise SchemaValidationError(
                f"prediction_result.source is invalid: {self.source!r}"
            )
        identities: set[tuple[str, int | None, str]] = set()
        recorded_steps = set(self.sampling.recorded_steps)
        expected_phase = "prefill" if self.operation == "prefill" else "decode"
        for node in self.nodes:
            identity = (node.phase, node.step, node.node_id)
            if identity in identities:
                raise SchemaValidationError(
                    f"duplicate prediction_result node identity {identity!r}"
                )
            identities.add(identity)
            if node.phase != expected_phase:
                raise SchemaValidationError(
                    f"prediction_result {self.operation} cannot contain "
                    f"{node.phase} node {node.node_id!r}"
                )
            if node.step is None or node.step not in recorded_steps:
                raise SchemaValidationError(
                    "prediction_result node step must be listed in sampling.recorded_steps"
                )
        _validate_annotated_composition(self.composition)
        if self.composition["latency_ms"] != self.latency_ms:
            raise SchemaValidationError(
                "prediction_result composition latency must equal authoritative latency"
            )
        if self.composition["energy_mj"] != self.energy_mj:
            raise SchemaValidationError(
                "prediction_result composition energy must equal authoritative energy"
            )
        if self.composition["source"] != self.source:
            raise SchemaValidationError(
                "prediction_result composition source must equal authoritative source"
            )
        if self.operation == "decode_sequence":
            sampled_steps = tuple(
                int(item["step"]) for item in self.composition["sampled_steps"]
            )
            if sampled_steps != self.sampling.recorded_steps:
                raise SchemaValidationError(
                    "decode_sequence composition steps must match sampling.recorded_steps"
                )
            sampled_entries = self.composition["sampled_steps"]
            for entry in sampled_entries:
                step = int(entry["step"])
                step_nodes = {
                    node.node_id: node for node in self.nodes if node.step == step
                }
                references = _evaluate_annotated_composition(
                    _require_mapping(entry["composition"], "sampled composition"),
                    step_nodes,
                )[1]
                if set(references) != set(step_nodes):
                    raise SchemaValidationError(
                        f"decode step {step} composition node references do not "
                        "match NodeEvidence"
                    )
                _require_repeat_multiplicities(references, step_nodes)
        else:
            node_map = {node.node_id: node for node in self.nodes}
            composed, references = _evaluate_annotated_composition(
                self.composition,
                node_map,
                calibration_overlay=self.calibration is not None,
            )
            if set(references) != set(node_map):
                raise SchemaValidationError(
                    "prediction_result composition node references do not match "
                    "NodeEvidence"
                )
            _require_repeat_multiplicities(references, node_map)
            _require_result_equal(
                self.composition,
                composed,
                "prediction_result.composition",
            )
        if self.calibration is not None and self.source not in {
            "empirical",
            "mixed",
        }:
            raise SchemaValidationError(
                "calibrated prediction_result source must be empirical or mixed"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PREDICTION_RESULT_SCHEMA_VERSION,
            "operation": self.operation,
            "model": self.model,
            "architecture": self.architecture,
            "family": self.family,
            "backend": self.backend,
            "runtime_input": dict(self.runtime_input),
            "runtime_resolved": dict(self.runtime_resolved),
            "database": self.database.to_dict(),
            "latency_ms": self.latency_ms,
            "energy_mj": self.energy_mj,
            "source": self.source,
            "composition": dict(self.composition),
            "nodes": [node.to_dict() for node in self.nodes],
            "sampling": self.sampling.to_dict(),
            "calibration": (
                None if self.calibration is None else self.calibration.to_dict()
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PredictionResult":
        require_schema_version(
            data,
            contract="prediction_result",
            expected=PREDICTION_RESULT_SCHEMA_VERSION,
        )
        required = {
            "schema_version",
            "operation",
            "model",
            "architecture",
            "family",
            "backend",
            "runtime_input",
            "runtime_resolved",
            "database",
            "latency_ms",
            "energy_mj",
            "source",
            "composition",
            "nodes",
            "sampling",
            "calibration",
        }
        require_exact_fields(
            data,
            contract="prediction_result",
            required=required,
        )
        nodes = _require_list(data["nodes"], "prediction_result.nodes")
        runtime_input = _require_mapping(
            data["runtime_input"], "prediction_result.runtime_input"
        )
        runtime_resolved = _require_mapping(
            data["runtime_resolved"], "prediction_result.runtime_resolved"
        )
        _require_json_value(runtime_input, "prediction_result.runtime_input")
        _require_json_value(runtime_resolved, "prediction_result.runtime_resolved")
        return cls(
            operation=_require_enum(
                data["operation"],
                OPERATIONS,
                contract="prediction_result",
                field_name="operation",
            ),
            model=require_string(
                data["model"], contract="prediction_result", field_name="model"
            ),
            architecture=require_string(
                data["architecture"],
                contract="prediction_result",
                field_name="architecture",
            ),
            family=require_string(
                data["family"],
                contract="prediction_result",
                field_name="family",
            ),
            backend=require_string(
                data["backend"],
                contract="prediction_result",
                field_name="backend",
            ),
            runtime_input=dict(runtime_input),
            runtime_resolved=dict(runtime_resolved),
            database=DatabaseProvenance.from_dict(
                _require_mapping(data["database"], "prediction_result.database")
            ),
            latency_ms=_require_number(
                data["latency_ms"], "prediction_result.latency_ms"
            ),
            energy_mj=_require_number(data["energy_mj"], "prediction_result.energy_mj"),
            source=_require_enum(
                data["source"],
                RESULT_SOURCES,
                contract="prediction_result",
                field_name="source",
            ),
            composition=dict(
                _require_mapping(data["composition"], "prediction_result.composition")
            ),
            nodes=tuple(
                NodeEvidence.from_dict(_require_mapping(node, "node")) for node in nodes
            ),
            sampling=SamplingInfo.from_dict(
                _require_mapping(data["sampling"], "prediction_result.sampling")
            ),
            calibration=(
                None
                if data["calibration"] is None
                else CalibrationProvenance.from_dict(
                    _require_mapping(
                        data["calibration"], "prediction_result.calibration"
                    )
                )
            ),
        )


def write_prediction_result(result: PredictionResult, path: str | Path) -> Path:
    output = Path(path)
    payload = result.to_dict()
    PredictionResult.from_dict(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output


def read_prediction_result(path: str | Path) -> PredictionResult:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(
            f"{source}: prediction_result payload must be a mapping"
        )
    return PredictionResult.from_dict(payload)


def annotate_composition(
    composition: Mapping[str, Any],
    nodes: Sequence[NodeEvidence],
) -> tuple[dict[str, Any], PerformanceResult]:
    """Attach latency/source to a resolved composition without querying again."""
    node_results = {
        node.node_id: PerformanceResult(
            node.latency_ms,
            energy_mj=node.energy_mj,
            source=node.source,
        )
        for node in nodes
    }

    def walk(tree: Mapping[str, Any]) -> tuple[dict[str, Any], PerformanceResult]:
        kind = tree.get("kind")
        annotated = dict(tree)
        if kind == "node":
            result = node_results[str(tree["id"])]
        elif kind == "const":
            result = PerformanceResult(float(tree["latency_ms"]), source="silicon")
        elif kind in {"sum", "max"}:
            child_pairs = [
                walk(_require_mapping(child, "composition child"))
                for child in _require_list(tree["children"], "composition children")
            ]
            annotated["children"] = [pair[0] for pair in child_pairs]
            if kind == "sum":
                result = PerformanceResult(0.0, source="silicon")
                for _, child_result in child_pairs:
                    result += child_result
            else:
                winner = max(
                    range(len(child_pairs)),
                    key=lambda index: float(child_pairs[index][1]),
                )
                annotated["winner"] = winner
                result = child_pairs[winner][1]
        elif kind == "repeat":
            child, child_result = walk(
                _require_mapping(tree["child"], "composition repeat child")
            )
            annotated["child"] = child
            result = PerformanceResult(0.0, source="silicon")
            for _ in range(int(tree["count"])):
                result += child_result
        elif kind == "scale":
            child, child_result = walk(
                _require_mapping(tree["child"], "composition scale child")
            )
            annotated["child"] = child
            result = child_result * float(tree["factor"])
        elif kind == "select":
            chosen, result = walk(
                _require_mapping(tree["chosen"], "composition selected child")
            )
            annotated["chosen"] = chosen
        else:
            raise SchemaValidationError(f"unknown resolved composition kind {kind!r}")
        annotated["latency_ms"] = float(result)
        annotated["energy_mj"] = result.energy_mj
        annotated["source"] = result.source
        return annotated, result

    return walk(composition)


def _validate_annotated_composition(tree: Mapping[str, Any]) -> None:
    kind = tree.get("kind")
    common = {"kind", "latency_ms", "energy_mj", "source"}
    if kind == "node":
        required = common | {"id"}
        children: Sequence[Mapping[str, Any]] = ()
    elif kind == "const":
        required = common
        children = ()
    elif kind in {"sum", "max"}:
        required = common | {"children"}
        if kind == "max":
            required.add("winner")
        raw_children = _require_list(
            tree.get("children"), "prediction_result.composition.children"
        )
        children = tuple(
            _require_mapping(child, "prediction_result.composition.child")
            for child in raw_children
        )
        if kind == "max":
            winner = _require_int(
                tree.get("winner"),
                "prediction_result.composition.winner",
                minimum=0,
            )
            if winner >= len(children):
                raise SchemaValidationError(
                    "prediction_result.composition.winner is out of range"
                )
    elif kind == "repeat":
        required = common | {"layer_group", "count", "child"}
        children = (
            _require_mapping(tree.get("child"), "prediction_result.composition.child"),
        )
        _require_int(
            tree.get("count"),
            "prediction_result.composition.count",
            minimum=0,
        )
    elif kind == "scale":
        required = common | {"factor", "child"}
        children = (
            _require_mapping(tree.get("child"), "prediction_result.composition.child"),
        )
        _require_number(tree.get("factor"), "prediction_result.composition.factor")
    elif kind == "select":
        required = common | {"condition", "chosen"}
        children = (
            _require_mapping(
                tree.get("chosen"), "prediction_result.composition.chosen"
            ),
        )
        if not isinstance(tree.get("condition"), bool):
            raise SchemaValidationError(
                "prediction_result.composition.condition must be boolean"
            )
    elif kind == "decode_sequence":
        required = common | {"sampled_steps"}
        children = ()
        sampled = _require_list(
            tree.get("sampled_steps"),
            "prediction_result.composition.sampled_steps",
        )
        for entry in sampled:
            item = _require_mapping(entry, "prediction_result.composition.sampled_step")
            require_exact_fields(
                item,
                contract="prediction_result.composition.sampled_step",
                required={"step", "composition"},
            )
            _require_int(
                item["step"],
                "prediction_result.composition.sampled_step.step",
                minimum=0,
            )
            _validate_annotated_composition(
                _require_mapping(
                    item["composition"],
                    "prediction_result.composition.sampled_step.composition",
                )
            )
    else:
        raise SchemaValidationError(
            f"prediction_result.composition.kind is invalid: {kind!r}"
        )

    require_exact_fields(
        tree,
        contract=f"prediction_result.composition.{kind}",
        required=required,
    )
    _require_number(tree.get("latency_ms"), "prediction_result.composition.latency_ms")
    _require_number(tree.get("energy_mj"), "prediction_result.composition.energy_mj")
    _require_enum(
        tree.get("source"),
        RESULT_SOURCES,
        contract="prediction_result.composition",
        field_name="source",
    )
    for child in children:
        _validate_annotated_composition(child)


def _evaluate_annotated_composition(
    tree: Mapping[str, Any],
    nodes: Mapping[str, NodeEvidence],
    *,
    calibration_overlay: bool = False,
    repeat_multiplier: int = 1,
) -> tuple[PerformanceResult, dict[str, int]]:
    """Recompute an annotated tree and bind every node leaf to NodeEvidence."""
    kind = tree["kind"]
    references: dict[str, int] = {}
    if kind == "node":
        node_id = str(tree["id"])
        try:
            node = nodes[node_id]
        except KeyError as exc:
            raise SchemaValidationError(
                f"prediction_result composition references unknown node {node_id!r}"
            ) from exc
        references[node_id] = repeat_multiplier
        expected = PerformanceResult(
            node.latency_ms,
            energy_mj=node.energy_mj,
            source=node.source,
        )
    elif kind == "const":
        expected = PerformanceResult(float(tree["latency_ms"]), source="silicon")
    elif kind in {"sum", "max"}:
        children = [
            _evaluate_annotated_composition(
                _require_mapping(child, "prediction_result.composition.child"),
                nodes,
                repeat_multiplier=repeat_multiplier,
            )
            for child in tree["children"]
        ]
        for _, child_references in children:
            for node_id, multiplicity in child_references.items():
                references[node_id] = references.get(node_id, 0) + multiplicity
        if kind == "sum":
            expected = PerformanceResult(0.0, source="silicon")
            for child_result, _ in children:
                expected += child_result
        else:
            if not children:
                raise SchemaValidationError(
                    "prediction_result.composition.max must have children"
                )
            winner = max(
                range(len(children)),
                key=lambda index: float(children[index][0]),
            )
            if tree["winner"] != winner:
                raise SchemaValidationError(
                    "prediction_result.composition.max winner is inconsistent"
                )
            expected = children[winner][0]
    elif kind == "repeat":
        child, references = _evaluate_annotated_composition(
            _require_mapping(tree["child"], "prediction_result.composition.child"),
            nodes,
            repeat_multiplier=repeat_multiplier * int(tree["count"]),
        )
        expected = PerformanceResult(0.0, source="silicon")
        for _ in range(int(tree["count"])):
            expected += child
    elif kind == "scale":
        child, references = _evaluate_annotated_composition(
            _require_mapping(tree["child"], "prediction_result.composition.child"),
            nodes,
            repeat_multiplier=repeat_multiplier,
        )
        expected = child * float(tree["factor"])
    elif kind == "select":
        expected, references = _evaluate_annotated_composition(
            _require_mapping(tree["chosen"], "prediction_result.composition.chosen"),
            nodes,
            repeat_multiplier=repeat_multiplier,
        )
    else:
        raise SchemaValidationError(
            f"cannot arithmetically evaluate composition kind {kind!r}"
        )
    if calibration_overlay:
        expected = PerformanceResult(
            float(expected),
            energy_mj=expected.energy_mj,
            source=("empirical" if expected.source == "empirical" else "mixed"),
        )
    _require_result_equal(tree, expected, f"prediction_result.composition.{kind}")
    return expected, references


def _require_repeat_multiplicities(
    references: Mapping[str, int],
    nodes: Mapping[str, NodeEvidence],
) -> None:
    for node_id, multiplicity in references.items():
        if nodes[node_id].repeat != multiplicity:
            raise SchemaValidationError(
                f"prediction_result node {node_id!r} repeat {nodes[node_id].repeat} "
                f"does not match composition multiplicity {multiplicity}"
            )


def _require_result_equal(
    tree: Mapping[str, Any],
    expected: PerformanceResult,
    label: str,
) -> None:
    if float(tree["latency_ms"]) != float(expected):
        raise SchemaValidationError(f"{label} latency arithmetic is inconsistent")
    if float(tree["energy_mj"]) != expected.energy_mj:
        raise SchemaValidationError(f"{label} energy arithmetic is inconsistent")
    if tree["source"] != expected.source:
        raise SchemaValidationError(f"{label} source arithmetic is inconsistent")


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"{label} must be a mapping")
    return value


def _require_json_value(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            raise SchemaValidationError(f"{label} must not contain NaN or infinity")
        return
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise SchemaValidationError(f"{label} mapping keys must be strings")
            _require_json_value(child, f"{label}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _require_json_value(child, f"{label}[{index}]")
        return
    raise SchemaValidationError(
        f"{label} contains non-JSON value {type(value).__name__}"
    )


def _require_list(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise SchemaValidationError(f"{label} must be a list")
    return value


def _require_number(value: Any, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SchemaValidationError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise SchemaValidationError(f"{label} must be finite")
    return number


def _require_int(value: Any, label: str, *, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise SchemaValidationError(f"{label} must be an integer >= {minimum}")
    return value


def _optional_string(
    value: Any,
    label: str,
    *,
    allow_empty: bool = False,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or (not allow_empty and not value):
        raise SchemaValidationError(f"{label} must be a string or null")
    return value


def _require_enum(
    value: Any,
    choices: frozenset[str],
    *,
    contract: str,
    field_name: str,
) -> str:
    if not isinstance(value, str) or value not in choices:
        raise SchemaValidationError(
            f"{contract}.{field_name} must be one of {sorted(choices)}, got {value!r}"
        )
    return value
