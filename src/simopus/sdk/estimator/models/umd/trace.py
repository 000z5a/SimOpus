"""Resolved op trace export (UMD doc §5.3).

``resolve(UMD, runtime_point)`` produces the concrete, ordered structural op list for prefill
and decode: per op its stable node id, concrete shape, and layer-group multiplicity. Query
provenance, interpolation, and latency belong to ``PredictionResult`` rather than this
structural contract. It is diffable across runtime points (e.g. tp=1 vs tp=8).

The trace is derived from the op-graph (the single source of op set, shapes, and optional
latency composition), so DeepSeek's overlap and per-step terms are explained as well.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simopus.schema import (
    TRACE_SCHEMA_VERSION,
    SchemaValidationError,
    require_exact_fields,
    require_schema_version,
    require_string,
)
from simopus.sdk.estimator.models.umd.composition import resolve_composition
from simopus.sdk.estimator.models.umd.description import (
    ModelDescription,
    OpGraph,
    bind_runtime_point,
    build_model_description,
)
from simopus.sdk.estimator.models.umd.expr import evaluate, evaluate_shape


@dataclass(frozen=True, slots=True)
class TraceEntry:
    node_id: str
    phase: str  # "prefill" | "decode"
    layer_group: str  # "all" | "dense" | "moe" | ...
    repeat: int  # layer-group multiplicity
    op: str
    shape: Mapping[str, Any]
    count: int  # per-layer repetition of this node (e.g. TP allreduce pair)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "phase": self.phase,
            "layer_group": self.layer_group,
            "repeat": self.repeat,
            "op": self.op,
            "shape": dict(self.shape),
            "count": self.count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TraceEntry":
        require_exact_fields(
            data,
            contract="trace.entry",
            required={
                "node_id",
                "phase",
                "layer_group",
                "repeat",
                "op",
                "shape",
                "count",
            },
        )
        phase = data["phase"]
        if phase not in {"prefill", "decode"}:
            raise SchemaValidationError(
                f"trace.entry.phase must be 'prefill' or 'decode', got {phase!r}"
            )
        shape = data["shape"]
        if not isinstance(shape, Mapping):
            raise SchemaValidationError("trace.entry.shape must be a mapping")
        repeat = _require_nonnegative_int(data["repeat"], field_name="repeat")
        count = _require_nonnegative_int(
            data["count"], field_name="count", allow_zero=False
        )
        return cls(
            node_id=require_string(
                data["node_id"], contract="trace.entry", field_name="node_id"
            ),
            phase=phase,
            layer_group=require_string(
                data["layer_group"],
                contract="trace.entry",
                field_name="layer_group",
            ),
            repeat=repeat,
            op=require_string(data["op"], contract="trace.entry", field_name="op"),
            shape=dict(shape),
            count=count,
        )


@dataclass(frozen=True, slots=True)
class OpTrace:
    model: str
    architecture: str
    family: str
    backend: str
    runtime_input: Mapping[str, Any]
    runtime_resolved: Mapping[str, Any]
    prefill: tuple[TraceEntry, ...]
    decode: tuple[TraceEntry, ...]
    prefill_composition: Mapping[str, Any] | None = None
    decode_composition: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TRACE_SCHEMA_VERSION,
            "model": self.model,
            "architecture": self.architecture,
            "family": self.family,
            "backend": self.backend,
            "runtime_input": dict(self.runtime_input),
            "runtime_resolved": dict(self.runtime_resolved),
            "prefill": [entry.to_dict() for entry in self.prefill],
            "decode": [entry.to_dict() for entry in self.decode],
            "prefill_composition": self.prefill_composition,
            "decode_composition": self.decode_composition,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OpTrace":
        require_schema_version(
            data,
            contract="trace",
            expected=TRACE_SCHEMA_VERSION,
        )
        require_exact_fields(
            data,
            contract="trace",
            required={
                "schema_version",
                "model",
                "architecture",
                "family",
                "backend",
                "runtime_input",
                "runtime_resolved",
                "prefill",
                "decode",
                "prefill_composition",
                "decode_composition",
            },
        )
        runtime_input = _require_mapping(data["runtime_input"], "runtime_input")
        runtime_resolved = _require_mapping(
            data["runtime_resolved"], "runtime_resolved"
        )
        prefill = _require_entry_list(data["prefill"], phase="prefill")
        decode = _require_entry_list(data["decode"], phase="decode")
        for name in ("prefill_composition", "decode_composition"):
            value = data[name]
            if value is not None and not isinstance(value, Mapping):
                raise SchemaValidationError(f"trace.{name} must be a mapping or null")
        _validate_phase_contract(
            prefill,
            composition=data["prefill_composition"],
            phase="prefill",
        )
        _validate_phase_contract(
            decode,
            composition=data["decode_composition"],
            phase="decode",
        )
        return cls(
            model=require_string(data["model"], contract="trace", field_name="model"),
            architecture=require_string(
                data["architecture"], contract="trace", field_name="architecture"
            ),
            family=require_string(
                data["family"], contract="trace", field_name="family"
            ),
            backend=require_string(
                data["backend"], contract="trace", field_name="backend"
            ),
            runtime_input=dict(runtime_input),
            runtime_resolved=dict(runtime_resolved),
            prefill=prefill,
            decode=decode,
            prefill_composition=data["prefill_composition"],
            decode_composition=data["decode_composition"],
        )


def _require_nonnegative_int(
    value: Any, *, field_name: str, allow_zero: bool = True
) -> int:
    minimum = 0 if allow_zero else 1
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise SchemaValidationError(
            f"trace.entry.{field_name} must be an integer >= {minimum}"
        )
    return value


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"trace.{field_name} must be a mapping")
    return value


def _require_entry_list(value: Any, *, phase: str) -> tuple[TraceEntry, ...]:
    if not isinstance(value, list):
        raise SchemaValidationError(f"trace.{phase} must be a list")
    entries: list[TraceEntry] = []
    for raw_entry in value:
        entry = TraceEntry.from_dict(_require_mapping(raw_entry, phase))
        if entry.phase != phase:
            raise SchemaValidationError(
                f"trace.{phase} contains entry for phase {entry.phase!r}"
            )
        entries.append(entry)
    return tuple(entries)


def _validate_phase_contract(
    entries: tuple[TraceEntry, ...],
    *,
    composition: Mapping[str, Any] | None,
    phase: str,
) -> None:
    node_ids = [entry.node_id for entry in entries]
    duplicates = sorted(
        {node_id for node_id in node_ids if node_ids.count(node_id) > 1}
    )
    if duplicates:
        raise SchemaValidationError(
            f"trace.{phase} has duplicate node ids: {duplicates}"
        )

    group_repeats: dict[str, int] = {}
    for entry in entries:
        previous = group_repeats.setdefault(entry.layer_group, entry.repeat)
        if previous != entry.repeat:
            raise SchemaValidationError(
                f"trace.{phase} has inconsistent repeat values for "
                f"layer_group {entry.layer_group!r}"
            )

    if composition is None:
        return
    referenced_nodes: set[str] = set()
    _validate_resolved_composition(
        composition,
        phase=phase,
        referenced_nodes=referenced_nodes,
        group_repeats=group_repeats,
    )
    unknown_nodes = referenced_nodes - set(node_ids)
    missing_nodes = set(node_ids) - referenced_nodes
    if unknown_nodes or missing_nodes:
        raise SchemaValidationError(
            f"trace.{phase} graph/composition mismatch: "
            f"unknown_nodes={sorted(unknown_nodes)}, "
            f"missing_nodes={sorted(missing_nodes)}"
        )


def _validate_resolved_composition(
    tree: Mapping[str, Any],
    *,
    phase: str,
    referenced_nodes: set[str],
    group_repeats: Mapping[str, int],
) -> None:
    kind = tree.get("kind")
    contract = f"trace.{phase}_composition"
    if kind == "node":
        require_exact_fields(tree, contract=contract, required={"kind", "id"})
        referenced_nodes.add(
            require_string(tree["id"], contract=contract, field_name="id")
        )
        return
    if kind == "const":
        require_exact_fields(tree, contract=contract, required={"kind", "latency_ms"})
        _require_finite_number(tree["latency_ms"], f"{contract}.latency_ms")
        return
    if kind in {"sum", "max"}:
        require_exact_fields(tree, contract=contract, required={"kind", "children"})
        children = tree["children"]
        if not isinstance(children, list) or (kind == "max" and not children):
            raise SchemaValidationError(
                f"{contract}.children must be a list"
                + (" with at least one child" if kind == "max" else "")
            )
        for child in children:
            _validate_resolved_composition(
                _require_mapping(child, f"{phase}_composition.children"),
                phase=phase,
                referenced_nodes=referenced_nodes,
                group_repeats=group_repeats,
            )
        return
    if kind == "repeat":
        require_exact_fields(
            tree,
            contract=contract,
            required={"kind", "layer_group", "count", "child"},
        )
        group = require_string(
            tree["layer_group"], contract=contract, field_name="layer_group"
        )
        count = _require_nonnegative_int(tree["count"], field_name="count")
        if group not in group_repeats or count != group_repeats[group]:
            raise SchemaValidationError(
                f"{contract} repeat for layer_group {group!r} has count {count}; "
                f"expected {group_repeats.get(group)!r}"
            )
        _validate_resolved_composition(
            _require_mapping(tree["child"], f"{phase}_composition.child"),
            phase=phase,
            referenced_nodes=referenced_nodes,
            group_repeats=group_repeats,
        )
        return
    if kind == "scale":
        require_exact_fields(
            tree, contract=contract, required={"kind", "factor", "child"}
        )
        _require_finite_number(tree["factor"], f"{contract}.factor")
        _validate_resolved_composition(
            _require_mapping(tree["child"], f"{phase}_composition.child"),
            phase=phase,
            referenced_nodes=referenced_nodes,
            group_repeats=group_repeats,
        )
        return
    if kind == "select":
        require_exact_fields(
            tree, contract=contract, required={"kind", "condition", "chosen"}
        )
        if type(tree["condition"]) is not bool:
            raise SchemaValidationError(f"{contract}.condition must be a boolean")
        _validate_resolved_composition(
            _require_mapping(tree["chosen"], f"{phase}_composition.chosen"),
            phase=phase,
            referenced_nodes=referenced_nodes,
            group_repeats=group_repeats,
        )
        return
    raise SchemaValidationError(
        f"{contract}.kind has unknown composition operator {kind!r}"
    )


def _require_finite_number(value: Any, label: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise SchemaValidationError(f"{label} must be a finite number")


def _phase_entries(
    nodes, env: Mapping[str, Any], layer_repeat: Mapping[str, int], phase: str
) -> list[TraceEntry]:
    entries: list[TraceEntry] = []
    for node in nodes:
        if node.cond is not None and not evaluate(node.cond, env):
            continue
        # A trace binds one concrete runtime point, unlike collect-plan grid expansion.
        # Invalid/unbound expressions are therefore a contract error, not a point to skip.
        shape = evaluate_shape(node.shape, env)
        if node.layer_group not in layer_repeat:
            raise KeyError(
                f"trace node {node.id!r} references unknown layer_group "
                f"{node.layer_group!r}"
            )
        repeat = int(layer_repeat[node.layer_group])
        entries.append(
            TraceEntry(
                node_id=node.id,
                phase=phase,
                layer_group=node.layer_group,
                repeat=repeat,
                op=node.op,
                shape=shape,
                count=int(node.count),
            )
        )
    return entries


def resolve_op_trace(
    model_desc: ModelDescription, runtime_point: Mapping[str, Any]
) -> OpTrace:
    """Bind the op-graph at one runtime point → concrete ordered op trace (both phases)."""
    graph: OpGraph | None = model_desc.op_graph
    if graph is None:
        raise ValueError(
            f"{model_desc.model}: no op-graph to trace (family {model_desc.family!r})"
        )
    env = bind_runtime_point(model_desc, runtime_point)
    prefill = tuple(_phase_entries(graph.prefill, env, graph.layer_repeat, "prefill"))
    decode = tuple(_phase_entries(graph.decode, env, graph.layer_repeat, "decode"))
    prefill_composition = (
        _filter_resolved_composition(
            resolve_composition(
                graph.prefill_composition, env=env, layer_repeat=graph.layer_repeat
            ),
            node_ids={entry.node_id for entry in prefill},
        )
        if graph.prefill_composition is not None
        else None
    )
    decode_composition = (
        _filter_resolved_composition(
            resolve_composition(
                graph.decode_composition,
                env=env,
                layer_repeat=graph.layer_repeat,
            ),
            node_ids={entry.node_id for entry in decode},
        )
        if graph.decode_composition is not None
        else None
    )
    return OpTrace(
        model=model_desc.model,
        architecture=model_desc.architecture,
        family=model_desc.family,
        backend=model_desc.backend,
        runtime_input=dict(runtime_point),
        runtime_resolved={
            key: env[key] for key in model_desc.runtime_vars if key in env
        },
        prefill=prefill,
        decode=decode,
        prefill_composition=prefill_composition,
        decode_composition=decode_composition,
    )


def _filter_resolved_composition(
    tree: Mapping[str, Any], *, node_ids: set[str]
) -> dict[str, Any]:
    """Replace conditionally skipped node references with their zero contribution."""
    kind = tree["kind"]
    if kind == "node":
        return (
            dict(tree)
            if tree["id"] in node_ids
            else {"kind": "const", "latency_ms": 0.0}
        )
    if kind == "const":
        return dict(tree)
    if kind in {"sum", "max"}:
        return {
            **tree,
            "children": [
                _filter_resolved_composition(child, node_ids=node_ids)
                for child in tree["children"]
            ],
        }
    if kind in {"repeat", "scale"}:
        return {
            **tree,
            "child": _filter_resolved_composition(tree["child"], node_ids=node_ids),
        }
    if kind == "select":
        return {
            **tree,
            "chosen": _filter_resolved_composition(tree["chosen"], node_ids=node_ids),
        }
    raise ValueError(f"unknown resolved composition kind {kind!r}")


def build_op_trace(
    hf_id: str, runtime_point: Mapping[str, Any], *, backend: str = "sglang", **kw: Any
) -> OpTrace:
    """Convenience: build the UMD then resolve a trace at ``runtime_point``."""
    return resolve_op_trace(
        build_model_description(hf_id, backend, **kw), runtime_point
    )


def op_trace_to_markdown(trace: OpTrace) -> str:
    lines = [
        f"# Op trace — {trace.model} @ {trace.backend} (family {trace.family})",
        "",
        f"- architecture: {trace.architecture}",
        f"- runtime input: {dict(trace.runtime_input)}",
        f"- runtime resolved: {dict(trace.runtime_resolved)}",
        "",
    ]
    for phase, entries in (
        ("prefill", trace.prefill),
        ("decode", trace.decode),
    ):
        lines.append(f"## {phase}")
        lines.append("")
        lines.append("| # | node_id | layer_group | ×repeat | op | count | shape |")
        lines.append("|---|---------|-------------|---------|----|-------|-------|")
        for i, e in enumerate(entries):
            shape = ", ".join(f"{k}={v}" for k, v in e.shape.items())
            lines.append(
                f"| {i} | {e.node_id} | {e.layer_group} | {e.repeat} | "
                f"{e.op} | {e.count} | {shape} |"
            )
        lines.append("")
    if trace.prefill_composition is not None or trace.decode_composition is not None:
        lines.extend(
            [
                "## Latency composition",
                "",
                "```json",
                json.dumps(
                    {
                        "prefill": trace.prefill_composition,
                        "decode": trace.decode_composition,
                    },
                    indent=2,
                ),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def write_op_trace(trace: OpTrace, out_path: str | Path) -> Path:
    """Write ``op_trace.json`` (or ``.md`` when the path ends in .md)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".md":
        p.write_text(op_trace_to_markdown(trace), encoding="utf-8")
    else:
        p.write_text(json.dumps(trace.to_dict(), indent=2) + "\n", encoding="utf-8")
    return p


def read_op_trace(path: str | Path) -> OpTrace:
    """Read and strictly validate a trace JSON artifact."""
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(f"{source}: trace payload must be a mapping")
    return OpTrace.from_dict(payload)
