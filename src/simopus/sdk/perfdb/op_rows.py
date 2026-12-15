"""Turn a measured point of an operation into the row object that stores it.

An operation names its measured point by its CollectPlan identity (``OpSpec.plan_fields``).
The row class that stores the point (``OpSpec.row_name``) has a column for every field the
Collection varies, under the same name. :func:`op_row` picks those columns from the identity;
fields the model determines and constants of the Collection are checked or left out.

Example::

    op_row("gemm", {"m": 1, "n": 1024, "k": 1024, "quant": "bfloat16",
                    "exec_mode": "eager", "kernel_source": "hipblaslt"},
           run_id=7, latency_ms=0.021)
    # -> Gemm(run_id=7, kernel_source="hipblaslt", quant="bfloat16", exec_mode="eager",
    #         m=1, n=1024, k=1024, latency_ms=0.021)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from simopus.sdk.perfdb.op_registry import spec_by_plan_op, spec_by_registry
from simopus.sdk.perfdb.schema.registry import OpSpec
from simopus.sdk.perfdb.schema.derive import ROW_CLASSES, CollectionRow
from simopus.sdk.perfdb.schema.rows import UNRECORDED


def op_spec(op: str) -> OpSpec:
    """Return the spec of an operation given by its plan name or its registry name."""
    try:
        return spec_by_plan_op(op)
    except KeyError:
        return spec_by_registry(op)


def row_class_of(op: str) -> type[CollectionRow]:
    """Return the row class that stores the points of an operation."""
    spec = op_spec(op)
    if spec.row_name is None:
        raise ValueError(f"operation {op!r} has no row class")
    return ROW_CLASSES[spec.row_name]


def op_row(
    op: str,
    identity: Mapping[str, Any],
    *,
    run_id: int,
    position: int = 0,
    **values: Any,
) -> CollectionRow:
    """Return the row object that stores one measured point of ``op``.

    ``position`` is the place of the start of the target that measured the point among
    the starts of its run; it is stored by a row class that has run-level columns.

    ``identity`` holds the plan fields of the point and, for an operation measured per
    kernel library, ``kernel_source``. ``values`` are the measured values (``latency_ms``).

    Raises:
        ValueError: a stored column has no value, a value names no column, or a
            constant of the Collection differs.
    """
    spec = op_spec(op)
    row_class = row_class_of(op)
    fields = {field.name: field for field in spec.plan_fields}
    given = {**identity, **values}
    for name, constant in (*spec.row_constants, *spec.row_filter):
        if given.get(name) not in (None, "", constant):
            raise ValueError(
                f"{op}: {name} is {constant!r} for every row, not {given[name]!r}"
            )
    columns = {column.name for column in row_class.__table__.columns}
    unknown = sorted(set(values) - columns)
    if unknown:
        raise ValueError(f"{op}: {row_class.__name__} has no column {unknown}")
    data: dict[str, Any] = {"run_id": run_id}
    selected = dict(spec.row_filter)
    missing = []
    for column in row_class.__table__.columns:
        name = column.name
        if name == "run_id":
            continue
        if column.info.get("segment") == "start":
            data[name] = position
            continue
        value = given.get(name)
        if value in (None, "") and name in selected:
            value = selected[name]
        if value in (None, "") and name in fields:
            field = fields[name]
            if not field.required:
                # A point may leave an optional field unrecorded.
                value = (
                    field.default_value
                    if field.default_value is not None
                    else UNRECORDED
                )
        if value in (None, ""):
            missing.append(name)
            continue
        if name in fields:
            value = fields[name].coerce(value, origin=f"{op} row")
        data[name] = value
    if missing:
        raise ValueError(f"{op}: row lacks {sorted(missing)}")
    return row_class(**data)


__all__ = ["op_row", "op_spec", "row_class_of"]
