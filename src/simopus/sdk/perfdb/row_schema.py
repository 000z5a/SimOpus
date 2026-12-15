"""Shared CollectPlan / stored-row field normalization driven by ``OP_SPECS``."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from simopus.sdk.perfdb.op_registry import validate_kernel_source
from simopus.sdk.perfdb.schema.registry import OpSpec

_INTEGER = re.compile(r"^[+-]?\d+$")
_FLOAT = re.compile(r"^[+-]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][+-]?\d+)?$")


def normalize_scalar(value: Any) -> Any:
    """Normalize CSV strings and typed Parquet scalars to one Python value."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    if _INTEGER.fullmatch(text):
        return int(text)
    if _FLOAT.fullmatch(text):
        return float(text)
    return text


def plan_identity(spec: OpSpec, shape: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical exact identity represented by one plan shape."""
    return spec.plan_identity(shape)


def _row_values(
    spec: OpSpec,
    row: Mapping[str, Any],
    *,
    query_only: bool,
    fill: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    missing: list[str] = []
    for field in spec.plan_fields:
        if not field.in_identity or (query_only and not field.in_query_key):
            continue
        raw = row.get(field.name)
        if raw in (None, "") and fill is not None:
            raw = fill.get(field.name)
        if raw in (None, ""):
            if field.required:
                missing.append(field.name)
                continue
            raw = field.default_value
        if raw is None and not field.required:
            continue
        values[field.name] = field.coerce(
            normalize_scalar(raw),
            origin=f"{spec.plan_op} row",
        )
    if missing:
        raise ValueError(f"row missing identity fields {sorted(missing)}")
    return values


def row_identity(
    spec: OpSpec, row: Mapping[str, Any], *, fill: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Read a row's full exact CollectPlan identity.

    A stored row holds what its Collection varies. ``fill`` supplies the fields the row does
    not store because the model determines them; the operation that reads the rows of its
    own model passes its own values.
    """
    return _row_values(spec, row, query_only=False, fill=fill)


def row_query_identity(
    spec: OpSpec, row: Mapping[str, Any], *, fill: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Read only the fields that participate in the runtime lookup; see :func:`row_identity`."""
    return _row_values(spec, row, query_only=True, fill=fill)


def row_kernel_source(
    spec: OpSpec, row: Mapping[str, Any], *, backend: str = "sglang"
) -> str:
    """Return one row's canonical kernel source, including the default of an all-reduce."""
    value = row.get("kernel_source")
    if value not in (None, ""):
        source = str(value)
    elif spec.plan_op == "allreduce" and spec.kernel_source_kind == "operator_library":
        source = "rccl"
    else:
        raise ValueError("row missing identity field 'kernel_source'")
    validate_kernel_source(source, spec=spec, backend=backend)
    return source


def require_latency_ms(row: Mapping[str, Any]) -> float:
    """Return the latency of a row; a missing or non-finite ``latency_ms`` is refused."""
    value = row.get("latency_ms")
    if value in (None, "") or isinstance(value, bool):
        raise ValueError("row missing numeric 'latency_ms'")
    try:
        latency = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"row latency_ms must be numeric, got {value!r}") from None
    if not math.isfinite(latency):
        raise ValueError("row latency_ms must be finite")
    return latency
