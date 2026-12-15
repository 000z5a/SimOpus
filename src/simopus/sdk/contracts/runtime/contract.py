"""Serialization contract and field constraints of runtime records.

Static and disaggregated runtime configs share the envelope; runtime records and forward
prediction inputs share the field constraints.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from simopus.schema import (
    RUNTIME_SCHEMA_VERSION,
    RuntimeValidationError,
    require_exact_fields,
    require_schema_version,
)


def runtime_to_dict(config: Any, *, kind: str) -> dict[str, Any]:
    return {
        "schema_version": RUNTIME_SCHEMA_VERSION,
        "kind": kind,
        "payload": asdict(config),
    }


def runtime_payload(
    data: Mapping[str, Any],
    *,
    kind: str,
    fields: Sequence[str],
    optional_fields: Sequence[str] = (),
) -> dict[str, Any]:
    require_schema_version(
        data,
        contract="runtime",
        expected=RUNTIME_SCHEMA_VERSION,
    )
    require_exact_fields(
        data,
        contract="runtime",
        required={"schema_version", "kind", "payload"},
    )
    if data["kind"] != kind:
        raise RuntimeValidationError(
            f"runtime kind {data['kind']!r} does not match expected {kind!r}",
            details={"actual": data["kind"], "expected": kind},
        )
    payload = data["payload"]
    if not isinstance(payload, Mapping):
        raise RuntimeValidationError("runtime payload must be a mapping")
    require_exact_fields(
        payload,
        contract=f"runtime.{kind}",
        required=set(fields),
        optional=set(optional_fields),
    )
    return dict(payload)


def require_positive_int(name: str, value: Any) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} ({value!r}) must be an integer >= 1.")


def require_optional_string(name: str, value: Any) -> None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError(f"{name} ({value!r}) must be a non-empty string or None.")
