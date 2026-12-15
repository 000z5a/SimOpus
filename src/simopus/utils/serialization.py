"""Deterministic JSON encoding for persisted content identities."""

from __future__ import annotations

import json
from typing import Any

from simopus.schema import SchemaValidationError


def canonical_ascii_json(value: Any) -> str:
    """Retain the native forward wire format and builtin JSON errors.

    This historical contract escapes non-ASCII text. It intentionally differs
    from canonical_json_bytes, including its exception type on invalid values.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_json_bytes(value: Any) -> bytes:
    """Encode a JSON value deterministically for portable content identities."""
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"value is not canonical JSON: {exc}") from exc
    return encoded.encode("utf-8")
