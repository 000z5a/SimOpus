"""Private strict-validation helpers for persisted contracts.

Public contract semantics are documented in ``docs/developer/reference/schemas.md``. This module only
centralizes reusable validation and JSON encoding; callers should import the public
models and loaders from the owning package rather than treating these helpers as an API.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, TypeVar

from simopus.utils.serialization import canonical_json_bytes as canonical_json_bytes
from simopus.schema import SchemaValidationError, require_string

_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
# IDs name files and directories, which every platform must accept: no Windows device
# name, no ``..`` and no final dot.
_NOT_A_FILE_NAME = re.compile(
    r"^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)|\.\.|\.$"
)
_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_T = TypeVar("_T")


def require_mapping(value: Any, contract: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"{contract} must be a mapping")
    return value


def require_list(value: Any, contract: str) -> list[Any]:
    if not isinstance(value, list):
        raise SchemaValidationError(f"{contract} must be a list")
    return value


def require_bool(value: Any, contract: str) -> bool:
    if type(value) is not bool:
        raise SchemaValidationError(f"{contract} must be a boolean")
    return value


def require_int(
    value: Any,
    contract: str,
    *,
    minimum: int | None = None,
) -> int:
    if type(value) is not int or (minimum is not None and value < minimum):
        suffix = "" if minimum is None else f" >= {minimum}"
        raise SchemaValidationError(f"{contract} must be an integer{suffix}")
    return value


def require_number(
    value: Any,
    contract: str,
    *,
    minimum: float | None = None,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (minimum is not None and value < minimum)
    ):
        suffix = "" if minimum is None else f" >= {minimum}"
        raise SchemaValidationError(f"{contract} must be a finite number{suffix}")
    return float(value)


def require_enum(
    value: Any,
    allowed: frozenset[str],
    contract: str,
) -> str:
    text = require_string(value, contract=contract, field_name="value")
    if text not in allowed:
        raise SchemaValidationError(
            f"{contract} must be one of {sorted(allowed)}, got {text!r}"
        )
    return text


def require_id(value: Any, contract: str) -> str:
    text = require_string(value, contract=contract, field_name="id")
    if not _ID_PATTERN.fullmatch(text) or _NOT_A_FILE_NAME.search(text):
        raise SchemaValidationError(
            f"{contract} must match {_ID_PATTERN.pattern!r} and be a portable "
            f"file name, got {text!r}"
        )
    return text


def require_commit(value: Any, contract: str) -> str:
    text = require_string(value, contract=contract, field_name="commit")
    if not _COMMIT_PATTERN.fullmatch(text):
        raise SchemaValidationError(
            f"{contract} must be a full lowercase 40- or 64-character Git commit"
        )
    return text


def require_optional_commit(value: Any, contract: str) -> str | None:
    if value is None:
        return None
    return require_commit(value, contract)


def require_utc_timestamp(value: Any, contract: str) -> str:
    text = require_string(value, contract=contract, field_name="timestamp")
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise SchemaValidationError(
            f"{contract} must be an ISO-8601 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise SchemaValidationError(f"{contract} must carry an explicit UTC offset")
    return text


def require_relative_path(value: Any, contract: str) -> str:
    text = require_string(value, contract=contract, field_name="path")
    if "\\" in text:
        raise SchemaValidationError(f"{contract} must use POSIX separators")
    path = PurePosixPath(text)
    if (
        path.is_absolute()
        or not path.parts
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise SchemaValidationError(f"{contract} is not a safe relative path")
    return text


def require_optional_string(value: Any, contract: str) -> str | None:
    if value is None:
        return None
    return require_string(value, contract=contract, field_name="value")


def require_unique(values: Sequence[_T], contract: str) -> tuple[_T, ...]:
    result = tuple(values)
    if not result:
        raise SchemaValidationError(f"{contract} must not be empty")
    try:
        unique_count = len(set(result))
    except TypeError as exc:
        raise SchemaValidationError(f"{contract} values must be hashable") from exc
    if len(result) != unique_count:
        raise SchemaValidationError(f"{contract} contains duplicate values")
    return result
