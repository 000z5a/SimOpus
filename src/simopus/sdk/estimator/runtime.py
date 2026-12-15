"""Runtime-config construction adapters above the serialized runtime contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from simopus.schema import (
    RUNTIME_SCHEMA_VERSION,
    RuntimeValidationError,
    require_schema_version,
)
from simopus.sdk.estimator.backend.runtime_config import StaticRuntimeConfig
from simopus.sdk.estimator.disagg.runtime_config import DisaggRuntimeConfig


def runtime_config_from_dict(
    data: Mapping[str, Any],
) -> StaticRuntimeConfig | DisaggRuntimeConfig:
    """Deserialize one v1 runtime envelope through its discriminated kind."""
    require_schema_version(
        data,
        contract="runtime",
        expected=RUNTIME_SCHEMA_VERSION,
    )
    kind = data.get("kind")
    if kind == "static":
        return StaticRuntimeConfig.from_dict(data)
    if kind == "disagg":
        return DisaggRuntimeConfig.from_dict(data)
    raise RuntimeValidationError(
        f"unsupported runtime kind {kind!r}",
        details={"kind": kind, "supported": ["static", "disagg"]},
    )
