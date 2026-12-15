"""Phase execution modes shared by static and disaggregated estimation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from simopus.schema import SimOpusError

from simopus.sdk.contracts.runtime.defaults import (
    DEFAULT_DECODE_EXEC_MODE,
    DEFAULT_PREFILL_EXEC_MODE,
)

PHASE_EXEC_MODE_FIELDS = ("prefill_exec_mode", "decode_exec_mode")


class ExecutionModeMismatchError(SimOpusError, LookupError):
    """A measured component would substitute another execution mode."""

    code = "execution_mode_mismatch"


def require_exec_mode(name: str, value: Any) -> None:
    if not isinstance(value, str) or value not in {"eager", "cuda_graph"}:
        raise ValueError(f"{name} must be 'eager' or 'cuda_graph', got {value!r}")


def resolve_phase_exec_modes(
    prefill: str | None,
    decode: str | None,
    legacy: str | None,
    *,
    legacy_payload: bool = False,
) -> tuple[str | None, str | None]:
    """Preserve explicit shared overrides and historical family-default records."""
    if legacy is not None or legacy_payload:
        if prefill is not None or decode is not None:
            raise ValueError("exec_mode cannot be combined with phase execution modes")
        if legacy is not None:
            require_exec_mode("exec_mode", legacy)
        return legacy, legacy
    prefill = DEFAULT_PREFILL_EXEC_MODE if prefill is None else prefill
    decode = DEFAULT_DECODE_EXEC_MODE if decode is None else decode
    require_exec_mode("prefill_exec_mode", prefill)
    require_exec_mode("decode_exec_mode", decode)
    return prefill, decode


def read_phase_exec_mode_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Recognize old records without reinterpreting their nullable shared mode."""
    result = dict(payload)
    for name in PHASE_EXEC_MODE_FIELDS:
        if name in result:
            require_exec_mode(name, result[name])
    if "exec_mode" in result:
        if any(field in result for field in PHASE_EXEC_MODE_FIELDS):
            raise ValueError("exec_mode cannot be combined with phase execution modes")
        result["_legacy_execution"] = True
    return result


def serialize_phase_exec_modes(config: Any, payload: dict[str, Any]) -> None:
    """Keep historical envelopes stable; write both modes for new evaluations."""
    payload.pop("_legacy_execution", None)
    if config._legacy_execution or config.exec_mode is not None:
        for name in PHASE_EXEC_MODE_FIELDS:
            payload.pop(name, None)
    else:
        payload.pop("exec_mode", None)
        payload["prefill_exec_mode"] = config.resolved_prefill_exec_mode
        payload["decode_exec_mode"] = config.resolved_decode_exec_mode
