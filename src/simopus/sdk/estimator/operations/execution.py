"""The execution mode of the phase that is priced, and call-local validation of
execution-mode-sensitive measurement substitutions."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from simopus.sdk.contracts.runtime.execution import ExecutionModeMismatchError

_PHASE: ContextVar[str | None] = ContextVar(
    "simopus_exact_execution_phase", default=None
)
_PHASE_EXEC_MODE: ContextVar[str | None] = ContextVar(
    "simopus_phase_execution_mode", default=None
)
_PHASE_QUERY: ContextVar[bool] = ContextVar("simopus_phase_query", default=False)


def execution_mode_check_active() -> bool:
    return _PHASE.get() is not None


def phase_query_active() -> bool:
    """Whether a static or PD estimation is pricing a phase, in a strict scope or not."""
    return _PHASE_QUERY.get()


@contextmanager
def execution_mode_scope(*, phase: str, strict: bool) -> Iterator[None]:
    """Mark the phase query of a static or PD estimation.

    A strict scope names the mode of every node. A scope that is not strict leaves other
    SDK consumers' lookup policy unchanged: its nodes read as a runtime record without
    phase modes always read them. Both restore on failure.
    """
    token = _PHASE.set(phase) if strict else None
    query = _PHASE_QUERY.set(True)
    try:
        yield
    finally:
        _PHASE_QUERY.reset(query)
        if token is not None:
            _PHASE.reset(token)


@contextmanager
def phase_execution_mode(exec_mode: str | None) -> Iterator[None]:
    """Name the execution mode of the phase whose model nodes are priced inside the block.

    The adapter of a GEMM or fused-MoE node asks for it with ``execution_mode_of_phase``
    and gives it to the operation, which reads the rows of that mode when the node names
    no mode and the runs hold no row without a recorded one. A forward call on a model
    names it; the phase query of an estimation names none (``phase_query_active``).
    """
    token = _PHASE_EXEC_MODE.set(exec_mode)
    try:
        yield
    finally:
        _PHASE_EXEC_MODE.reset(token)


def execution_mode_of_phase() -> str | None:
    """Return the execution mode of the phase that is being priced, or ``None`` outside one."""
    return _PHASE_EXEC_MODE.get()


def recorded_execution_modes(table: Mapping[str, Any] | None) -> frozenset[str | None]:
    """Return the execution modes of the rows of a GEMM or fused-MoE lookup table.

    The table is keyed ``[kernel_source][quant][exec_mode]``; ``None`` stands for the rows
    without a recorded mode.

    Example:
        ``{"aiter": {"bfloat16": {"eager": {...}, None: {...}}}}`` -> ``{"eager", None}``
    """
    return frozenset(
        mode
        for by_quant in (table or {}).values()
        for by_mode in by_quant.values()
        for mode in by_mode
    )


def validate_execution_mode(
    *,
    component: str,
    requested: Mapping[str, Any],
    resolved: Mapping[str, Any],
    exec_mode: str | None,
    source: str,
) -> None:
    phase = _PHASE.get()
    expected = requested.get("exec_mode")
    actual = resolved.get("exec_mode", exec_mode)
    if phase is None or source != "silicon" or expected is None or actual is None:
        return
    if expected != actual:
        raise ExecutionModeMismatchError(
            f"{phase} {component} requested {expected!r} but matching data used {actual!r}; "
            "collect the requested execution mode or explicitly request the available mode",
            details=dict(
                phase=phase, component=component, requested=expected, used=actual
            ),
        )
