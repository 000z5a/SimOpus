"""Shared query helpers for Operation subclasses."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from simopus.sdk.contracts.database import DatabaseMode
from simopus.sdk.estimator.operations.fallback_summary import record_fallback
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.perfdb.database import database_name

if TYPE_CHECKING:
    from simopus.sdk.perfdb.database import PerfDB

logger = logging.getLogger(__name__)

_QUERY_MODES: ContextVar[tuple[tuple[PerfDB, DatabaseMode], ...]] = ContextVar(
    "simopus_query_modes", default=()
)


def effective_query_mode(database: PerfDB) -> DatabaseMode:
    """Return this call's read policy without changing the configured default."""
    for scoped_database, mode in reversed(_QUERY_MODES.get()):
        if scoped_database is database:
            return mode
    return database.default_mode


@contextmanager
def query_mode_scope(database: PerfDB, mode: DatabaseMode) -> Iterator[None]:
    """Limit a read-policy override to this context and database object.

    Native asset eligibility and provenance still use the configured default.
    Nested scopes restore their caller's policy, including on a failed query.
    """
    token = _QUERY_MODES.set((*_QUERY_MODES.get(), (database, mode)))
    try:
        yield
    finally:
        _QUERY_MODES.reset(token)


def resolve_kernel_source(
    database: PerfDB,
    op_family: str,
    explicit: str | None,
    *,
    quant: str | None = None,
    exec_mode: str | None = None,
) -> str:
    """Resolve ``kernel_source`` from explicit value, dispatch table, or stack defaults.

    ``exec_mode`` (``cuda_graph`` / ``eager``) lets callers pick a dispatch row that
    is specific to the execution mode when one exists, mirroring the collector.
    """
    from simopus.sdk.perfdb.dispatch import resolve_dispatch

    return resolve_dispatch(
        database,
        op_family,
        quant=quant,
        exec_mode=exec_mode,
        explicit=explicit,
    )


def require_silicon_or(
    database: PerfDB,
    op: str,
    detail: str,
    fallback: Callable[[], PerformanceResult],
) -> PerformanceResult:
    """Raise in SILICON mode; otherwise return ``fallback()``."""
    mode = effective_query_mode(database)
    if mode == DatabaseMode.SILICON:
        raise database.perf_data_not_available(op, detail)
    out = fallback()
    summarized = record_fallback(
        op=op,
        detail=detail,
        mode=mode.value,
        source=getattr(out, "source", "?"),
        database=database_name(database),
    )
    log = logger.debug if summarized else logger.warning
    log(
        "perf query fallback: op=%s detail=%r mode=%s result_source=%s database=%s",
        op,
        detail,
        mode.value,
        getattr(out, "source", "?"),
        database_name(database),
    )
    return out
