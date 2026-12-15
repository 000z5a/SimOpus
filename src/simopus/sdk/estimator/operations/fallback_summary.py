"""Bounded, context-local summaries of query fallback events."""

from __future__ import annotations

import logging
import atexit
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from multiprocessing.util import Finalize
from threading import RLock

logger = logging.getLogger(__name__)


@dataclass
class _FallbackSummary:
    total: int = 0
    modes: Counter[str] = field(default_factory=Counter)
    sources: Counter[str] = field(default_factory=Counter)
    examples: list[str] = field(default_factory=list)
    process_scope: bool = False
    reported: int = 0
    lock: RLock = field(default_factory=RLock)


_SUMMARY: ContextVar[_FallbackSummary | None] = ContextVar(
    "simopus_fallback_summary", default=None
)
_PROCESS_SUMMARY: _FallbackSummary | None = None


def _emit(summary: _FallbackSummary, status: str) -> None:
    with summary.lock:
        if summary.total == summary.reported:
            return
        summary.reported = summary.total
        logger.warning(
            "perf query fallback summary: events=%d modes=%s fallback_sources=%s "
            "status=%s examples=%s. Other costs may still be measured or empirical; "
            "the mode does not guarantee a pure-theory result. "
            "Enable DEBUG for per-query fallback details.",
            summary.total,
            dict(summary.modes),
            dict(summary.sources),
            status,
            list(summary.examples),
        )


def configure_process_fallback_summary() -> None:
    """Give one Simulator process ownership of its bounded query diagnostics.

    The launcher calls this in the parent and each spawned worker. Ordinary SDK
    predictions retain their call-local scopes. Progress summaries survive
    forceful retirement without a timer or a new Simulator endpoint.
    """
    global _PROCESS_SUMMARY
    if _PROCESS_SUMMARY is not None:
        return
    _PROCESS_SUMMARY = _FallbackSummary(process_scope=True)
    atexit.register(_emit, _PROCESS_SUMMARY, "process_exit")
    # multiprocessing workers use os._exit after their own finalizers, so plain
    # atexit alone does not cover their normal retirement.
    Finalize(None, _emit, args=(_PROCESS_SUMMARY, "process_exit"), exitpriority=20)


def record_fallback(
    *, op: str, detail: str, mode: str, source: str, database: str
) -> bool:
    """Return whether a call scope owns the warning; retain at most three examples."""
    summary = _SUMMARY.get() or _PROCESS_SUMMARY
    if summary is None:
        return False
    with summary.lock:
        summary.total += 1
        summary.modes[mode] += 1
        summary.sources[
            source if source in {"silicon", "empirical", "sol", "mixed"} else "unknown"
        ] += 1
        if len(summary.examples) < 3:
            example = f"op={op[:80]} detail={detail[:240]!r} database={database[:240]}"
            if example not in summary.examples:
                summary.examples.append(example)
        if summary.process_scope and (
            summary.total == 1
            or (summary.total >= 1024 and summary.total & (summary.total - 1) == 0)
        ):
            _emit(summary, "running")
    return True


@contextmanager
def summarize_query_fallbacks():
    """Nested forwards share their outer call's summary, including failure paths."""
    if _SUMMARY.get() is not None or _PROCESS_SUMMARY is not None:
        yield
        return
    summary = _FallbackSummary()
    token = _SUMMARY.set(summary)
    status = "failed"
    try:
        yield
        status = "completed"
    finally:
        _SUMMARY.reset(token)
        _emit(summary, status)
