"""SGLang ROCm dispatch — collector sweep and estimator ``kernel_source`` defaults.

The dispatch rows and the kernel sources are rows of the PerfDB
(:mod:`simopus.sdk.perfdb.schema.registry`, tables ``dispatch``, ``dispatch_source`` and
``kernel_source``). The functions below read those of the PerfDB the process works with
(:mod:`simopus.sdk.perfdb.op_registry`); :mod:`simopus.sdk.perfdb.store` changes them
(``put_dispatch``, ``put_kernel_source``).

Example::

    from simopus.sdk.perfdb.dispatch import collect_kernel_sources

    collect_kernel_sources(op="gemm", quant="bfloat16")
    # -> ["aiter", "hipblaslt"]
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from simopus.schema import SimOpusError
from simopus.sdk.perfdb.op_registry import spec_by_plan_op, validate_kernel_source
from simopus.sdk.perfdb import op_registry
from simopus.sdk.perfdb.schema.registry import DispatchEntry

if TYPE_CHECKING:
    from simopus.sdk.perfdb.database import PerfDB


class DispatchConfigError(SimOpusError, RuntimeError):
    """Raised when a required dispatch row is missing.

    Used by the collector/estimator strict paths so a missing
    ``(op, quant[, exec_mode])`` row fails loudly instead of
    silently falling back to a guessed kernel_source (which is how collection
    and serving can drift apart).
    """

    code = "dispatch_config_invalid"


_DispatchKey = tuple[str, str, str, str | None]


@dataclasses.dataclass
class _PredictionDispatch:
    entries: dict[_DispatchKey, DispatchEntry | None] = dataclasses.field(
        default_factory=dict
    )


_PREDICTION_DISPATCH: ContextVar[_PredictionDispatch | None] = ContextVar(
    "simopus_prediction_dispatch", default=None
)


@contextmanager
def prediction_dispatch_scope() -> Iterator[None]:
    """Reuse dispatch selections within one synchronous prediction call.

    Nested forwards share the outer scope. Standalone dispatch and collection keep
    their existing behavior outside a prediction scope.
    """
    if _PREDICTION_DISPATCH.get() is not None:
        yield
        return
    token = _PREDICTION_DISPATCH.set(_PredictionDispatch())
    try:
        yield
    finally:
        _PREDICTION_DISPATCH.reset(token)


def dispatch_table() -> tuple[DispatchEntry, ...]:
    """Return the dispatch rows of the PerfDB the process works with, in row order."""
    return op_registry.current().dispatch


def find_dispatch_entry(
    *, op: str, quant: str, exec_mode: str | None = None
) -> DispatchEntry | None:
    """Return the dispatch row of an operation and quantization, or ``None`` if not configured.

    When ``exec_mode`` is given, the row of that mode is preferred; the row that answers
    every mode (``exec_mode is None``) is used as fallback.
    """
    registry = op_registry.current()
    scope = _PREDICTION_DISPATCH.get()
    cache = None if scope is None else scope.entries
    key = (registry.database, op, quant, exec_mode)
    if cache is not None and key in cache:
        return cache[key]
    entries = {
        entry.exec_mode: entry
        for entry in registry.dispatch_by_key.get((op, quant), ())
    }
    selected = entries.get(exec_mode, entries.get(None))
    if cache is not None:
        cache[key] = selected
    return selected


def require_dispatch_entry(
    *, op: str, quant: str, exec_mode: str | None = None
) -> DispatchEntry:
    """Like :func:`find_dispatch_entry` but raise if no row is configured.

    Strict path for the collector: a missing row must be a hard failure so the
    dispatch table stays the single source of truth for collect-vs-serve kernel
    selection (no silent ``["aiter"]`` guess).
    """
    entry = find_dispatch_entry(op=op, quant=quant, exec_mode=exec_mode)
    if entry is None:
        exec_note = f", exec_mode={exec_mode!r}" if exec_mode is not None else ""
        raise DispatchConfigError(
            f"No dispatch row for op={op!r}, quant={quant!r}{exec_note}. Add it to the "
            f"dispatch table of the PerfDB ({op_registry.current().database}) with "
            "simopus.sdk.perfdb.store.put_dispatch instead of relying on a fallback."
        )
    return entry


def collect_kernel_sources(
    *, op: str, quant: str, exec_mode: str | None = None, require: bool = False
) -> list[str]:
    """Backends the collector should sweep for this op/quant.

    With ``require=True`` a missing dispatch row raises
    :class:`DispatchConfigError` instead of returning ``[]`` (no silent guess).
    """
    if require:
        entry = require_dispatch_entry(op=op, quant=quant, exec_mode=exec_mode)
        return list(entry.collect_kernel_sources)
    found = find_dispatch_entry(op=op, quant=quant, exec_mode=exec_mode)
    if found is None:
        return []
    return list(found.collect_kernel_sources)


def default_kernel_source(
    *, op: str, quant: str, exec_mode: str | None = None, require: bool = False
) -> str | None:
    """Estimator default ``kernel_source`` aligned with SGLang serving dispatch."""
    if require:
        return require_dispatch_entry(
            op=op, quant=quant, exec_mode=exec_mode
        ).default_kernel_source
    entry = find_dispatch_entry(op=op, quant=quant, exec_mode=exec_mode)
    if entry is None:
        return None
    return entry.default_kernel_source


def env_for_kernel_source(kernel_source: str) -> dict[str, str]:
    """Env vars to route SGLang quant methods to ``kernel_source`` during collection.

    Raises:
        ValueError: the source is not listed, or dispatch cannot select it.
    """
    source = op_registry.current().kernel_sources.get(kernel_source)
    if source is None or source.env is None:
        raise ValueError(f"Unknown kernel_source for dispatch env: {kernel_source!r}")
    return dict(source.env)


@contextmanager
def kernel_source_env(kernel_source: str) -> Iterator[None]:
    """Temporarily apply :func:`env_for_kernel_source` overrides in ``os.environ``."""
    overrides = env_for_kernel_source(kernel_source)
    prior: dict[str, str | None] = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for key, old in prior.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def resolve_dispatch(
    database: PerfDB,
    op: str,
    quant: str | None = None,
    *,
    exec_mode: str | None = None,
    explicit: str | None = None,
) -> str:
    """Resolve estimator ``kernel_source`` without guessing SGLang dispatch.

    The dispatch rows are those of the PerfDB ``database`` reads.
    """
    perfdb_dir = getattr(database, "perfdb_dir", None)
    if perfdb_dir is not None:
        from simopus.sdk.perfdb import engine

        engine.configure(perfdb_dir)
    try:
        spec = spec_by_plan_op(op)
    except KeyError:
        spec = None
    framework = database.stack["framework"]
    if explicit is not None:
        validate_kernel_source(explicit, spec=spec, backend=framework)
        if spec is None or spec.kernel_source_kind != "framework_module":
            return explicit
    if spec is not None and spec.kernel_source_kind == "framework_module":
        if framework != "sglang" or quant is None:
            raise DispatchConfigError(
                f"Framework module {op!r} requires SGLang dispatch and quant"
            )
        entry = require_dispatch_entry(op=op, quant=quant, exec_mode=exec_mode)
        source = explicit if explicit is not None else entry.default_kernel_source
        validate_kernel_source(source, spec=spec, backend=framework)
        if source not in entry.collect_kernel_sources:
            raise DispatchConfigError(
                f"Source {source!r} is outside dispatch for {op!r}"
            )
        return source
    if quant is not None and framework == "sglang":
        dispatched = default_kernel_source(
            op=op, quant=quant, exec_mode=exec_mode, require=True
        )
        assert dispatched is not None
        validate_kernel_source(dispatched, spec=spec, backend=framework)
        return dispatched
    source = database.default_kernel_source(op)
    validate_kernel_source(source, spec=spec, backend=framework)
    return source
