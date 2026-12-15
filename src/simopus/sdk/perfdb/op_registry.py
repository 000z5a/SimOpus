"""Read the operation registry and the dispatch contract from a PerfDB.

Operations, their plan fields, the kernel sources and the dispatch rows are rows of the
PerfDB (:mod:`simopus.sdk.perfdb.schema.registry`). They are authored in
``schema/initial_data.sql``, the initialization data of SimOpus; ``simopus perfdb --init``
loads that file into every new PerfDB, so a PerfDB carries the registry it was
initialized with, and :mod:`simopus.sdk.perfdb.store` changes the rows of one PerfDB.

A process reads them from the PerfDB it names: its active PerfDB
(:func:`simopus.sdk.perfdb.engine.configure`), or the one of ``SIMOPUS_PERFDB_DIR``. In a
process that names none a lookup raises ``PerfDBLocationError``, which says how to provide
a PerfDB. The objects of one database are loaded once and shared by the process. Functions of
:mod:`simopus.sdk.perfdb.store` that change the registry drop the loaded objects of their
database; code that writes the tables in another way calls :func:`clear_cache`.

Example::

    from simopus.sdk.perfdb.op_registry import current

    registry = current()
    registry.by_plan["attn_prefill"].row_name            # -> "attn"
    registry.kernel_sources["aiter"].env                # -> {"SGLANG_USE_AITER": "1", ...}

An operation has one name, and the registry says at which layer boundaries it is known
and which rows are its own:

===========================  ================  ======================================
layer                        example           what the registry holds
===========================  ================  ======================================
UMD op-graph ``OpNode.op``   ``attn_prefill``  ``graph_op``, NULL when no graph has it
collector Collection         ``attn_prefill``  ``name``
collect plan / dispatch row  ``attn_prefill``  ``plan_op``, NULL when no plan has it
stored rows                  ``attn``          ``row_name`` and ``row_filter``
===========================  ================  ======================================

The lookups (:func:`spec_by_plan_op`, :func:`spec_by_graph`, :func:`spec_by_registry` and
the functions that go from one boundary to another) return the ``OpSpec`` objects of that
registry. They raise instead of falling through: a missing entry is an error, not a
plausible-looking wrong name. ``OP_SPECS``, ``REGISTRY_OPS`` and
``NON_COLLECTED_GRAPH_OPS`` are read from the registry each time they are named::

    from simopus.sdk.perfdb import op_registry

    [spec.name for spec in op_registry.OP_SPECS][:2]
    # -> ["allreduce", "attn_decode"]
"""

from __future__ import annotations

from simopus.utils.environment import getenv

import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import selectinload
from sqlalchemy.orm.attributes import set_committed_value

from simopus.sdk.perfdb import engine
from simopus.sdk.perfdb.files import PerfDBFileError
from simopus.sdk.perfdb.location import (
    PERFDB_DIR_ENVIRONMENT,
    PerfDBLocationError,
    perfdb_error,
)
from simopus.sdk.perfdb.schema.registry import (
    DispatchEntry,
    KernelSource,
    OpSpec,
)


@dataclass(frozen=True)
class Registry:
    """The operation registry and the dispatch contract of one database.

    ``operations`` are sorted by registry name and ``dispatch`` by row id.
    ``dispatch_by_key`` groups the dispatch rows by ``(plan op, quant)``.
    """

    database: str
    operations: tuple[OpSpec, ...]
    by_registry: Mapping[str, OpSpec]
    by_graph: Mapping[str, OpSpec]
    by_plan: Mapping[str, OpSpec]
    kernel_sources: Mapping[str, KernelSource]
    dispatch: tuple[DispatchEntry, ...]
    dispatch_by_key: Mapping[tuple[str, str], tuple[DispatchEntry, ...]]


_lock = threading.RLock()
_cache: dict[str, Registry] = {}
# The value of SIMOPUS_PERFDB_DIR that names no PerfDB, with the message of the error,
# so that such a process does not look into the directory on every lookup.
_no_perfdb: tuple[str, str] | None = None


def _load(database: str) -> Registry:
    """Return the registry of ``database``, the active PerfDB of the process."""
    try:
        with engine.session() as db:
            sources = db.scalars(select(KernelSource).order_by(KernelSource.name)).all()
            specs = db.scalars(
                select(OpSpec)
                .options(
                    selectinload(OpSpec.fields),
                    selectinload(OpSpec.exec_modes),
                    selectinload(OpSpec.quant_aliases),
                    selectinload(OpSpec.fixed_fields),
                    selectinload(OpSpec.dispatch_entries).selectinload(
                        DispatchEntry.sources
                    ),
                )
                .order_by(OpSpec.name)
            ).all()
            db.expunge_all()
    except SQLAlchemyError as exc:
        raise PerfDBFileError(
            f"{database} holds no operation registry this SimOpus can read "
            f"({exc.__cause__ or exc})"
        ) from exc
    entries: list[DispatchEntry] = []
    for spec in specs:
        for entry in spec.dispatch_entries:
            # The entry reaches its operation without another query.
            set_committed_value(entry, "spec", spec)
            entries.append(entry)
    entries.sort(key=lambda entry: entry.dispatch_id)
    by_key: dict[tuple[str, str], list[DispatchEntry]] = {}
    for entry in entries:
        by_key.setdefault((entry.plan_op, entry.quant), []).append(entry)
    return Registry(
        database=database,
        operations=tuple(specs),
        by_registry={spec.name: spec for spec in specs},
        by_graph={spec.graph_op: spec for spec in specs if spec.graph_op is not None},
        by_plan={spec.plan_op: spec for spec in specs if spec.plan_op is not None},
        kernel_sources={source.name: source for source in sources},
        dispatch=tuple(entries),
        dispatch_by_key={key: tuple(found) for key, found in by_key.items()},
    )


def _named_database() -> str | None:
    """Return the file of the PerfDB the process names, or ``None`` when it names none.

    A process names a PerfDB by making it active or through ``SIMOPUS_PERFDB_DIR``; the
    PerfDB of that variable becomes the active one.
    """
    global _no_perfdb
    path = engine.active_path()
    if path is not None:
        return path
    environment = getenv(PERFDB_DIR_ENVIRONMENT, "")
    if not environment.strip():
        return None
    if _no_perfdb is not None and _no_perfdb[0] == environment:
        return None
    try:
        return engine.configure(None)
    except PerfDBLocationError as error:
        _no_perfdb = (environment, str(error))
        return None


def _no_perfdb_error() -> PerfDBLocationError:
    """Return the error of a lookup in a process that has no PerfDB to read."""
    environment = getenv(PERFDB_DIR_ENVIRONMENT, "")
    if _no_perfdb is not None and _no_perfdb[0] == environment:
        reason = _no_perfdb[1]
    else:
        reason = str(perfdb_error("no PerfDB directory was given"))
    return PerfDBLocationError(
        "The operation registry and the dispatch rows are read from a PerfDB, and this "
        "process has none.\n" + reason
    )


def current() -> Registry:
    """Return the registry of the PerfDB the process works with.

    Raises:
        PerfDBLocationError: the process names no PerfDB; the message says how to
            provide one.
        PerfDBFileError: the database holds no registry this SimOpus can read.
    """
    database = _named_database()
    if database is None:
        raise _no_perfdb_error()
    registry = _cache.get(database)
    if registry is not None:
        return registry
    with _lock:
        registry = _cache.get(database)
        if registry is None:
            registry = _load(database)
            _cache[database] = registry
        return registry


def clear_cache(database: str | os.PathLike[str] | None = None) -> None:
    """Drop the loaded registry of ``database``, or of every database.

    The next lookup reads the tables again. ``database`` is the database file.
    """
    global _no_perfdb
    with _lock:
        if database is None:
            _cache.clear()
            _no_perfdb = None
        else:
            _cache.pop(os.path.abspath(os.fspath(database)), None)


if TYPE_CHECKING:
    OP_SPECS: tuple[OpSpec, ...]
    REGISTRY_OPS: frozenset[str]
    NON_COLLECTED_GRAPH_OPS: frozenset[str]


def __getattr__(name: str) -> Any:
    if name == "OP_SPECS":
        return current().operations
    if name == "REGISTRY_OPS":
        return frozenset(current().by_registry)
    if name == "NON_COLLECTED_GRAPH_OPS":
        return non_collected_graph_ops()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def non_collected_graph_ops() -> frozenset[str]:
    """Graph ops that never produce a perf row (predict-only constants)."""
    return frozenset(
        str(spec.graph_op)
        for spec in current().operations
        if spec.graph_op is not None and not spec.collected
    )


def _lookup(table: Mapping[str, OpSpec], name: str, layer: str) -> OpSpec:
    try:
        return table[name]
    except KeyError:
        raise KeyError(
            f"unknown {layer} op {name!r} in the operation registry of "
            f"{current().database}; add it with simopus.sdk.perfdb.store.put_operation "
            f"(known {layer} ops: {sorted(table)})"
        ) from None


def validate_kernel_source(
    kernel_source: str,
    *,
    spec: OpSpec | None = None,
    backend: str | None = None,
) -> None:
    """Validate static source eligibility, without accepting execution or stored-data evidence.

    A kernel source is eligible when the PerfDB table ``kernel_source`` lists it with the
    kind of the operation (``OpSpec.kernel_source_kind``). Calls without an operation
    retain the library-only contract. Framework-module sources currently belong to the
    SGLang platform; callers must also enforce its dispatch row. Existing profiler
    components retain their trace/event labels, separate from libraries.
    """
    kind = "operator_library" if spec is None else spec.kernel_source_kind
    sources = current().kernel_sources
    known = sources.get(kernel_source) if isinstance(kernel_source, str) else None
    eligible = known is not None and known.kind == kind
    names = sorted(name for name, source in sources.items() if source.kind == kind)
    if spec is None or kind == "operator_library":
        if not eligible:
            raise ValueError(
                f"Invalid kernel_source {kernel_source!r}; expected one of: "
                f"{', '.join(names)}"
            )
    elif not eligible or backend != "sglang":
        raise ValueError(
            f"OpSpec {spec.name!r}: {kind} kernel_source must be "
            f"{' or '.join(repr(name) for name in names)} with backend='sglang', "
            f"got {kernel_source!r}, {backend!r}"
        )


def spec_by_registry(name: str) -> OpSpec:
    return _lookup(current().by_registry, name, "registry")


def spec_by_graph(name: str) -> OpSpec:
    return _lookup(current().by_graph, name, "op-graph")


def spec_by_plan_op(name: str) -> OpSpec:
    return _lookup(current().by_plan, name, "collect-plan")


def graph_to_registry(name: str) -> str:
    """Map a UMD op-graph name to its collector registry operation."""
    return spec_by_graph(name).name


def graph_to_dispatch(name: str) -> str:
    """UMD op-graph op name -> collect-plan / dispatch op key."""
    spec = spec_by_graph(name)
    if spec.plan_op is None:
        raise KeyError(
            f"op-graph op {name!r} has no collect-plan op key (not collectable)"
        )
    return spec.plan_op


def dispatch_to_registry(name: str) -> str:
    """Collect-plan / dispatch op name -> collector registry name."""
    spec = current().by_plan.get(name)
    if spec is not None:
        return spec.name
    return _lookup(current().by_registry, name, "collect-plan").name


def registry_to_dispatch(name: str) -> str:
    """Collector registry name -> collect-plan / dispatch op key."""
    spec = spec_by_registry(name)
    return spec.plan_op or spec.name


__all__ = [
    "Registry",
    "clear_cache",
    "current",
    "dispatch_to_registry",
    "graph_to_dispatch",
    "graph_to_registry",
    "non_collected_graph_ops",
    "registry_to_dispatch",
    "spec_by_graph",
    "spec_by_plan_op",
    "spec_by_registry",
    "validate_kernel_source",
]
