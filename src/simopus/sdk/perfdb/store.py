"""Read and write the active PerfDB through the mapped classes.

Every function opens its own short session on the active database
(:mod:`simopus.sdk.perfdb.engine`); callers pass rows, names and run ids, never a connection.

* a Collection stores its rows with :func:`insert`;
* a prediction reads the rows of the runs it names with :func:`prediction_rows`;
* calibration entries are read and written by key (:func:`calibration`,
  :func:`put_calibration`);
* the collect session registers and finishes a run (:func:`start_run`, :func:`finish_run`)
  and stores what its worker processes execute (:func:`add_run_workers`) and what they
  wrote (:func:`append_run_output`); the collect command stores the GPU checks around
  its Collections (:func:`add_run_gpu_check`);
* the operation registry and the dispatch rows are changed with :func:`put_operation`,
  :func:`put_kernel_source` and :func:`put_dispatch` (reading them is
  :mod:`simopus.sdk.perfdb.op_registry`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Table, delete, func, or_, select, update
from sqlalchemy import insert as sql_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from simopus.schema import SimOpusError
from simopus.sdk.perfdb.engine import session
from simopus.sdk.perfdb.schema.core import (
    Calibration,
    Gpu,
    Invocation,
    Run,
    RunGpuCheck,
    RunModel,
    RunWorker,
    Stack,
)
from simopus.sdk.perfdb.schema.derive import ROW_CLASSES, CollectionRow
from simopus.sdk.perfdb.schema.registry import (
    DispatchEntry,
    DispatchSource,
    KernelSource,
    OpExecMode,
    OpFixedField,
    OpQuantAlias,
    OpSpec,
    PlanField,
)
from simopus.sdk.perfdb.schema.registry import op as op_table
from simopus.sdk.perfdb.schema.types import TableBase

STACK_FIELDS = (
    "framework",
    "framework_build",
    "rocm",
    "pytorch",
    "aiter",
    "composable_kernel",
    "hipblaslt",
    "rccl",
    "amd_driver",
)


class PerfDBWriteError(SimOpusError, RuntimeError):
    """The PerfDB refused a write, or ``init_perfdb`` found a PerfDB it does not replace."""

    code = "perfdb_write_failed"


def utc_now() -> str:
    """Return the current UTC time as the PerfDB stores it.

    Example:
        ``"2026-11-24T08:15:30.123456Z"``
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def utc_text(moment: datetime | str) -> str:
    """Convert a time (aware ``datetime`` or ISO-8601 text) to the stored UTC text.

    Example:
        ``utc_text("2026-08-15T13:11:02.109976+00:00")`` -> ``"2026-08-15T13:11:02.109976Z"``

    Raises:
        PerfDBWriteError: the time is not ISO-8601 text or has no time zone.
    """
    if isinstance(moment, str):
        try:
            moment = datetime.fromisoformat(moment.replace("Z", "+00:00"))
        except ValueError as exc:
            raise PerfDBWriteError(f"time {moment!r} is not ISO-8601 text") from exc
    if moment.tzinfo is None:
        raise PerfDBWriteError(f"time {moment!r} has no time zone")
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ------------------------------------------------------------------------------- rows


def insert(rows: Iterable[Any]) -> int:
    """Store row objects through their collection views and return how many were stored.

    The rows of one call are stored together or not at all. A row the database refuses
    (a point measured twice in the run, a run-level value that differs within the run)
    raises :class:`PerfDBWriteError`.

    Example:
        ``insert([Gemm(run_id=7, kernel_source="hipblaslt", quant="bfloat16",
        exec_mode="eager", m=1, n=1024, k=1024, latency_ms=0.021)])`` -> ``1``
    """
    batch = list(rows)
    if not batch:
        return 0
    try:
        with session() as db:
            db.add_all(batch)
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(f"cannot store rows: {exc.__cause__ or exc}") from exc
    return len(batch)


def prediction_rows(
    source: type[CollectionRow] | str, run_ids: Iterable[int], **equals: Any
) -> list[Any]:
    """Return the rows a prediction reads from the completed runs among ``run_ids``.

    ``source`` is a row class or a row name. The rows have the columns of
    ``prediction_columns`` of the row class and come in a fixed order (by their columns).
    A point that several of the runs measured (``prediction_key``) is answered by the run
    that ended last, and within it by the last start of the target. ``equals`` restricts columns to values.

    Example:
        ``prediction_rows(Gemm, [57], quant="bfloat16")[0].latency_ms``
    """
    row_class = ROW_CLASSES[source] if isinstance(source, str) else source
    names = row_class.prediction_columns
    if not names:
        raise ValueError(f"no prediction reads the rows of {row_class.__row__}")
    view = row_class.__table__
    runs = _table(Run)
    measured = (
        select(*[view.c[name].label(name) for name in names])
        .select_from(view.join(runs, runs.c.run_id == view.c.run_id))
        .where(runs.c.status == "completed", view.c.run_id.in_(list(run_ids)))
    )
    if row_class.prediction_key is None:
        rows = measured.subquery()
        statement = select(rows)
    else:
        rows = measured.add_columns(
            func.row_number()
            .over(
                partition_by=[view.c[name] for name in row_class.prediction_key],
                order_by=[
                    runs.c.ended_at.desc(),
                    runs.c.run_id.desc(),
                    # Within a run, the last start of the target that measured the point.
                    *[view.c[c.name].desc() for c in row_class.columns_of("start")],
                ],
            )
            .label("recency")
        ).subquery()
        statement = select(*[rows.c[name] for name in names]).where(rows.c.recency == 1)
    for name, wanted in equals.items():
        statement = statement.where(rows.c[name] == wanted)
    statement = statement.order_by(
        *[rows.c[name] for name in names if name not in ("requests", "capture_sizes")]
    )
    with session() as db:
        return list(db.execute(statement).all())


def run_rows(row_class: type[CollectionRow], run_id: int) -> list[Any]:
    """Return the rows one run stored, as objects of ``row_class``."""
    with session() as db:
        found = db.scalars(select(row_class).where(row_class.run_id == run_id)).all()
        db.expunge_all()
        return list(found)


def count_run_rows(run_id: int) -> dict[str, int]:
    """Return ``{row name: rows}`` of what one run stored, leaving out empty row classes."""
    counts: dict[str, int] = {}
    with session() as db:
        for name, row_class in ROW_CLASSES.items():
            found = db.scalar(
                select(func.count())
                .select_from(row_class)
                .where(row_class.run_id == run_id)
            )
            if found:
                counts[name] = int(found)
    return counts


# -------------------------------------------------------------------------- calibration


def calibration_text(name: str) -> str | None:
    """Return the stored JSON text of one calibration entry, or ``None``."""
    with session() as db:
        return db.scalar(select(Calibration.value).where(Calibration.name == name))


def calibration(name: str) -> Any | None:
    """Return the value of one calibration entry, or ``None`` when there is none.

    Example:
        ``calibration("pipeline_bubble/72")`` ->
        ``{"pp_bubble_per_extra_rank": 0.081054, "pp_bubble_source": "..."}``
    """
    text = calibration_text(name)
    return None if text is None else json.loads(text)


def _merge(row: Any, what: str) -> None:
    """Store ``row``, replacing the row of the same key."""
    try:
        with session() as db:
            db.merge(row)
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot store the {what}: {exc.__cause__ or exc}"
        ) from exc


def put_calibration(name: str, value: Any) -> None:
    """Store one calibration entry; an entry of the same name is replaced."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    _merge(Calibration(name=name, value=text), f"calibration entry {name}")


def calibration_names(prefix: str = "") -> list[str]:
    """Return the names of the calibration entries that start with ``prefix``, sorted."""
    with session() as db:
        return list(
            db.scalars(
                select(Calibration.name)
                .where(Calibration.name.startswith(prefix, autoescape=True))
                .order_by(Calibration.name)
            )
        )


# ----------------------------------------------------------------------------- metadata


def gpu_names() -> list[str]:
    """Return the GPUs the database describes, sorted."""
    with session() as db:
        return list(db.scalars(select(Gpu.name).order_by(Gpu.name)))


def gpu_description(gpu: str) -> dict[str, Any] | None:
    """Return the hardware description of one GPU, or ``None`` for an unknown GPU.

    Example:
        ``{"gpu": {"name": "mi355x", "matrix_flops_per_second": {"bf16": 2500000000000000, ...}, ...},
        "node": {"num_gpus_per_node": 8, "intra_node_link": "xgmi", ...}}``
    """
    with session() as db:
        text = db.scalar(select(Gpu.description).where(Gpu.name == gpu))
    return None if text is None else json.loads(text)


def put_gpu(gpu: str, description: Mapping[str, Any] | str) -> None:
    """Store or replace the hardware description of one GPU (a mapping or its JSON text)."""
    document = json.loads(description) if isinstance(description, str) else description
    if not isinstance(document, Mapping):
        raise PerfDBWriteError(f"hardware description of {gpu} must be a JSON object")
    text = json.dumps(document, sort_keys=True, separators=(",", ":"))
    _merge(Gpu(name=gpu, description=text), f"hardware description of {gpu}")


# ------------------------------------------------------ operation registry and dispatch


def _registry_changed() -> None:
    """Drop the registry objects the process loaded from the active database."""
    from simopus.sdk.perfdb import engine, op_registry

    path = engine.active_path()
    if path is not None:
        op_registry.clear_cache(path)


def put_kernel_source(
    name: str,
    kind: str = "operator_library",
    env: Mapping[str, str] | None = None,
) -> None:
    """Store or replace one value of ``kernel_source``.

    ``kind`` is what the name stands for (``operator_library``, ``framework_module`` or
    ``profiler_component``). ``env`` is the environment that routes SGLang to the source
    during collection, ``{}`` when nothing has to be set; ``None`` is a source dispatch
    cannot select.

    Example:
        ``put_kernel_source("hipblaslt", env={"SGLANG_USE_AITER": "0"})``
    """
    _merge(
        KernelSource(name=name, kind=kind, env=None if env is None else dict(env)),
        f"kernel source {name}",
    )
    _registry_changed()


def _operation_children(spec: OpSpec) -> list[tuple[Table, list[dict[str, Any]]]]:
    """Return the rows of ``spec``'s child tables, each with the operation's name."""
    name = spec.name
    return [
        (
            _table(PlanField),
            [
                {
                    "op": name,
                    "position": position,
                    "name": field.name,
                    "value_type": field.value_type,
                    "required": field.required,
                    "default_value": field.default_value,
                    "override_value": field.override_value,
                    "in_query_key": field.in_query_key,
                    "in_identity": field.in_identity,
                    "in_token_count": field.in_token_count,
                }
                for position, field in enumerate(spec.fields)
            ],
        ),
        (
            _table(OpExecMode),
            [
                {"op": name, "position": position, "exec_mode": mode.exec_mode}
                for position, mode in enumerate(spec.exec_modes)
            ],
        ),
        (
            _table(OpQuantAlias),
            [
                {
                    "op": name,
                    "position": position,
                    "quant": alias.quant,
                    "dispatch_quant": alias.dispatch_quant,
                }
                for position, alias in enumerate(spec.quant_aliases)
            ],
        ),
        (
            _table(OpFixedField),
            [
                {
                    "op": name,
                    "role": field.role,
                    "position": field.position,
                    "name": field.name,
                    "value": field.value,
                }
                for field in spec.fixed_fields
            ],
        ),
    ]


def _table(mapped: type[TableBase]) -> Table:
    table = mapped.__table__
    assert isinstance(table, Table)
    return table


def put_operation(spec: OpSpec) -> None:
    """Store one operation with its plan fields, replacing the operation of that name.

    ``spec`` is an :class:`~simopus.sdk.perfdb.schema.registry.OpSpec` built for the
    purpose; it is not attached to the database and may be discarded afterwards. The
    dispatch rows of an operation that is replaced stay as they are.

    Raises:
        PerfDBWriteError: the database refuses the operation, for example a second
            operation of the same plan name, or rows declared for an operation that is
            not collected.

    Example::

        put_operation(OpSpec(
            "ffn_module", graph_op="ffn_module", plan_op="ffn_module",
            collected=True, row_name="ffn_block",
            row_filter=(("kernel_source", "sglang"),),
            plan_fields=(
                PlanField("num_tokens", "int"), PlanField("hidden_size", "int"),
                PlanField("intermediate_size", "int"), PlanField("tp_size", "int"),
                PlanField("quant", "str"), PlanField("exec_mode", "str")),
            token_fields=("num_tokens",), plan_exec_modes=("eager", "cuda_graph"),
            kernel_source_kind="framework_module"))
    """
    values = {
        "graph_op": spec.graph_op,
        "plan_op": spec.plan_op,
        "collected": spec.collected,
        "row_name": spec.row_name,
        "kernel_source_kind": spec.kernel_source_kind,
        "dispatch_exempt_reason": spec.dispatch_exempt_reason,
        "dispatch_quant": spec.dispatch_quant,
    }
    children = _operation_children(spec)
    key = op_table.c.name == spec.name
    try:
        with session() as db:
            for table, _rows in children:
                db.execute(delete(table).where(table.c.op == spec.name))
            if db.scalar(select(func.count()).select_from(op_table).where(key)):
                db.execute(update(op_table).where(key).values(**values))
            else:
                db.execute(sql_insert(op_table).values(name=spec.name, **values))
            for table, rows in children:
                if rows:
                    db.execute(sql_insert(table), rows)
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot store the operation {spec.name}: {exc.__cause__ or exc}"
        ) from exc
    _registry_changed()


def delete_operation(name: str) -> bool:
    """Remove one operation and its plan fields; return whether it existed.

    Raises:
        PerfDBWriteError: dispatch rows still name the operation.
    """
    try:
        with session() as db:
            for mapped in (
                PlanField,
                OpExecMode,
                OpQuantAlias,
                OpFixedField,
            ):
                table = _table(mapped)
                db.execute(delete(table).where(table.c.op == name))
            removed = len(
                db.execute(
                    delete(op_table)
                    .where(op_table.c.name == name)
                    .returning(op_table.c.name)
                ).all()
            )
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot remove the operation {name}: {exc.__cause__ or exc}"
        ) from exc
    _registry_changed()
    return bool(removed)


def _dispatch_identity(
    db: Any, op: str, quant: str, exec_mode: str | None
) -> tuple[str, Any]:
    """Return the registry name of ``op`` and the condition that selects its row."""
    registry = db.scalar(
        select(op_table.c.name).where(
            or_(op_table.c.plan_op == op, op_table.c.name == op)
        )
    )
    if registry is None:
        raise PerfDBWriteError(f"no operation {op!r} is registered")
    table = _table(DispatchEntry)
    mode = (
        table.c.exec_mode.is_(None)
        if exec_mode is None
        else table.c.exec_mode == exec_mode
    )
    return str(registry), ((table.c.op == registry) & (table.c.quant == quant) & mode)


def _remove_dispatch(db: Any, condition: Any) -> int:
    table = _table(DispatchEntry)
    ids = list(db.scalars(select(table.c.dispatch_id).where(condition)))
    if ids:
        sources = _table(DispatchSource)
        db.execute(delete(sources).where(sources.c.dispatch_id.in_(ids)))
        db.execute(delete(table).where(table.c.dispatch_id.in_(ids)))
    return len(ids)


def put_dispatch(
    *,
    op: str,
    quant: str,
    collect_kernel_sources: Iterable[str],
    default_kernel_source: str | None = None,
    exec_mode: str | None = None,
) -> None:
    """Store one dispatch row, replacing the row of the same identity.

    ``op`` is the plan name (or the registry name) of the operation.
    ``collect_kernel_sources`` are the sources a collection sweeps, in order;
    ``default_kernel_source`` is the one a prediction reads by default (the first source
    when omitted). ``exec_mode`` restricts the row to ``eager`` or ``cuda_graph``.

    Raises:
        PerfDBWriteError: the operation is not registered, or the database refuses the
            row: a source that does not exist, has no routing environment or is of
            another kind than the operation, or a default that is not among the sources.

    Example::

        put_dispatch(op="gemm", quant="bfloat16",
                     collect_kernel_sources=["aiter", "hipblaslt"])
    """
    sources = list(collect_kernel_sources)
    if default_kernel_source is None:
        # A row without sources names none and is refused by the database.
        default_kernel_source = sources[0] if sources else ""
    try:
        with session() as db:
            registry, condition = _dispatch_identity(db, op, quant, exec_mode)
            _remove_dispatch(db, condition)
            table = _table(DispatchEntry)
            dispatch_id = db.scalar(
                sql_insert(table)
                .values(
                    op=registry,
                    quant=quant,
                    exec_mode=exec_mode,
                    default_kernel_source=default_kernel_source,
                )
                .returning(table.c.dispatch_id)
            )
            if sources:
                db.execute(
                    sql_insert(_table(DispatchSource)),
                    [
                        {
                            "dispatch_id": dispatch_id,
                            "position": position,
                            "kernel_source": source,
                        }
                        for position, source in enumerate(sources)
                    ],
                )
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot store the dispatch row of {op}: {exc.__cause__ or exc}"
        ) from exc
    _registry_changed()


def delete_dispatch(*, op: str, quant: str, exec_mode: str | None = None) -> bool:
    """Remove the dispatch row of one identity; return whether it existed."""
    try:
        with session() as db:
            _registry, condition = _dispatch_identity(db, op, quant, exec_mode)
            removed = _remove_dispatch(db, condition)
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot remove the dispatch row of {op}: {exc.__cause__ or exc}"
        ) from exc
    _registry_changed()
    return bool(removed)


# ---------------------------------------------------------------------------------- runs


def completed_runs(run_ids: Iterable[int] | None = None) -> list[dict[str, Any]]:
    """Return the completed runs, the one that ended first first.

    ``run_ids`` keeps the runs of those ids only. Each run is ``{"run_id", "gpu",
    "started_at", "ended_at", "stack"}``, and ``stack`` holds the values of
    :data:`STACK_FIELDS`.

    Example:
        ``completed_runs([57])`` -> ``[{"run_id": 57, "gpu": "mi355x",
        "started_at": "2026-11-22T20:11:20.123456Z", "ended_at": "2026-11-22T20:17:51.654321Z",
        "stack": {"framework": "sglang", "framework_build": "0.5.22.dev20261021+g2815eed49c",
        "rocm": "10.0.0", ...}}]``
    """
    statement = (
        select(Run, Stack)
        .join(Stack, Stack.stack_id == Run.stack_id)
        .where(Run.status == "completed")
        .order_by(Run.ended_at, Run.run_id)
    )
    if run_ids is not None:
        statement = statement.where(Run.run_id.in_(list(run_ids)))
    with session() as db:
        return [
            {
                "run_id": found.run_id,
                "gpu": found.gpu,
                "started_at": found.started_at,
                "ended_at": found.ended_at,
                "stack": {name: getattr(stack, name) for name in STACK_FIELDS},
            }
            for found, stack in db.execute(statement)
        ]


def runs_started_in(minute: str) -> list[int]:
    """Return the ids of the completed runs that started in one minute (UTC), sorted.

    A run is named outside the database by the time its collection started.

    Example:
        ``runs_started_in("2026-10-20T04:35Z")`` -> ``[85]``
    """
    with session() as db:
        return list(
            db.scalars(
                select(Run.run_id)
                .where(
                    Run.status == "completed",
                    Run.started_at.startswith(minute.removesuffix("Z") + ":"),
                )
                .order_by(Run.run_id)
            )
        )


def run_models(run_ids: Iterable[int]) -> list[str]:
    """Return the models that the runs of ``run_ids`` measured, sorted."""
    with session() as db:
        return list(
            db.scalars(
                select(RunModel.model_path)
                .where(RunModel.run_id.in_(list(run_ids)))
                .distinct()
                .order_by(RunModel.model_path)
            )
        )


def run(run_id: int) -> dict[str, Any] | None:
    """Return one run, or ``None``.

    Example:
        ``{"run_id": 7, "gpu": "mi355x", "status": "completed",
        "started_at": "2026-11-22T20:11:20.123456Z", "ended_at": "...", "stack_id": 3,
        "invocation_id": 2}``
    """
    with session() as db:
        found = db.get(Run, run_id)
        if found is None:
            return None
        return {
            "run_id": found.run_id,
            "gpu": found.gpu,
            "status": found.status,
            "started_at": found.started_at,
            "ended_at": found.ended_at,
            "stack_id": found.stack_id,
            "invocation_id": found.invocation_id,
        }


def start_run(
    gpu: str,
    *,
    model: str | None = None,
    invocation_id: int | None = None,
    started_at: str | None = None,
) -> int:
    """Register a running run on ``gpu`` and return its id.

    ``model`` is the model the collection is for, when it is for one: the run belongs to
    it also when it stores rows of no model-specific CollectionAdapter. ``invocation_id``
    is the collect command the run belongs to (:func:`start_invocation`).

    A run is one collection: every Collection of one ``collect`` call stores its rows
    under it. The GPU must be described in the database (:func:`put_gpu` adds a
    description).
    """
    try:
        with session() as db:
            if db.get(Gpu, gpu) is None:
                raise PerfDBWriteError(
                    f"GPU {gpu!r} is not described in the PerfDB; add its hardware "
                    "description with store.put_gpu"
                )
            new = Run(
                gpu=gpu,
                status="running",
                started_at=started_at or utc_now(),
                invocation_id=invocation_id,
            )
            db.add(new)
            if model is not None:
                db.flush()
                db.add(RunModel(run_id=new.run_id, model_path=model))
            db.commit()
            return int(new.run_id)
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot register a run: {exc.__cause__ or exc}"
        ) from exc


def stack_id(stack: Mapping[str, Any]) -> int:
    """Return the id of a software stack, storing it when it is new.

    ``stack`` gives the values of :data:`STACK_FIELDS`; ``pytorch`` and ``amd_driver`` may
    be missing.
    """
    try:
        with session() as db:
            identifier = _stack_id(db, stack)
            db.commit()
            return identifier
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot store the software stack: {exc.__cause__ or exc}"
        ) from exc


def _stack_id(db: Session, stack: Mapping[str, Any]) -> int:
    # Reserve the SQLite writer before looking up the probe: simultaneous workers
    # that report the same new stack must receive the same id, including NULL fields.
    db.connection().exec_driver_sql("BEGIN IMMEDIATE")
    values = {name: stack.get(name) for name in STACK_FIELDS}
    found = db.scalar(select(Stack.stack_id).filter_by(**values).limit(1))
    if found is not None:
        return found
    row = Stack(**values)
    db.add(row)
    db.flush()
    return row.stack_id


def _require_run(db: Any, run_id: int) -> None:
    if db.get(Run, run_id) is None:
        raise PerfDBWriteError(f"run {run_id} is not registered")


def set_run_stack(run_id: int, stack: Mapping[str, Any]) -> None:
    """Record the stack of the run's first worker. All workers must measure that stack."""
    try:
        with session() as db:
            identifier = _stack_id(db, stack)
            updated = db.scalar(
                update(Run)
                .where(
                    Run.run_id == run_id,
                    or_(Run.stack_id.is_(None), Run.stack_id == identifier),
                )
                .values(stack_id=identifier)
                .returning(Run.run_id)
            )
            if updated is None:
                _require_run(db, run_id)
                raise PerfDBWriteError(
                    f"run {run_id} already recorded a different software stack"
                )
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot record the stack of run {run_id}: {exc.__cause__ or exc}"
        ) from exc


def finish_run(
    run_id: int, status: str = "completed", ended_at: str | None = None
) -> None:
    """End a run. A completed run must have its stack recorded."""
    try:
        with session() as db:
            _require_run(db, run_id)
            db.execute(
                update(Run)
                .where(Run.run_id == run_id)
                .values(status=status, ended_at=ended_at or utc_now())
            )
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot end run {run_id}: {exc.__cause__ or exc}"
        ) from exc


def append_run_output(run_id: int, *, stdout: str = "", stderr: str = "") -> None:
    """Add what worker processes of a run wrote to the ``stdout`` and ``stderr`` it holds.

    The text follows what the run holds already; an empty text leaves its column as it
    is. The session calls this once for the workers it followed together, when they
    have ended.

    Example:
        ``append_run_output(7, stderr="==> generic/calibration <==\nINFO ...\n")``
    """
    added = {"stdout": stdout, "stderr": stderr}
    values = {
        name: func.coalesce(getattr(Run, name), "").concat(text)
        for name, text in added.items()
        if text
    }
    if not values:
        return
    try:
        with session() as db:
            _require_run(db, run_id)
            db.execute(update(Run).where(Run.run_id == run_id).values(**values))
            db.commit()
    # A text of more than 2 GiB is refused by the SQLite module of Python itself, with
    # an OverflowError that SQLAlchemy passes on as it is.
    except (SQLAlchemyError, OverflowError) as exc:
        raise PerfDBWriteError(
            f"cannot store the output of run {run_id}: {exc.__cause__ or exc}"
        ) from exc


def run_output(run_id: int) -> dict[str, str | None] | None:
    """Return what the worker processes of a run wrote, or ``None`` for no such run.

    Example:
        ``{"stdout": None, "stderr": "==> generic/calibration <==\nINFO ...\n"}`` for a
        run whose worker wrote to standard error only; a run no process wrote in holds
        ``None`` for both.
    """
    with session() as db:
        found = db.execute(
            select(Run.stdout, Run.stderr).where(Run.run_id == run_id)
        ).one_or_none()
        if found is None:
            return None
        return {"stdout": found.stdout, "stderr": found.stderr}


def add_run_gpu_check(run_id: int, check: Mapping[str, Any]) -> None:
    """Store one GPU check of a run, after those it holds.

    ``check`` gives the columns of ``run_gpu_check`` besides the run and the position:
    ``command`` (a list) and, as far as the check got, ``exit_status``, ``num_gpus``,
    ``gpus_idle``, ``error`` and ``output``.

    Example:
        ``add_run_gpu_check(7, {"command": ["rocm-smi", "--showpids"], "exit_status": 0,
        "num_gpus": 8, "gpus_idle": True, "output": "..."})`` on a run without a check
        stores the check with ``position`` 0.
    """
    command = check.get("command")
    if not isinstance(command, (list, tuple)):
        raise PerfDBWriteError(
            f"the command of a GPU check is a list of arguments, not {command!r}"
        )
    values = {"output": "", **check, "command": json.dumps(command)}
    # One statement counts the checks of the run and stores the next one.
    held = (
        select(func.count())
        .select_from(RunGpuCheck)
        .where(RunGpuCheck.run_id == run_id)
        .scalar_subquery()
    )
    try:
        with session() as db:
            _require_run(db, run_id)
            db.execute(
                sql_insert(RunGpuCheck).values(run_id=run_id, position=held, **values)
            )
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot store a GPU check of run {run_id}: {exc.__cause__ or exc}"
        ) from exc


def run_gpu_checks(run_id: int) -> list[dict[str, Any]]:
    """Return the GPU checks of a run in the order they were made.

    Example of one check:
        ``{"position": 0, "command": ["rocm-smi", "--showpids"], "exit_status": 0,
        "num_gpus": 8, "gpus_idle": True, "error": None, "output": "..."}``
    """
    with session() as db:
        return [
            {
                "position": check.position,
                "command": json.loads(check.command),
                "exit_status": check.exit_status,
                "num_gpus": check.num_gpus,
                "gpus_idle": check.gpus_idle,
                "error": check.error,
                "output": check.output,
            }
            for check in db.scalars(
                select(RunGpuCheck)
                .where(RunGpuCheck.run_id == run_id)
                .order_by(RunGpuCheck.position)
            )
        ]


def add_run_workers(run_id: int, specs: Sequence[Mapping[str, Any]]) -> None:
    """Store what worker processes of a run execute, after the workers the run holds.

    ``specs`` are their unit specifications: the first gets the ``position`` that
    follows the workers the run holds, the others follow it in the order of ``specs``.
    Calls that write one run concurrently get places of their own. The collect session
    calls this before it starts the workers it follows together.

    Example:
        ``add_run_workers(7, [{"collection": "gemm", "shard_index": 0, ...},
        {"collection": "gemm", "shard_index": 1, ...}])`` on a run without a worker:
        the run holds the workers 0 and 1.
    """
    stored = (
        select(func.count())
        .select_from(RunWorker)
        .where(RunWorker.run_id == run_id)
        .scalar_subquery()
    )
    try:
        with session() as db:
            _require_run(db, run_id)
            for spec in specs:
                # One statement counts the workers of the run and stores the next one.
                db.execute(
                    sql_insert(RunWorker).values(
                        run_id=run_id, position=stored, spec=json.dumps(spec)
                    )
                )
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot store the workers of run {run_id}: {exc.__cause__ or exc}"
        ) from exc


def run_workers(run_id: int) -> list[dict[str, Any]]:
    """Return what the worker processes of a run execute, in the order of ``position``.

    Example of one worker:
        ``{"collection_adapter": "generic", "collection": "gemm", "shard_index": 1,
        "num_shards": 2, "device": 1, ...}``
    """
    with session() as db:
        return [
            json.loads(spec)
            for spec in db.scalars(
                select(RunWorker.spec)
                .where(RunWorker.run_id == run_id)
                .order_by(RunWorker.position)
            )
        ]


def bind_run_model(run_id: int, model: str) -> None:
    """Bind a run to the model it collects for, before anything is measured.

    A run without a model is bound to ``model``; a run of ``model`` stays as it is.

    Raises:
        PerfDBWriteError: the run belongs to another model, or is not registered.
    """
    try:
        with session() as db:
            _require_run(db, run_id)
            db.execute(
                sqlite_insert(RunModel)
                .values(run_id=run_id, model_path=model)
                .on_conflict_do_nothing()
            )
            bound = db.get(RunModel, run_id)
            if bound is None or bound.model_path != model:
                raise PerfDBWriteError(
                    f"run {run_id} belongs to {bound.model_path if bound else None!r}, "
                    f"not to {model!r}"
                )
            db.commit()
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot bind run {run_id} to {model!r}: {exc.__cause__ or exc}"
        ) from exc


def allocate_starts(run_id: int, count: int) -> int:
    """Give ``count`` starts of a target the next places of a run; return the first.

    Calls that write one run concurrently get disjoint places.

    Example:
        ``allocate_starts(7, 3)`` on a new run -> ``0``; the next call -> ``3``.
    """
    try:
        with session() as db:
            first = db.scalar(
                update(Run)
                .where(Run.run_id == run_id)
                .values(num_starts=Run.num_starts + count)
                .returning(Run.num_starts - count)
            )
            if first is None:
                _require_run(db, run_id)
                raise PerfDBWriteError(f"run {run_id} is not registered")
            db.commit()
            return int(first)
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot give run {run_id} places of starts: {exc.__cause__ or exc}"
        ) from exc


def start_invocation(
    command: Iterable[str],
    *,
    plan: Mapping[str, Any] | None = None,
    image: str | None = None,
    source_revision: str | None = None,
    started_at: str | None = None,
) -> int:
    """Store one collect command with the complete plan it executes; return its id.

    ``image`` is the runtime image the command measures in and ``source_revision`` the
    Git commit of the SimOpus that runs it, when the command can tell.
    """
    try:
        with session() as db:
            row = Invocation(
                started_at=started_at or utc_now(),
                command=json.dumps(list(command)),
                plan=None if plan is None else json.dumps(plan, sort_keys=True),
                image=image,
                source_revision=source_revision,
            )
            db.add(row)
            db.commit()
            return int(row.invocation_id)
    except SQLAlchemyError as exc:
        raise PerfDBWriteError(
            f"cannot store the collect command: {exc.__cause__ or exc}"
        ) from exc


def invocation(invocation_id: int) -> dict[str, Any] | None:
    """Return one collect command, with ``command`` and ``plan`` decoded, or ``None``."""
    with session() as db:
        row = db.get(Invocation, invocation_id)
        if row is None:
            return None
        return {
            "invocation_id": row.invocation_id,
            "started_at": row.started_at,
            "command": json.loads(row.command),
            "plan": None if row.plan is None else json.loads(row.plan),
            "image": row.image,
            "source_revision": row.source_revision,
        }


def count_performance_rows() -> dict[str, int]:
    """Return ``{table: rows}`` of the tables that hold performance data and are not empty."""
    from sqlalchemy import text

    from simopus.sdk.perfdb.schema.ddl import performance_tables

    counts: dict[str, int] = {}
    with session() as db:
        for name in performance_tables():
            found = db.execute(text(f"SELECT count(*) FROM {name}")).scalar()
            if found:
                counts[name] = int(found)
    return counts


__all__ = [
    "add_run_gpu_check",
    "add_run_workers",
    "allocate_starts",
    "append_run_output",
    "bind_run_model",
    "STACK_FIELDS",
    "PerfDBWriteError",
    "calibration",
    "calibration_names",
    "calibration_text",
    "completed_runs",
    "count_performance_rows",
    "count_run_rows",
    "finish_run",
    "gpu_description",
    "gpu_names",
    "insert",
    "prediction_rows",
    "put_calibration",
    "put_gpu",
    "run",
    "run_gpu_checks",
    "run_models",
    "run_output",
    "run_rows",
    "run_workers",
    "runs_started_in",
    "set_run_stack",
    "start_invocation",
    "start_run",
    "stack_id",
    "utc_now",
    "utc_text",
]
