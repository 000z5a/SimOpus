"""Check and summarize a PerfDB file."""

from __future__ import annotations

import os
from typing import Any

from sqlalchemy import CTE, Subquery, func, literal, select, text, union, union_all
from sqlalchemy.exc import SQLAlchemyError

from simopus.sdk.perfdb import engine, store
from simopus.sdk.perfdb.calibration import calibrated_models_by_run
from simopus.sdk.perfdb.files import PerfDBFileError
from simopus.sdk.perfdb.location import resolve_perfdb_dir
from simopus.sdk.perfdb.dspark_segment import OP as SEGMENT_OP
from simopus.sdk.perfdb.schema import DsparkSegmentDecode, DsparkSegmentPrefill
from simopus.sdk.perfdb.schema.core import Run, RunModel, Stack
from simopus.sdk.perfdb.schema.derive import ROW_CLASSES
from simopus.sdk.perfdb.schema.registry import KernelSource
from simopus.sdk.perfdb.schema.types import APPLICATION_ID, SCHEMA_VERSION


def check_perfdb(path: str | os.PathLike[str]) -> None:
    """Check that ``path`` is a readable SimOpus PerfDB with an intact structure.

    The file must have the application id and schema version of this SimOpus, pass
    SQLite's integrity and foreign-key checks and hold a completed collection run.

    Raises:
        PerfDBFileError: the file is not a usable PerfDB.
        PerfDBLocationError: ``path`` holds no database file.
    """
    try:
        with engine.use_database(path) as database:
            with engine.session() as db:
                application = db.execute(text("PRAGMA application_id")).scalar()
                version = db.execute(text("PRAGMA user_version")).scalar()
                if application != APPLICATION_ID or version != SCHEMA_VERSION:
                    raise PerfDBFileError(
                        f"{database}: not a SimOpus PerfDB of schema version {SCHEMA_VERSION}"
                    )
                integrity = db.execute(text("PRAGMA integrity_check")).scalar()
                violations = db.execute(text("PRAGMA foreign_key_check")).all()
            if integrity != "ok":
                raise PerfDBFileError(
                    f"{database}: integrity_check failed: {integrity}"
                )
            if violations:
                raise PerfDBFileError(
                    f"{database}: {len(violations)} foreign key violations"
                )
            if not store.completed_runs():
                raise PerfDBFileError(
                    f"{database}: the PerfDB has no completed collection run"
                )
    except SQLAlchemyError as exc:
        raise PerfDBFileError(f"{path}: {exc.__cause__ or exc}") from exc


def describe_registry(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Return the operation registry and the dispatch rows of a PerfDB as plain data.

    The result is what a reviewer compares between two versions of a PerfDB file, whose
    bytes have no readable difference: ``kernel_sources`` by name, ``operations`` by
    registry name with their plan fields, and ``dispatch`` in row order. The file is
    made the active PerfDB.

    Example of one entry of each list::

        {"name": "aiter", "kind": "operator_library",
         "env": {"SGLANG_USE_AITER": "1", "SGLANG_USE_AITER_FP8_PER_TOKEN": "1"}}

        {"name": "attn_prefill", "graph_op": "attn_prefill", "plan_op": "attn_prefill",
         "collected": True, "row_name": "attn",
         "row_filter": [["phase", "prefill"], ["prefix_len", 0]], "row_constants": [],
         "kernel_source_kind": "operator_library", "dispatch_routed": True,
         "dispatch_exempt_reason": "", "dispatch_quant": "bfloat16",
         "dispatch_quant_aliases": [], "plan_exec_modes": [],
         "plan_fields": [{"name": "batch_size", "value_type": "int", "required": True,
                          "default_value": None, "override_value": None,
                          "in_query_key": True, "in_identity": True,
                          "in_token_count": True}, ...]}

        {"op": "attn_prefill", "quant": "bfloat16", "exec_mode": None,
         "default_kernel_source": "aiter", "collect_kernel_sources": ["aiter", "triton"]}
    """
    from simopus.sdk.perfdb import op_registry

    engine.configure(path)
    registry = op_registry.current()
    return {
        "database": registry.database,
        "kernel_sources": [
            {"name": source.name, "kind": source.kind, "env": source.env}
            for source in registry.kernel_sources.values()
        ],
        "operations": [
            {
                "name": spec.name,
                "graph_op": spec.graph_op,
                "plan_op": spec.plan_op,
                "collected": spec.collected,
                "row_name": spec.row_name,
                "row_filter": [list(pair) for pair in spec.row_filter],
                "row_constants": [list(pair) for pair in spec.row_constants],
                "kernel_source_kind": spec.kernel_source_kind,
                "dispatch_routed": spec.dispatch_routed,
                "dispatch_exempt_reason": spec.dispatch_exempt_reason,
                "dispatch_quant": spec.dispatch_quant,
                "dispatch_quant_aliases": [
                    list(pair) for pair in spec.dispatch_quant_aliases
                ],
                "plan_exec_modes": list(spec.plan_exec_modes),
                "plan_fields": [
                    {
                        "name": field.name,
                        "value_type": field.value_type,
                        "required": field.required,
                        "default_value": field.default_value,
                        "override_value": field.override_value,
                        "in_query_key": field.in_query_key,
                        "in_identity": field.in_identity,
                        "in_token_count": field.in_token_count,
                    }
                    for field in spec.plan_fields
                ],
            }
            for spec in registry.operations
        ],
        "dispatch": [
            {
                "op": entry.plan_op,
                "quant": entry.quant,
                "exec_mode": entry.exec_mode,
                "default_kernel_source": entry.default_kernel_source,
                "collect_kernel_sources": list(entry.collect_kernel_sources),
            }
            for entry in registry.dispatch
        ],
    }


def _measured_ops(runs: CTE) -> Subquery:
    """Select distinct (run_id, op) pairs from the measurements of the selected runs."""
    from simopus.sdk.perfdb.op_registry import current

    pairs = []
    for spec in current().operations:
        if spec.row_name is None:
            continue
        row = ROW_CLASSES[spec.row_name]
        match = (
            select(1)
            .select_from(row)
            .filter_by(**dict(spec.row_filter))
            .where(row.run_id == runs.c.run_id)
        )
        if "kernel_source" in row.__table__.c:
            other_sources = select(KernelSource.name).where(
                KernelSource.kind != spec.kernel_source_kind
            )
            match = match.where(row.__table__.c.kernel_source.not_in(other_sources))
        pairs.append(
            select(runs.c.run_id, literal(spec.name).label("op")).where(match.exists())
        )

    # The registry names no row class for the operation of the DSpark segments: its rows
    # are those of these two classes.
    for row in (DsparkSegmentPrefill, DsparkSegmentDecode):
        pairs.append(
            select(row.run_id, literal(SEGMENT_OP).label("op")).join(
                runs, runs.c.run_id == row.run_id
            )
        )
    return union(*pairs).subquery()


def _stored_rows(runs: CTE) -> Subquery:
    """Select (run_id, rows): how many rows each of the selected runs stored."""
    counts = union_all(
        *(
            select(row.run_id, func.count().label("rows"))
            .join(runs, runs.c.run_id == row.run_id)
            .group_by(row.run_id)
            for row in ROW_CLASSES.values()
        )
    ).subquery()
    return (
        select(counts.c.run_id, func.sum(counts.c.rows).label("rows"))
        .group_by(counts.c.run_id)
        .subquery()
    )


def list_runs(
    perfdb_dir: str | os.PathLike[str] | None = None, *, tail: int | None = None
) -> list[dict[str, Any]]:
    """List run headers and stack fields in time order, optionally the last `tail` runs.

    Finished runs use their end time and running runs use their start time. Ties use
    run_id. `ops` lists the operations the run stored rows of, in alphabetical order.
    `models` are the model the run belongs to and the models that have a layer-overhead
    calibration of the run, and `rows` counts the rows it stored. A missing end time or
    stack field is None. A prediction recipe names a completed run by the minute of
    `started_at`.
    """
    if tail is not None and tail < 0:
        raise ValueError("tail must be non-negative")
    run_time = func.coalesce(Run.ended_at, Run.started_at)
    selected = (
        select(
            Run.run_id,
            Run.gpu,
            Run.status,
            RunModel.model_path,
            Run.started_at,
            Run.ended_at,
            *(getattr(Stack, name) for name in store.STACK_FIELDS),
        )
        .select_from(Run)
        .outerjoin(RunModel, RunModel.run_id == Run.run_id)
        .outerjoin(Stack, Stack.stack_id == Run.stack_id)
        .order_by(run_time.desc(), Run.run_id.desc())
        .limit(tail)
        .cte("selected_runs")
    )
    with engine.use_database(resolve_perfdb_dir(perfdb_dir)), engine.session() as db:
        measured = _measured_ops(selected)
        stored = _stored_rows(selected)
        statement = (
            select(
                selected, func.coalesce(stored.c.rows, 0).label("rows"), measured.c.op
            )
            .outerjoin(stored, stored.c.run_id == selected.c.run_id)
            .outerjoin(measured, measured.c.run_id == selected.c.run_id)
            .order_by(
                func.coalesce(selected.c.ended_at, selected.c.started_at),
                selected.c.run_id,
                measured.c.op,
            )
        )
        result: list[dict[str, Any]] = []
        for row in db.execute(statement).mappings():
            if not result or result[-1]["run_id"] != row["run_id"]:
                run = {key: row[key] for key in selected.c.keys()}
                model_path = run.pop("model_path")
                run["ops"] = []
                run["models"] = [] if model_path is None else [model_path]
                run["rows"] = row["rows"]
                result.append(run)
            if row["op"] is not None:
                result[-1]["ops"].append(row["op"])
        calibrated = calibrated_models_by_run()
        for run in result:
            run["models"] = sorted({*run["models"], *calibrated.get(run["run_id"], ())})
        return result


__all__ = [
    "check_perfdb",
    "describe_registry",
    "list_runs",
]
