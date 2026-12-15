"""Row classes: one declaration gives a collection view, its tables and what a prediction reads.

A Collection produces **rows**. A row class describes one row and is mapped to an insertable
view, ``collection_<row>``: the Collection adds row objects to a session, and an INSTEAD OF
trigger of the view stores each row in the tables. The tables follow from the view by
normalization, so they are derived here from marks on the columns:

* :func:`key` - a coordinate of the measured point; part of the primary key of the row table;
* :func:`value` - a measured value;
* :func:`start` - the place of one start of the target (a server, a rank group) among
  the starts of its run; every start is one row of the run-level table, which has an id
  of its own, so a run whose target was started twice holds two rows of that table;
* :func:`run_level` - a fact of one start of the target; stored once, in the row of the
  start;
* :func:`model` - the model of the run; stored once per run in ``run_model``.

Example::

    class TraceDecode(CollectionRow):
        \"\"\"One component of a kernel-traced decode step of the whole model.\"\"\"

        __row__ = "trace_decode"
        __run_table__ = "trace_run"

        model_path: Mapped[str] = model()
        position: Mapped[int] = start()
        tp_size: Mapped[int] = run_level()
        component: Mapped[str] = key()
        batch_size: Mapped[int] = key()
        latency_ms: Mapped[float] = value()

derives the tables ``trace_run(trace_run_id, run_id, position, tp_size)`` and
``trace_decode(trace_run_id, component, batch_size, latency_ms)`` and the view
``collection_trace_decode`` with its trigger.

The derivation covers this one shape, run-level columns plus row-level columns. A row class
that carries a vector (the requests of a batch) declares ``__derive__ = False`` and writes
its tables, views and trigger by hand; see :mod:`simopus.sdk.perfdb.schema.vectors`.

A prediction reads the rows of the runs it names through the same view
(:func:`simopus.sdk.perfdb.store.prediction_rows`): the columns of
``prediction_columns``, and for a point that several of those runs measured
(``prediction_key``) the row of the run that ended last, and of its last start.
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional, cast

from sqlalchemy import (
    REAL,
    CheckConstraint,
    Column,
    ForeignKey,
    Integer,
    Table,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from simopus.sdk.perfdb.schema.types import TABLES, ViewBase

# Row classes in declaration order, by row name.
ROW_CLASSES: dict[str, type[CollectionRow]] = {}


def key(doc: str = "") -> Any:
    """A coordinate of the measured point: part of the primary key of the row table."""
    return mapped_column(primary_key=True, info={"segment": "key"}, doc=doc or None)


def value(doc: str = "") -> Any:
    """A measured value. It is stored NOT NULL and never negative."""
    return mapped_column(info={"segment": "value"}, doc=doc or None)


def start(
    doc: str = "place of the start of the target among the starts of its run",
) -> Any:
    """The start of the target that measured the row: one row of the run-level table."""
    return mapped_column(primary_key=True, info={"segment": "start"}, doc=doc)


def run_level(doc: str = "") -> Any:
    """A fact of one start of the target: stored once, in the row of the start."""
    return mapped_column(info={"segment": "run"}, doc=doc or None)


def model(doc: str = "model the run measured") -> Any:
    """The model of the run: stored once per run in ``run_model``."""
    return mapped_column(info={"segment": "model"}, doc=doc)


class CollectionRow(ViewBase):
    """Base of row classes. A subclass is mapped to the view ``collection_<__row__>``.

    Class attributes of a subclass:

    * ``__row__`` - name of the row table; the views are named after it;
    * ``__run_table__`` - name of the run-level table, when the row has run-level columns
      (row classes of one Collection may share it);
    * ``__collections__`` - the ``"<collection_adapter>/<collection>"`` names that produce the row;
    * ``__derive__`` - ``False`` for a row class whose DDL is written by hand.

    After the class is created it also has ``storage`` (the row table), ``ddl`` (the
    statements that create its view and trigger), ``prediction_columns`` (the columns a
    prediction reads, in order) and ``prediction_key`` (the columns that identify a
    measured point).
    """

    __abstract__ = True

    __row__: ClassVar[str]
    __run_table__: ClassVar[Optional[str]] = None
    __collections__: ClassVar[tuple[str, ...]] = ()
    __derive__: ClassVar[bool] = True

    storage: ClassVar[Table]
    ddl: ClassVar[tuple[str, ...]]
    prediction_columns: ClassVar[tuple[str, ...]] = ()
    prediction_key: ClassVar[Optional[tuple[str, ...]]] = None

    run_id: Mapped[int] = mapped_column(
        primary_key=True, info={"segment": "run_id"}, doc="run that measured the row"
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        if not cls.__dict__.get("__abstract__", False):
            cls.__tablename__ = f"collection_{cls.__row__}"
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("__abstract__", False):
            return
        if cls.__row__ in ROW_CLASSES:
            raise ValueError(f"row class {cls.__row__!r} is declared twice")
        ROW_CLASSES[cls.__row__] = cls
        if cls.__derive__:
            _derive(cls)

    @classmethod
    def view_name(cls) -> str:
        return f"collection_{cls.__row__}"

    @classmethod
    def columns_of(cls, segment: str) -> list[Column[Any]]:
        """Return the columns of one segment (``model``, ``run``, ``key``, ``value``)."""
        return [
            cast("Column[Any]", c)
            for c in cls.__table__.columns
            if c.info.get("segment") == segment
        ]


def _sql_type(column: Column) -> Any:
    """Return a fresh storage type for a view column."""
    if isinstance(column.type, REAL):
        return REAL()
    if isinstance(column.type, Integer):
        return Integer()
    return Text()


def insert_once(table: str, key: list[str], columns: list[str]) -> str:
    """Return the trigger step that stores the shared part of a row once.

    The row goes into ``table`` unless a row with the same ``key`` is there already. A
    plain ``INSERT`` is used on purpose: ``INSERT OR IGNORE`` would also skip a row that
    violates a constraint, and the rows that depend on it would be stored without it.
    """
    names = [*key, *columns]
    return (
        f"INSERT INTO {table} ({', '.join(names)}) "
        f"SELECT {', '.join('NEW.' + n for n in names)} WHERE NOT EXISTS "
        f"(SELECT 1 FROM {table} WHERE {' AND '.join(f'{k} = NEW.{k}' for k in key)});"
    )


def same_or_abort(view: str, table: str, columns: list[str], message: str) -> str:
    """Return the trigger step that refuses a row whose shared part differs from the stored one."""
    return (
        f"SELECT RAISE(ABORT, '{view}: {message}') WHERE NOT EXISTS "
        f"(SELECT 1 FROM {table} WHERE "
        + " AND ".join(f"{n} IS NEW.{n}" for n in columns)
        + ");"
    )


MODEL_DIFFERS = "model differs within one run"
RUN_DIFFERS = "run-level columns differ within one start of the target"


def _derive(cls: type[CollectionRow]) -> None:
    """Derive the tables, the insertable view and its trigger."""
    row, view = cls.__row__, cls.view_name()
    has_model = bool(cls.columns_of("model"))
    if has_model and [c.name for c in cls.columns_of("model")] != ["model_path"]:
        raise ValueError(f"{row}: the model column must be named 'model_path'")
    run_cols, key_cols, value_cols = (
        cls.columns_of("run"),
        cls.columns_of("key"),
        cls.columns_of("value"),
    )
    if not key_cols or not value_cols:
        raise ValueError(f"{row}: a row class needs key and value columns")
    run_table = cls.__run_table__
    if bool(run_cols) != bool(run_table):
        raise ValueError(f"{row}: run-level columns and __run_table__ go together")
    if [c.name for c in cls.columns_of("start")] != (["position"] if run_table else []):
        raise ValueError(
            f"{row}: a row class with run-level columns has the start column "
            "'position', and no other row class has a start column"
        )
    run_names = [c.name for c in run_cols]
    key_names = [c.name for c in key_cols]
    value_names = [c.name for c in value_cols]

    # ---- tables
    owner = "run_model" if has_model else "run"
    # A row hangs off its run, or off the start of the target that measured it.
    parent = f"{run_table}_id" if run_table else "run_id"
    if run_table:
        existing = TABLES.tables.get(run_table)
        if existing is None:
            Table(
                run_table,
                TABLES,
                Column(parent, Integer, primary_key=True),
                Column(
                    "run_id", Integer, ForeignKey(f"{owner}.run_id"), nullable=False
                ),
                Column("position", Integer, nullable=False),
                *[Column(c.name, _sql_type(c), nullable=False) for c in run_cols],
                UniqueConstraint("run_id", "position"),
                sqlite_strict=True,
            )
        elif [c.name for c in existing.columns] != [
            parent,
            "run_id",
            "position",
            *run_names,
        ]:
            raise ValueError(
                f"{row}: run-level columns differ from the columns of {run_table}"
            )
    cls.storage = Table(
        row,
        TABLES,
        Column(
            parent,
            Integer,
            ForeignKey(f"{run_table or owner}.{parent}"),
            primary_key=True,
        ),
        *[Column(c.name, _sql_type(c), primary_key=True) for c in key_cols],
        *[
            Column(
                c.name, _sql_type(c), CheckConstraint(f"{c.name} >= 0"), nullable=False
            )
            for c in value_cols
        ],
        sqlite_strict=True,
        sqlite_with_rowid=False,
    )

    # ---- collection view and its trigger
    joins = (f" JOIN {run_table} r USING ({parent})" if run_table else "") + (
        " JOIN run_model m USING (run_id)" if has_model else ""
    )
    select = (
        ["r.run_id" if run_table else "t.run_id"]
        + (["m.model_path"] if has_model else [])
        + (["r.position"] if run_table else [])
        + [f"r.{n}" for n in run_names]
        + [f"t.{n}" for n in key_names + value_names]
    )
    ddl = [f"CREATE VIEW {view} AS\nSELECT {', '.join(select)}\nFROM {row} t{joins}"]
    steps = []
    if has_model:
        steps += [
            insert_once("run_model", ["run_id"], ["model_path"]),
            same_or_abort(view, "run_model", ["run_id", "model_path"], MODEL_DIFFERS),
        ]
    stored = key_names + value_names
    owner_id = "NEW.run_id"
    if run_table:
        place = ["run_id", "position"]
        steps += [
            insert_once(run_table, place, run_names),
            same_or_abort(view, run_table, [*place, *run_names], RUN_DIFFERS),
        ]
        owner_id = (
            f"(SELECT {parent} FROM {run_table} WHERE "
            + " AND ".join(f"{n} = NEW.{n}" for n in place)
            + ")"
        )
    steps.append(
        f"INSERT INTO {row} ({parent}, {', '.join(stored)}) "
        f"VALUES ({owner_id}, {', '.join('NEW.' + n for n in stored)});"
    )
    ddl.append(
        f"CREATE TRIGGER {view}_insert INSTEAD OF INSERT ON {view}\nBEGIN\n  "
        + "\n  ".join(steps)
        + "\nEND"
    )

    # ---- what a prediction reads: every column but the run, the latest run per point
    model_names = ["model_path"] if has_model else []
    cls.prediction_columns = tuple(model_names + run_names + key_names + value_names)
    cls.prediction_key = tuple(model_names + run_names + key_names)
    cls.ddl = tuple(ddl)


__all__ = [
    "ROW_CLASSES",
    "CollectionRow",
    "insert_once",
    "key",
    "model",
    "run_level",
    "start",
    "value",
]
