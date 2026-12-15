"""Column types and declarative bases of the PerfDB schema.

Every table of the PerfDB is a SQLite ``STRICT`` table, which accepts the type names
``INTEGER``, ``REAL``, ``TEXT``, ``BLOB`` and ``ANY`` only. SQLAlchemy's default names for
Python ``str`` and ``float`` (``VARCHAR``, ``FLOAT``) and its ``JSON`` type are not among
them, so the bases below map Python annotations to the accepted names once, and
:class:`JsonText` stores a JSON value as ``TEXT``.

Two declarative bases keep two kinds of objects apart:

* :class:`TableBase` maps a class to a **table**. ``TABLES.create_all`` creates these.
* :class:`ViewBase` maps a class to a **view**. SQLAlchemy never creates these; their DDL is
  written or derived in :mod:`simopus.sdk.perfdb.schema.derive`.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import REAL, Integer, MetaData, Text
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.types import TypeDecorator

SCHEMA_VERSION = 23
APPLICATION_ID = 0x53494D50  # "SIMP"
MIN_SQLITE = (3, 37, 0)  # STRICT tables


class JsonText(TypeDecorator):
    """A JSON value stored as ``TEXT`` (compact, keys sorted) and returned as Python data.

    Example:
        ``[[512, 0], [64, 128]]`` is stored as ``'[[512,0],[64,128]]'``.
    """

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> str | None:
        if value is None:
            return None
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def process_result_value(self, value: Any, dialect: Any) -> Any:
        return None if value is None else json.loads(value)


class Flag(TypeDecorator):
    """A truth value stored as ``INTEGER`` 0 or 1 and returned as ``bool``."""

    impl = Integer
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> int | None:
        return None if value is None else int(bool(value))

    def process_result_value(self, value: Any, dialect: Any) -> bool | None:
        return None if value is None else bool(value)


TYPE_MAP = {str: Text, float: REAL, int: Integer, bool: Integer}

TABLES = MetaData()
VIEWS = MetaData()


class TableBase(DeclarativeBase):
    """Base of classes mapped to a table."""

    metadata = TABLES
    type_annotation_map = TYPE_MAP


class ViewBase(DeclarativeBase):
    """Base of classes mapped to a view."""

    metadata = VIEWS
    type_annotation_map = TYPE_MAP


__all__ = [
    "APPLICATION_ID",
    "MIN_SQLITE",
    "SCHEMA_VERSION",
    "TABLES",
    "TYPE_MAP",
    "VIEWS",
    "Flag",
    "JsonText",
    "TableBase",
    "ViewBase",
]
