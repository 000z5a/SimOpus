"""Create the PerfDB schema and render it as SQL text.

The tables come from the mapped classes and the derived row tables (``TABLES``); the views
and INSTEAD OF triggers come from the row classes (``ROW_CLASSES``), and the triggers of
the operation registry from :data:`simopus.sdk.perfdb.schema.registry.TRIGGERS`.
``schema.sql`` beside this module is the rendered text, kept in the repository so that the
schema can be reviewed as SQL.
``initial_data.sql`` beside it holds the rows a new PerfDB starts with: the hardware
descriptions and the operation registry with its dispatch rows.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any

from sqlalchemy import Connection
from sqlalchemy.dialects import sqlite
from sqlalchemy.schema import CreateIndex, CreateTable

from simopus.sdk.perfdb.schema import core, rows, vectors  # noqa: F401  (declarations)
from simopus.sdk.perfdb.schema.derive import ROW_CLASSES
from simopus.sdk.perfdb.schema.registry import REGISTRY_TABLES, TRIGGERS
from simopus.sdk.perfdb.schema.types import APPLICATION_ID, SCHEMA_VERSION, TABLES

METADATA_TABLES = ("gpu", *REGISTRY_TABLES)


def table_statements(names: tuple[str, ...] | None = None) -> list[str]:
    """Return the statements that create every table and index, parents first.

    ``names`` keeps the statements of those tables only.
    """
    dialect = sqlite.dialect()
    statements: list[str] = []
    for table in TABLES.sorted_tables:
        if names is not None and table.name not in names:
            continue
        statements.append(str(CreateTable(table).compile(dialect=dialect)).strip())
        for index in sorted(table.indexes, key=lambda i: i.name or ""):
            statements.append(str(CreateIndex(index).compile(dialect=dialect)).strip())
    return statements


def view_statements() -> list[str]:
    """Return the statements that create every view and trigger, in creation order."""
    statements: list[str] = []
    for row_class in ROW_CLASSES.values():
        statements.extend(row_class.ddl)
    return statements


def performance_tables() -> list[str]:
    """Return the names of the tables that hold performance data, parents first."""
    return [t.name for t in TABLES.sorted_tables if t.name not in METADATA_TABLES]


def create_schema(connection: Connection) -> None:
    """Create every table, view and trigger of the PerfDB on an empty database.

    The statements are those of :func:`schema_sql`, so a database created here and one
    created from ``schema.sql`` have the same definitions, text for text.
    """
    connection.exec_driver_sql(f"PRAGMA application_id = {APPLICATION_ID}")
    connection.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
    for statement in table_statements() + list(TRIGGERS) + view_statements():
        connection.exec_driver_sql(statement)


def schema_sql() -> str:
    """Return the whole schema as SQL text (SQLite dialect)."""
    parts = [
        f"-- SimOpus PerfDB, schema version {SCHEMA_VERSION}. Generated from the declarations in\n"
        "-- simopus.sdk.perfdb.schema; do not edit. Regenerate with\n"
        "--   python -m simopus.sdk.perfdb.schema.ddl\n"
        "-- Requires SQLite >= 3.37 (STRICT tables) with the JSON functions.\n"
        f"PRAGMA application_id = {APPLICATION_ID};\n"
        f"PRAGMA user_version = {SCHEMA_VERSION};",
        "-- ===== tables",
        *(statement + ";" for statement in table_statements()),
        "-- ===== triggers of the operation registry",
        *(statement + ";" for statement in TRIGGERS),
        "-- ===== views and triggers",
        *(statement + ";" for statement in view_statements()),
    ]
    return "\n\n".join(parts) + "\n"


def stored_definitions(connection: Any) -> dict[str, str]:
    """Return ``{name: definition}`` of the tables, indexes, views and triggers of a database.

    ``connection`` is a ``sqlite3`` connection. Compare the result of a PerfDB file with
    the result of a database created from :func:`packaged_schema_sql` to see whether the
    file has the schema of this SimOpus.
    """
    return {
        name: sql
        for name, sql in connection.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
        )
    }


def packaged_schema_sql() -> str:
    """Return the schema text kept in the repository (``schema.sql``)."""
    return files("simopus.sdk.perfdb.schema").joinpath("schema.sql").read_text("utf-8")


def initial_data_sql() -> str:
    """Return the initialization data (``initial_data.sql``): the rows of a new PerfDB."""
    return (
        files("simopus.sdk.perfdb.schema")
        .joinpath("initial_data.sql")
        .read_text("utf-8")
    )


def load_initial_data(connection: Connection) -> None:
    """Run ``initial_data.sql`` on a database whose tables exist and hold no row.

    The whole file is run once, in one transaction: either every row is stored or none.
    """
    driver_connection: Any = connection.connection.driver_connection
    driver_connection.executescript(f"BEGIN;\n{initial_data_sql()}\nCOMMIT;")


if __name__ == "__main__":  # regeneration entry point
    from pathlib import Path

    Path(__file__).with_name("schema.sql").write_text(schema_sql(), encoding="utf-8")
