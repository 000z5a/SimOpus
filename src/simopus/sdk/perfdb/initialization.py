"""Initialize a PerfDB: the schema and the initialization data.

``simopus perfdb --init`` is the command of :func:`init_perfdb`. An initialized PerfDB holds
metadata only (the hardware descriptions and the operation registry with its dispatch
rows, which are the rows of ``schema/initial_data.sql``) and is ready for collection.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from simopus.sdk.perfdb.files import sqlite_database_path
from simopus.sdk.perfdb.location import (
    PERFDB_FILENAME,
    perfdb_error,
    resolve_perfdb_dir,
)


def init_perfdb(directory: str | os.PathLike[str], *, force: bool = False) -> Path:
    """Initialize ``<directory>/perfdb.sqlite`` and return its path.

    The tables are created from the declarations of :mod:`simopus.sdk.perfdb.schema`,
    and the initialization data (``schema/initial_data.sql``: the hardware description
    of every GPU and the operation registry with its dispatch rows) is then loaded in
    one transaction. Nothing else is read: not a PerfDB that is already there, not a
    file of ``directory``, and not ``SIMOPUS_PERFDB_DIR``. The directory is created when
    it does not exist.

    A ``perfdb.sqlite`` that is already there, whatever it holds, is left alone unless
    ``force`` is given; with ``force`` it is replaced and everything it held is gone. The
    new database is built beside its final place and moved there in one step.

    Raises:
        PerfDBWriteError: the directory holds ``perfdb.sqlite`` and ``force`` is not
            given.
        PerfDBLocationError: the path is a file or a link to nothing.

    Example:
        ``init_perfdb("/data/perfdb")`` -> ``Path("/data/perfdb/perfdb.sqlite")``
    """
    from simopus.sdk.perfdb import engine, op_registry, store
    from simopus.sdk.perfdb.schema.ddl import create_schema, load_initial_data

    path = Path(os.path.abspath(Path(directory).expanduser()))
    if os.path.lexists(path) and not path.is_dir():
        raise perfdb_error(
            f"the PerfDB directory must be a directory, not a file: {path}"
        )
    target = path / PERFDB_FILENAME
    if os.path.lexists(target) and not force:
        raise store.PerfDBWriteError(f"{target} exists and is left as it is")
    path.mkdir(parents=True, exist_ok=True)
    engine.close()
    with tempfile.TemporaryDirectory(
        prefix=".simopus-perfdb-init-", dir=path
    ) as scratch:
        staged = Path(scratch) / PERFDB_FILENAME
        with engine.use_database_file(staged):
            with engine.engine().begin() as connection:
                create_schema(connection)
            with engine.engine().connect() as connection:
                load_initial_data(connection)
        os.replace(staged, target)
    op_registry.clear_cache(target)
    return target


def require_perfdb(directory: str | os.PathLike[str] | None = None) -> Path:
    """Return the PerfDB file a collection writes; it must exist.

    Collection never creates a database. ``directory`` is found as
    :func:`~simopus.sdk.perfdb.location.resolve_perfdb_dir` finds it for writing.

    Raises:
        PerfDBLocationError: the directory holds no ``perfdb.sqlite``.

    Example:
        ``require_perfdb("/data/perfdb")`` -> ``Path("/data/perfdb/perfdb.sqlite")``
    """
    path = resolve_perfdb_dir(directory, purpose="write")
    target = path / PERFDB_FILENAME
    if sqlite_database_path(target) is None:
        raise perfdb_error(
            f"{path} holds no {PERFDB_FILENAME}. Collection does not create a PerfDB; "
            "it writes an existing one"
        )
    return target


__all__ = [
    "init_perfdb",
    "require_perfdb",
]
