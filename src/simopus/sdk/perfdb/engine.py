"""The one database connection of a process.

Code that needs the PerfDB calls :func:`session` (or :func:`engine`) where it reads or
writes; no connection is passed between functions. The process has one **active** PerfDB:

* a command or SDK entry point names it once with :func:`configure`;
* otherwise the first use finds it the usual way (``SIMOPUS_PERFDB_DIR``; see
  :mod:`simopus.sdk.perfdb.location`).

SQLAlchemy's engine and dialect are the adapter to the database: everything above this
module speaks SQLAlchemy, and nothing outside :mod:`simopus.sdk.perfdb` imports ``sqlite3``.

Example::

    from simopus.sdk.perfdb.engine import configure, session
    from simopus.sdk.perfdb.schema import Gemm

    configure("/data/perfdb", writable=True)
    with session() as db:
        db.add(Gemm(run_id=7, kernel_source="hipblaslt", quant="bfloat16",
                    exec_mode="eager", m=1, n=1024, k=1024, latency_ms=0.021))
        db.commit()
"""

from __future__ import annotations

import os
import sqlite3
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from simopus.schema import SimOpusError
from simopus.sdk.perfdb.schema.types import APPLICATION_ID, MIN_SQLITE, SCHEMA_VERSION


# Seconds a statement of a connection waits for the lock of the database file before
# SQLite gives up with "database is locked". The parallel workers of a Collection store
# their rows in one PerfDB, one commit after the other, and each waits for those before
# it. sqlite3 waits 5 s unless it is told otherwise: on a host where a commit took 1.5 to
# 4.5 s, the workers that had not got the lock within those 5 s gave up, three and four
# of the eight of a Collection.
LOCK_WAIT_SEC = 60.0


class PerfDBEngineError(SimOpusError, RuntimeError):
    """A connection cannot serve the PerfDB: the SQLite library of this Python lacks what
    the PerfDB needs, or the first statement of the connection failed."""

    code = "perfdb_engine_unsupported"


@dataclass
class _Active:
    path: str
    writable: bool
    pid: int
    engine: Engine
    creating: bool = False


_lock = threading.RLock()
_active: _Active | None = None


class _Connection(sqlite3.Connection):
    """A connection that ends the statements of its cursors when it is closed.

    A cursor that an interrupt left with a row to read lives as long as the interrupt
    does, and SQLite keeps the lock of its statement after the connection was closed:
    the PerfDB would stay locked for the code that ends the run on the way out.
    """

    def __init__(self, *arguments: Any, **named: Any) -> None:
        super().__init__(*arguments, **named)
        # References without a callback: a set that forgets a cursor when it is freed
        # runs Python code at every statement, and an interrupt that arrives in such a
        # callback is lost. A connection serves one use, so the list stays short.
        self._cursors: list[weakref.ref[sqlite3.Cursor]] = []

    def cursor(self, factory: Any = sqlite3.Cursor) -> Any:
        made = super().cursor(factory)
        self._cursors.append(weakref.ref(made))
        return made

    def close(self) -> None:
        for reference in self._cursors:
            made = reference()
            if made is not None:
                made.close()
        super().close()


def _engine(url: str) -> Engine:
    # One short-lived connection per use: a SQLite connection must not cross a fork, and a
    # reader must see the rows a writer of another process committed.
    return create_engine(
        url,
        poolclass=NullPool,
        connect_args={"factory": _Connection, "timeout": LOCK_WAIT_SEC},
    )


def _database_file(location: str | os.PathLike[str] | None, create: bool) -> str:
    """Return the database file ``location`` names (a PerfDB directory or the file)."""
    from simopus.sdk.perfdb.location import (
        PERFDB_FILENAME,
        perfdb_storage,
        resolve_perfdb_dir,
    )

    if location is None:
        location = resolve_perfdb_dir(None, purpose="read")
    text = os.fspath(location)
    if create:
        if os.path.isdir(text) or not text.endswith(".sqlite"):
            text = os.path.join(text, PERFDB_FILENAME)
        return os.path.abspath(text)
    return perfdb_storage(text)


def _check_connection(dbapi_connection: Any, creating: bool) -> None:
    """Refuse a connection the PerfDB cannot use: old SQLite, or a file that is no PerfDB.

    A database that is being created has no schema yet (``user_version`` 0) and is taken
    as it is.
    """
    from simopus.sdk.perfdb.files import PerfDBFileError

    if sqlite3.sqlite_version_info < MIN_SQLITE:
        raise PerfDBEngineError(
            f"the PerfDB needs SQLite >= {'.'.join(map(str, MIN_SQLITE))} (STRICT tables); "
            f"this Python links SQLite {sqlite3.sqlite_version}"
        )
    cursor = dbapi_connection.cursor()
    try:
        try:
            cursor.execute("""SELECT json_extract('{"a":1}', '$.a')""")
        except sqlite3.OperationalError as exc:
            if "no such function" in str(exc):
                raise PerfDBEngineError(
                    f"the PerfDB needs the SQLite JSON functions, which SQLite "
                    f"{sqlite3.sqlite_version} of this Python was built without"
                ) from exc
            # Not the function. An SQLite that reads the database file for this
            # statement (3.48 and newer) fails here for what keeps the file from
            # being read: a lock that another process has held for longer than
            # LOCK_WAIT_SEC, or an error of the disk.
            raise PerfDBEngineError(f"the PerfDB cannot be read: {exc}") from exc
        cursor.execute("PRAGMA foreign_keys = ON")
        (version,) = cursor.execute("PRAGMA user_version").fetchone()
        (application,) = cursor.execute("PRAGMA application_id").fetchone()
    finally:
        cursor.close()
    if creating and version == 0:
        return
    if application != APPLICATION_ID:
        raise PerfDBFileError("the file is not a SimOpus PerfDB")
    if version != SCHEMA_VERSION:
        raise PerfDBFileError(
            f"the PerfDB file has schema version {version}; this SimOpus reads version "
            f"{SCHEMA_VERSION}"
        )


def _open(path: str, writable: bool, creating: bool = False) -> Engine:
    if writable:
        url = f"sqlite:///{path}"
    else:
        url = f"sqlite:///file:{path}?mode=ro&uri=true"
    made = _engine(url)

    def on_connect(dbapi_connection: Any, _record: Any) -> None:
        _check_connection(dbapi_connection, creating)

    event.listen(made, "connect", on_connect)
    return made


def configure(
    location: str | os.PathLike[str] | None = None,
    *,
    writable: bool = False,
    create: bool = False,
) -> str:
    """Make ``location`` the active PerfDB of the process and return its database file.

    ``location`` is a PerfDB directory or the database file; ``None`` finds it the usual
    way. Naming the active database again is free. Naming another one closes the current
    engine first, so objects loaded from it must not be used afterwards. ``create`` names
    a database file that does not exist yet (initialization).

    Raises:
        PerfDBLocationError: ``location`` holds no PerfDB and ``create`` is not set.
    """
    global _active
    path = _database_file(location, create)
    writable = writable or create
    with _lock:
        current = _active
        if (
            current is not None
            and current.path == path
            and current.pid == os.getpid()
            and (current.writable or not writable)
        ):
            return path
        if current is not None and current.pid == os.getpid():
            current.engine.dispose()
        _active = _Active(
            path, writable, os.getpid(), _open(path, writable, create), create
        )
        return path


def engine() -> Engine:
    """Return the engine of the active PerfDB, opening it on first use."""
    with _lock:
        if _active is None or _active.pid != os.getpid():
            if _active is None:
                configure(None)
            else:  # a forked child opens its own connections
                stale = _active
                configure(stale.path, writable=stale.writable, create=stale.creating)
        assert _active is not None
        return _active.engine


def session() -> Session:
    """Return a new session on the active PerfDB; use it as a context manager.

    Objects stay readable after a commit: nothing is reloaded behind the caller's back.
    """
    return Session(engine(), expire_on_commit=False)


def active_path() -> str | None:
    """Return the database file of the active PerfDB, or ``None`` before the first use."""
    return None if _active is None else _active.path


def close() -> None:
    """Close the engine of the process. The next use finds the PerfDB the usual way."""
    global _active
    with _lock:
        if _active is not None and _active.pid == os.getpid():
            _active.engine.dispose()
        _active = None


@contextmanager
def use_database(
    location: str | os.PathLike[str], *, writable: bool = False, create: bool = False
) -> Iterator[str]:
    """Make ``location`` the active PerfDB inside a ``with`` block, then restore.

    Tools that work on two databases in turn (initialization, a converter) use this.
    """
    global _active
    previous = _active
    path = configure(location, writable=writable, create=create)
    try:
        yield path
    finally:
        close()
        if previous is not None:
            # The database that was active before, opened the way it was.
            with _lock:
                _active = _Active(
                    previous.path,
                    previous.writable,
                    os.getpid(),
                    _open(previous.path, previous.writable, previous.creating),
                    previous.creating,
                )


def use_database_file(path: str | os.PathLike[str]) -> Any:
    """Make the database file ``path``, which may not exist yet, active for writing."""
    return use_database(path, create=True)


def data_version() -> tuple[str, int, int, int]:
    """Return a token that changes when the active database file changes or is replaced."""
    path = Path(engine().url.database or "")
    if _active is not None:
        path = Path(_active.path)
    stat = path.stat()
    return (str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size)


__all__ = [
    "PerfDBEngineError",
    "active_path",
    "close",
    "configure",
    "data_version",
    "engine",
    "session",
    "use_database",
    "use_database_file",
]
