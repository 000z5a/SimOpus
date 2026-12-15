"""Find the PerfDB directory a command reads or writes.

A PerfDB directory holds the SQLite PerfDB under the fixed name ``perfdb.sqlite``. Collection
stores its runs in that database: their rows, what their workers were given to execute and
what they wrote and the GPU checks around them. The tasks of a run write their working
files in the scratch directory (:mod:`simopus.utils.directories`), not here.

The directory is found in this order:

1. ``--perfdb-dir`` (or the SDK ``perfdb_dir=`` argument);
2. the ``SIMOPUS_PERFDB_DIR`` environment variable.

An explicitly given directory that does not hold a PerfDB is an error for reading. Collection
does not create one either: :func:`simopus.sdk.perfdb.initialization.require_perfdb`
refuses a directory without one. This module does not import ``sqlite3``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from simopus.utils.environment import getenv
from simopus.schema import SimOpusError
from simopus.sdk.perfdb.files import PERFDB_FILENAME, sqlite_database_path

PERFDB_DIR_ENVIRONMENT = "SIMOPUS_PERFDB_DIR"

Purpose = Literal["read", "write"]

_GUIDANCE = (
    f"Choose the directory containing your compatible {PERFDB_FILENAME}. "
    "Use collected measurements or an official data release when available.\n"
    f"Set {PERFDB_DIR_ENVIRONMENT}=/path/to/perfdb-dir or pass "
    "--perfdb-dir /path/to/perfdb-dir."
)


class PerfDBLocationError(SimOpusError, FileNotFoundError):
    """No usable PerfDB directory was found for the command."""

    code = "perfdb_not_found"


def perfdb_error(reason: str) -> PerfDBLocationError:
    """Return the error for ``reason`` together with the guidance every user sees."""
    return PerfDBLocationError(f"PerfDB error: {reason}\n{_GUIDANCE}")


def has_perfdb_data(directory: str | os.PathLike[str]) -> bool:
    """Return whether ``directory`` holds a PerfDB (``perfdb.sqlite``).

    Raises:
        PerfDBFileError: ``perfdb.sqlite`` is an unmaterialized Git LFS pointer.
    """
    path = Path(directory)
    return path.is_dir() and sqlite_database_path(path / PERFDB_FILENAME) is not None


def _given(path: Path, purpose: Purpose, origin: str) -> Path:
    path = Path(os.path.abspath(path.expanduser()))
    if path.exists() and not path.is_dir():
        raise perfdb_error(
            f"{origin} must be a directory that holds {PERFDB_FILENAME}, not a file: {path}"
        )
    if purpose == "read" and not has_perfdb_data(path):
        raise perfdb_error(f"{origin} {path} does not hold {PERFDB_FILENAME}")
    return path


def resolve_perfdb_dir(
    perfdb_dir: str | os.PathLike[str] | None = None,
    *,
    purpose: Purpose = "read",
) -> Path:
    """Return the PerfDB directory for a command that reads or writes it.

    A given directory (argument, then ``SIMOPUS_PERFDB_DIR``) is returned for writing even when
    it does not exist yet; the caller initializes it.

    Raises:
        PerfDBLocationError: no usable directory, with guidance for the user.

    Example:
        ``resolve_perfdb_dir("/data/perfdb", purpose="read")`` -> ``Path("/data/perfdb")`` when
        ``/data/perfdb/perfdb.sqlite`` exists.
    """
    if perfdb_dir is not None and os.fspath(perfdb_dir) != "":
        return _given(Path(perfdb_dir), purpose, "the PerfDB directory")
    environment = (getenv(PERFDB_DIR_ENVIRONMENT, "") or "").strip()
    if environment:
        return _given(Path(environment), purpose, PERFDB_DIR_ENVIRONMENT)
    raise perfdb_error("no PerfDB directory was given")


def perfdb_storage(perfdb_dir: str | os.PathLike[str]) -> str:
    """Return the PerfDB file the readers open for ``perfdb_dir``.

    ``perfdb_dir`` is a PerfDB directory (the file is ``<perfdb_dir>/perfdb.sqlite``), the
    database file itself, or a ``sqlite:<path>`` name of it.

    Raises:
        PerfDBLocationError: ``perfdb_dir`` names no PerfDB.

    Example:
        ``perfdb_storage("perfdb")`` -> ``"/repo/perfdb/perfdb.sqlite"``
        ``perfdb_storage("perfdb/perfdb.sqlite")`` -> ``"/repo/perfdb/perfdb.sqlite"``
    """
    text = os.fspath(perfdb_dir)
    database = sqlite_database_path(
        os.path.join(text, PERFDB_FILENAME) if os.path.isdir(text) else text
    )
    if database is None:
        raise perfdb_error(f"{text} does not hold {PERFDB_FILENAME}")
    return database


__all__ = [
    "PERFDB_DIR_ENVIRONMENT",
    "PERFDB_FILENAME",
    "PerfDBLocationError",
    "has_perfdb_data",
    "perfdb_error",
    "perfdb_storage",
    "resolve_perfdb_dir",
]
