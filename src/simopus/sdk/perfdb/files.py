"""Recognize a SQLite PerfDB file, and the errors of reading one.

This module does not import ``sqlite3``.
"""

from __future__ import annotations

import os

from simopus.schema import SimOpusError

SQLITE_PREFIX = "sqlite:"
PERFDB_FILENAME = "perfdb.sqlite"
_MAGIC = b"SQLite format 3\x00"
_LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


class PerfDBFileError(SimOpusError, RuntimeError):
    """The PerfDB file cannot be used as it is (an unmaterialized Git LFS pointer)."""

    code = "perfdb_file_unusable"


class PerfTableReadError(RuntimeError):
    """A cost table is unreadable; query policy decides on fallback."""


def is_git_lfs_pointer(path: str | os.PathLike[str]) -> bool:
    """Return whether ``path`` contains an unmaterialized Git LFS pointer."""
    with open(path, "rb") as handle:
        return handle.readline(128).rstrip(b"\r\n") == _LFS_POINTER


def sqlite_database_path(perfdb_dir: str | os.PathLike[str]) -> str | None:
    """Return the absolute database path when ``perfdb_dir`` names a SQLite file.

    ``perfdb_dir`` names one when it starts with ``sqlite:`` or when it is a file that
    starts with the SQLite header. A directory, or a missing path, returns ``None``.

    Raises:
        PerfDBFileError: the file is an unmaterialized Git LFS pointer.

    Example:
        Input: ``"perfdb/perfdb.sqlite"`` (a file) -> ``"/abs/perfdb.sqlite"``
        Input: ``"perfdb"`` (a directory) -> ``None``
    """
    text = os.fspath(perfdb_dir)
    if text.startswith(SQLITE_PREFIX):
        return os.path.abspath(text[len(SQLITE_PREFIX) :])
    if not os.path.isfile(text):
        return None
    try:
        with open(text, "rb") as handle:
            header = handle.read(len(_LFS_POINTER))
    except OSError:
        return None
    if header == _LFS_POINTER:
        raise PerfDBFileError(
            f"{text} is an unmaterialized Git LFS pointer, not the SQLite PerfDB. "
            "Run `git lfs install`, then `git lfs pull`."
        )
    return os.path.abspath(text) if header[: len(_MAGIC)] == _MAGIC else None


__all__ = [
    "PERFDB_FILENAME",
    "SQLITE_PREFIX",
    "PerfDBFileError",
    "PerfTableReadError",
    "is_git_lfs_pointer",
    "sqlite_database_path",
]
