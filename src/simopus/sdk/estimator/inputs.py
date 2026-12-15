"""Resolve explicit prediction data and source identities."""

from __future__ import annotations

from pathlib import Path


def resolve_perfdb_database(perfdb_dir: Path | None) -> Path:
    """Return the SQLite PerfDB of the PerfDB directory a prediction reads."""
    from simopus.sdk.perfdb.location import (
        PERFDB_FILENAME,
        perfdb_error,
        resolve_perfdb_dir,
    )
    from simopus.sdk.perfdb.files import sqlite_database_path

    directory = resolve_perfdb_dir(perfdb_dir, purpose="read")
    database = directory / PERFDB_FILENAME
    if sqlite_database_path(database) is None:
        raise perfdb_error(f"prediction reads {database}, which does not exist")
    return database


def resolve_data_revision(declared: str | None = None) -> tuple[str | None, str]:
    """Return the declared data commit, or an unknown revision for local data."""
    if declared is not None:
        from simopus.utils.validation import require_commit

        return require_commit(declared, "--perfdb-commit"), "declared"
    return None, "unknown"


def perfdb_release_id(revision: str | None) -> str:
    """Name the PerfDB release used by a prediction."""
    return f"perfdb-{revision or 'local'}"


def resolve_sdk_revision(explicit: str | None) -> tuple[str | None, str]:
    """Return the SimOpus revision a prediction records, and where it comes from.

    The revision of the loaded SimOpus is recorded as ``resolved``; a declared commit
    (``--simopus-commit``) that differs from it is refused. A SimOpus without a revision
    records the declared commit as ``declared``, or no revision (``None``) as ``unknown``.

    Example:
        ``resolve_sdk_revision(None)`` in a SimOpus without a revision -> ``(None, "unknown")``
    """
    from simopus.utils.validation import require_commit
    from simopus.source_revision import resolve_source_revision

    revision = resolve_source_revision()
    declared = (
        None if explicit is None else require_commit(explicit, "--simopus-commit")
    )
    if revision is not None:
        if declared is not None and declared != revision:
            raise ValueError(
                "--simopus-commit differs from the loaded SimOpus revision"
            )
        return revision, "resolved"
    if declared is None:
        return None, "unknown"
    return declared, "declared"
