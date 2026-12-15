"""Explicit PerfDB validation boundary for Dashboard publishers.

The library APIs remain composable for callers that already validated their PerfDB or use a
different publisher. The production CLI always injects the strict release gate,
:func:`validate_perfdb_directory`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from simopus.schema import SimOpusError

PerfDBValidator = Callable[[str | Path], tuple[str, ...]]


class PerfDBValidationError(SimOpusError, ValueError):
    """The selected PerfDB cannot satisfy the prediction input requirements."""

    code = "perfdb_validation_failed"


def require_valid_perfdb(
    perfdb_dir: str | Path,
    *,
    validator: PerfDBValidator,
) -> None:
    """Raise a Dashboard-facing error for findings from the injected gate."""
    findings = tuple(validator(perfdb_dir))
    if findings:
        raise PerfDBValidationError(
            "PerfDB strict gate failed:\n"
            + "\n".join(findings)
            + "\nCheck --perfdb-dir: select the directory containing a compatible "
            "perfdb.sqlite. Inspect its collection records with "
            "`simopus perfdb --list --detail --perfdb-dir <directory>`.",
            details={"perfdb_dir": str(perfdb_dir), "findings": list(findings)},
        )


def validate_perfdb_directory(perfdb_dir: str | Path) -> tuple[str, ...]:
    """Return the findings that make a PerfDB unusable for prediction.

    ``perfdb_dir`` is a PerfDB directory or the database file. The file must be a readable
    SimOpus PerfDB of the supported schema version with an intact structure and at least
    one completed collection run.

    Example:
        Output: ``("/data/perfdb/perfdb.sqlite: the PerfDB has no completed collection run",)``
    """
    from simopus.sdk.perfdb.files import PerfDBFileError
    from simopus.sdk.perfdb.inspection import check_perfdb
    from simopus.sdk.perfdb.location import PerfDBLocationError, perfdb_storage

    try:
        check_perfdb(perfdb_storage(perfdb_dir))
    except (PerfDBLocationError, PerfDBFileError) as exc:
        return (str(exc),)
    return ()


__all__ = [
    "PerfDBValidationError",
    "PerfDBValidator",
    "require_valid_perfdb",
    "validate_perfdb_directory",
]
