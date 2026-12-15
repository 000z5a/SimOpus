"""Read-only access to the stored perf rows of a PerfDB, without interpolation."""

from __future__ import annotations

from simopus.sdk.perfdb.database import PerfDB


class PerfMatrix:
    """
    Read-only API to export raw perf rows (user-facing matrix).

    Does not run the estimator; reads the stored rows directly.
    :func:`~simopus.sdk.perfdb.inspection.list_runs` lists the runs a PerfDB holds.

    Example::

        matrix = PerfMatrix("perfdb")
        db = open_runs([57], perfdb_dir="perfdb")
        rows = matrix.query_table(db, "gemm", kernel_source="hipblaslt")
        # [{"m": 1024, "n": 1024, "latency_ms": 1.25, ...}]
    """

    def __init__(self, perfdb_dir: str):
        """
        Args:
            perfdb_dir: PerfDB directory (holding ``perfdb.sqlite``) or the database file.
        """
        self.perfdb_dir = perfdb_dir

    def query_table(
        self,
        database: PerfDB,
        op: str,
        *,
        kernel_source: str | None = None,
    ) -> list[dict]:
        """
        Return the stored perf rows of one table (no interpolation).

        Args:
            database: Open database handle.
            op: the operation's plan name, e.g. ``"gemm"``.
            kernel_source: If set, filter rows to this ``kernel_source`` column.

        Returns:
            List of row dicts. Empty if the database has no rows of the table.

        Example:
            Input: ``query_table(db, "gemm", kernel_source="hipblaslt")``
            Output: ``[{"m": 1024, "n": 1024, "k": 1024, "latency_ms": 1.25, ...}]``
        """
        rows = database.read_rows(op)
        if rows is None:
            return []
        if kernel_source:
            rows = [r for r in rows if r.get("kernel_source") == kernel_source]
        return rows
