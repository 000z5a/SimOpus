"""Composite operations (fallback and overlap groups)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.contracts.database import DatabaseMode
from simopus.sdk.perfdb.database import PerfDataNotAvailableError
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.estimator.operations.query import (
    effective_query_mode,
    query_mode_scope,
)

if TYPE_CHECKING:
    from simopus.sdk.perfdb.database import PerfDB

logger = logging.getLogger(__name__)


class FallbackOp(Operation):
    """Try a primary op; on missing silicon data, sum fallback ops instead.

    HYBRID mode queries the primary in SILICON mode so a missing module row
    falls back to kernel measurements before an analytical estimate.
    """

    def __init__(
        self,
        name: str,
        primary: Operation,
        fallback: list[Operation],
        *,
        scale_factor: float = 1.0,
    ) -> None:
        super().__init__(name, scale_factor)
        self._primary = primary
        self._fallback = fallback
        self._primary_unavailable = False

    @property
    def primary(self) -> Operation:
        return self._primary

    @property
    def fallback_ops(self) -> list[Operation]:
        return list(self._fallback)

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        if not self._primary_unavailable:
            mode = effective_query_mode(database)
            primary_mode = DatabaseMode.SILICON if mode == DatabaseMode.HYBRID else mode
            try:
                with query_mode_scope(database, primary_mode):
                    result = self._primary.query(database, **kwargs)
                    out = self._scaled(result)
                    return self._record_query(
                        out,
                        component="fallback_op",
                        role="aggregate",
                        requested_key=dict(kwargs),
                        resolved_key={"branch": "primary"},
                        resolution="delegated",
                        row_metadata={"branch": "primary"},
                    )
            except (
                PerfDataNotAvailableError,
                KeyError,
                LookupError,
                ValueError,
            ) as exc:
                if isinstance(
                    exc, PerfDataNotAvailableError
                ) and "prefix-extend" in str(exc):
                    raise
                if isinstance(exc, PerfDataNotAvailableError):
                    self._primary_unavailable = True
                logger.debug(
                    "FallbackOp %r: primary %r unavailable (%s); using %d fallback ops",
                    self.name,
                    self._primary.name,
                    exc,
                    len(self._fallback),
                )
        total = PerformanceResult(0.0, energy_mj=0.0, source="silicon")
        for op in self._fallback:
            total += op.query(database, **kwargs)
        out = self._scaled(total)
        return self._record_query(
            out,
            component="fallback_op",
            role="aggregate",
            requested_key=dict(kwargs),
            resolved_key={"branch": "fallback"},
            resolution="fallback",
            substitutions=(
                {
                    "field": "branch",
                    "requested": "primary",
                    "used": "fallback",
                    "reason": "primary operation unavailable",
                },
            ),
            row_metadata={"branch": "fallback"},
        )
