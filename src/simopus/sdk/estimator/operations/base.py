"""Base operation and perf row loading."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, ClassVar

from simopus.sdk.estimator.results.recorder import evidence_active, record_query
from simopus.sdk.estimator.operations.execution import (
    execution_mode_check_active,
    validate_execution_mode,
)
from simopus.sdk.contracts.database import DatabaseMode
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.perfdb.files import PerfTableReadError
from simopus.sdk.estimator.operations.query import effective_query_mode
from simopus.sdk.estimator.operations.work import Work, price, price_steps

if TYPE_CHECKING:
    from simopus.sdk.perfdb.database import PerfDB

logger = logging.getLogger(__name__)


class Operation(ABC):
    """
    Model-graph operation that resolves latency from a :class:`PerfDB`.

    Each subclass owns query policy and a class-level lazy cache keyed by
    ``database.cache_key()``. Shared native table readers live in PerfDB and do
    not use these caches. Call ``op.query(database)`` — do not add per-op
    methods on :class:`PerfDB`.
    """

    _data_cache: ClassVar[dict] = {}
    _load_data_call_count: ClassVar[dict[str, int]] = {}

    def __init__(self, name: str, scale_factor: float = 1.0):
        self.name = name
        self.scale_factor = scale_factor

    @classmethod
    def _cache_key(cls, database: PerfDB) -> tuple:
        return database.cache_key()

    @classmethod
    def _loaded_table(cls, database: PerfDB):
        """Return what loading the lookup table of this op class for ``database`` gave.

        It is the table, or the ``PerfTableReadError`` of a table whose rows cannot be
        read. The error is kept as the table is, so the rows are read once.
        """
        try:
            cls.load_data(database)
        except PerfTableReadError as exc:
            cls._data_cache[cls._cache_key(database)] = exc.with_traceback(None)
            logger.warning("%s", exc)
        return cls._data_cache.get(cls._cache_key(database))

    @classmethod
    def _cached_table(cls, database: PerfDB):
        """Return the loaded lookup table for this op class and database (loads if needed)."""
        data = cls._loaded_table(database)
        if isinstance(data, PerfTableReadError):
            if effective_query_mode(database) == DatabaseMode.SILICON:
                raise database.perf_data_not_available(
                    cls.__name__, str(data)
                ) from data.with_traceback(None)
            return None
        return data

    def _scaled(self, result: PerformanceResult) -> PerformanceResult:
        if self.scale_factor == 1.0:
            return result
        return PerformanceResult(
            float(result) * self.scale_factor,
            energy_mj=result.energy_mj * self.scale_factor,
            source=result.source,
            evidence=result.evidence,
        )

    @staticmethod
    def _evidence_active() -> bool:
        return evidence_active() or execution_mode_check_active()

    def _record_query(
        self,
        result: PerformanceResult,
        *,
        component: str,
        role: str = "leaf",
        requested_key: Mapping[str, Any],
        resolved_key: Mapping[str, Any],
        resolution: str,
        kernel_source: str | None = None,
        exec_mode: str | None = None,
        axes: Sequence[Mapping[str, Any]] = (),
        substitutions: Sequence[Mapping[str, Any]] = (),
        miss_detail: str | None = None,
        row_metadata: Mapping[str, Any] | None = None,
        execution_mode_approximation: bool = False,
    ) -> PerformanceResult:
        """Record one already-resolved query without changing its result.

        The evidence of an estimate is recorded with its ``row_metadata``.
        """
        # A lookup owner may explicitly select a documented legacy approximation.
        # It still records the actual mode and substitution; other queries stay strict.
        if not execution_mode_approximation:
            validate_execution_mode(
                component=component,
                requested=requested_key,
                resolved=resolved_key,
                exec_mode=exec_mode,
                source=result.source,
            )
        record_query(
            query_id=self.name,
            component=component,
            role=role,
            requested_key=requested_key,
            resolved_key=resolved_key,
            kernel_source=kernel_source,
            exec_mode=exec_mode,
            source=result.source,
            resolution=resolution,
            latency_ms=float(result),
            axes=axes,
            substitutions=substitutions,
            miss_detail=miss_detail,
            row_metadata={**(row_metadata or {}), **(result.evidence or {})},
        )
        return result

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        raise NotImplementedError

    @abstractmethod
    def query(self, database: PerfDB) -> PerformanceResult:
        """Resolve latency for this op's shape/kernel from silicon tables (or SOL fallback)."""
        raise NotImplementedError

    def work(self, **shape: Any) -> Work | None:
        """Return the work of one call of this operation, ``None`` where it states none.

        ``shape`` is the part of the call's shape that the operation does not hold.
        """
        return None

    def steps(self, **shape: Any) -> Sequence[tuple[str, Work]] | None:
        """Return the steps of this operation of several calls, ``None`` where it states none.

        A step is a ``(name, work)``: a part of the operation whose work cannot overlap
        the parts before and after it, because each needs the result of the one
        before. The steps come in their order. ``shape`` is that of :meth:`work`.
        """
        return None

    def estimate(self, database: PerfDB, **shape: Any) -> PerformanceResult:
        """Return the estimate of this operation from the hardware description.

        An operation states its work or its steps. The estimate is the price of
        :meth:`work` on the GPU of ``database`` (:func:`price`), or that of
        :meth:`steps` (:func:`price_steps`), with no latency of a collective call or
        of a launch, which a hardware description does not hold: a ``sol`` result
        whose evidence holds what was priced and the terms of its price.

        Raises:
            PerfDataNotAvailableError: the operation states neither.

        Example:
            ``GEMM("proj", 1.0, 1024, 2112, 7168, GEMMQuantMode.fp8_block).estimate(db)``
            on MI355X -> ``PerformanceResult(0.0062, source="sol")``
        """
        work = self.work(**shape)
        if work is not None:
            latency_ms, terms = price(work, database.system_spec)
            return PerformanceResult(
                latency_ms,
                source="sol",
                evidence={"work": asdict(work), "terms": terms},
            )
        steps = self.steps(**shape)
        if steps is None:
            raise database.perf_data_not_available(
                type(self).__name__,
                "the operation states neither work nor steps to estimate",
            )
        latency_ms, terms = price_steps(steps, database.system_spec)
        priced = [
            {"name": name, "work": asdict(work), "terms": step}
            for (name, work), step in zip(steps, terms.pop("steps"))
        ]
        return PerformanceResult(
            latency_ms, source="sol", evidence={"steps": priced, "terms": terms}
        )


def _all_operation_classes() -> list[type[Operation]]:
    found: list[type[Operation]] = []
    pending: list[type[Operation]] = list(Operation.__subclasses__())
    while pending:
        cls = pending.pop()
        found.append(cls)
        pending.extend(cls.__subclasses__())
    return found


def clear_all_op_caches() -> None:
    for subclass in _all_operation_classes():
        subclass._data_cache.clear()
    Operation._load_data_call_count.clear()
