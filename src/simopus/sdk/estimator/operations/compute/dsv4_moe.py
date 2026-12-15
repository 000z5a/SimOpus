"""DeepSeek V4 complete MoE half-layer operations."""

from __future__ import annotations

from typing import ClassVar

from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.estimator.operations.query import resolve_kernel_source
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op


def dsv4_moe_op(*, is_prefill: bool) -> str:
    phase = "prefill" if is_prefill else "decode"
    return f"dsv4_moe_{phase}_module"


def load_dsv4_moe_data(rows, *, op: str) -> dict[tuple, float] | None:
    """Load one V4 MoE table keyed by its exact runtime row identity."""
    if rows is None:
        return None
    if not rows:
        return {}
    spec = spec_by_plan_op(op)
    data: dict[tuple, float] = {}
    for row in rows:
        values = row_query_identity(spec, row)
        key = (row_kernel_source(spec, row),) + tuple(
            values[name] for name in spec.query_key_fields
        )
        data[key] = require_latency_ms(row)
    return data


class DSV4MoEModule(Operation):
    """Silicon lookup for one complete DeepSeek V4 MoE half-layer."""

    _table_cache: ClassVar[dict[tuple, dict[tuple, float] | None]] = {}

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        is_prefill: bool,
        hidden_size: int,
        num_experts: int,
        num_shared_experts: int,
        num_experts_per_tok: int,
        moe_intermediate_size: int,
        quant: str,
        moe_tp_size: int,
        moe_ep_size: int,
        distribution: str,
        kernel_source: str | None = None,
        exec_mode: str = "eager",
    ) -> None:
        super().__init__(name, scale_factor)
        self.op = dsv4_moe_op(is_prefill=is_prefill)
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.quant = quant
        self.moe_tp_size = moe_tp_size
        self.moe_ep_size = moe_ep_size
        self.distribution = distribution
        self.kernel_source = kernel_source
        self.exec_mode = exec_mode

    def _model_rows(self, database: PerfDB):
        """The module rows of the runs, completed with what the model determines."""
        return database.model_rows(
            None,
            {
                "hidden_size": self.hidden_size,
                "num_experts": self.num_experts,
                "num_shared_experts": self.num_shared_experts,
                "num_experts_per_tok": self.num_experts_per_tok,
                "moe_intermediate_size": self.moe_intermediate_size,
                "quant": self.quant,
            },
        )

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        for is_prefill in (True, False):
            op = dsv4_moe_op(is_prefill=is_prefill)
            key = (*cls._cache_key(database), op)
            if key in cls._table_cache:
                continue
            rows = database.read_rows(op)
            cls._table_cache[key] = load_dsv4_moe_data(rows, op=op)

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        num_tokens = int(kwargs["num_tokens"])
        rows = self._model_rows(database)
        type(self).load_data(rows)
        cache_key = (*type(self)._cache_key(rows), self.op)
        data = type(self)._table_cache.get(cache_key)
        if not data:
            raise database.perf_data_not_available(self.op, "no complete module table")
        kernel_source = resolve_kernel_source(
            database,
            self.op,
            self.kernel_source,
            quant="fp4",
            exec_mode=self.exec_mode,
        )
        identity = {
            "num_tokens": num_tokens,
            "hidden_size": self.hidden_size,
            "num_experts": self.num_experts,
            "num_shared_experts": self.num_shared_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "moe_intermediate_size": self.moe_intermediate_size,
            "quant": self.quant,
            "moe_tp_size": self.moe_tp_size,
            "moe_ep_size": self.moe_ep_size,
            "distribution": self.distribution,
            "exec_mode": self.exec_mode,
        }
        spec = spec_by_plan_op(self.op)
        key = (kernel_source,) + tuple(identity[name] for name in spec.query_key_fields)
        try:
            latency_ms = data[key]
        except KeyError:
            raise database.perf_data_not_available(
                self.op, f"no exact row for {identity!r}"
            ) from None
        result = self._scaled(PerformanceResult(latency_ms, source="silicon"))
        return self._record_query(
            result,
            component=self.op,
            requested_key=identity,
            resolved_key=identity,
            kernel_source=kernel_source,
            exec_mode=self.exec_mode,
            resolution="exact",
        )
