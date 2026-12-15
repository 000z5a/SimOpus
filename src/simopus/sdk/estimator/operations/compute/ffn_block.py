"""Fused dense FFN block (gate + up + down captured under one CUDA graph).

Serving decode runs the whole layer inside a CUDA graph, so the gate/up/down GEMMs
execute back-to-back with no inter-kernel launch gaps. Summing the three GEMMs from
``gemm`` (each timed standalone, launch-inclusive) over-counts the fused step —
worst at low concurrency where launch overhead dominates. This op reads the fused
FFN-block latency from ``ffn_block`` when present; the op factory falls back to
the per-op GEMM sum when it is absent (data without the fused rows is read as before).
"""

from __future__ import annotations

from typing import ClassVar

from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution
from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.contracts.database import GEMMQuantMode
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.operations.interpolation import (
    bracket_1d_linear,
    interp_1d_linear,
)
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.perfdb.files import PerfTableReadError
from simopus.sdk.estimator.operations.query import resolve_kernel_source
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op

_OP = "ffn_block"


def load_ffn_block_data(rows) -> dict | None:
    """rows -> data[kernel_source][quant][exec_mode][hidden_size][intermediate_size][tp_size][num_tokens]."""
    if rows is None:
        return None
    data: dict = {}
    spec = spec_by_plan_op(_OP)
    for row in rows:
        values = row_query_identity(spec, row)
        kernel_source = row_kernel_source(spec, row)
        quant = values["quant"]
        exec_mode = values["exec_mode"]
        hidden_size = values["hidden_size"]
        intermediate_size = values["intermediate_size"]
        tp_size = values["tp_size"]
        num_tokens = values["num_tokens"]
        lat = require_latency_ms(row)
        leaf = (
            data.setdefault(kernel_source, {})
            .setdefault(quant, {})
            .setdefault(exec_mode, {})
            .setdefault(hidden_size, {})
            .setdefault(intermediate_size, {})
            .setdefault(tp_size, {})
        )
        leaf.setdefault(num_tokens, lat)
    return data or None


class FFNBlock(Operation):
    """Fused FFN-block latency from ``ffn_block`` (``query`` returns ``None`` on a miss)."""

    _data_cache: ClassVar[dict] = {}

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        hidden_size: int,
        intermediate_size: int,
        tp_size: int,
        quant_mode: GEMMQuantMode,
        exec_mode: str = "cuda_graph",
        kernel_source: str | None = None,
    ) -> None:
        self.name = name
        self.scale_factor = scale_factor
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.tp_size = int(tp_size)
        self.quant_mode = quant_mode
        self.exec_mode = str(exec_mode)
        self.kernel_source = kernel_source

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        if key in cls._data_cache:
            return
        try:
            rows = database.read_rows("ffn_block")
        except PerfTableReadError:
            raise
        except Exception:
            rows = None
        cls._data_cache[key] = load_ffn_block_data(rows)

    def _token_dict(
        self, data: dict | None, database: PerfDB
    ) -> tuple[dict[int, float] | None, str, str | None]:
        if not data:
            return None, self.exec_mode, self.kernel_source
        kernel_source = resolve_kernel_source(
            database,
            _OP,
            self.kernel_source,
            quant=self.quant_mode.value,
            exec_mode=self.exec_mode,
        )
        quant_table = data.get(kernel_source, {}).get(self.quant_mode.value)
        if not quant_table:
            return None, self.exec_mode, kernel_source
        used_exec_mode = self.exec_mode
        mode_table = quant_table.get(used_exec_mode)
        if not mode_table:
            used_exec_mode, mode_table = next(
                (
                    (candidate, table)
                    for candidate, table in quant_table.items()
                    if table
                ),
                (self.exec_mode, None),
            )
        if not mode_table:
            return None, used_exec_mode, kernel_source
        try:
            return (
                mode_table[self.hidden_size][self.intermediate_size][self.tp_size],
                used_exec_mode,
                kernel_source,
            )
        except KeyError:
            return None, used_exec_mode, kernel_source

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult | None:
        num_tokens = int(kwargs.get("num_tokens", kwargs.get("x", 1)))
        token_dict, used_exec_mode, kernel_source = self._token_dict(
            type(self)._cached_table(database), database
        )
        if not token_dict:
            return None
        requested = {
            "num_tokens": num_tokens,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "tp_size": self.tp_size,
            "quant": self.quant_mode.value,
            "exec_mode": self.exec_mode,
        }
        substitutions = ()
        if used_exec_mode != self.exec_mode:
            substitutions = (
                {
                    "field": "exec_mode",
                    "requested": self.exec_mode,
                    "used": used_exec_mode,
                    "reason": "requested implementation bucket unavailable",
                },
            )
        if num_tokens in token_dict:
            out = self._scaled(
                PerformanceResult(token_dict[num_tokens], source="silicon")
            )
            return self._record_query(
                out,
                component="ffn_block",
                requested_key=requested,
                resolved_key={**requested, "exec_mode": used_exec_mode},
                resolution="exact",
                kernel_source=kernel_source,
                exec_mode=used_exec_mode,
                substitutions=substitutions,
            )
        keys = sorted(token_dict)
        if not keys:
            return None
        lat = interp_1d_linear(keys, token_dict, num_tokens)
        out = self._scaled(PerformanceResult(lat, source="silicon"))
        if not self._evidence_active():
            return out
        lo, hi, weight = bracket_1d_linear(keys, num_tokens)
        axes = (linear_axis("num_tokens", num_tokens, lo, hi, weight),)
        return self._record_query(
            out,
            component="ffn_block",
            requested_key=requested,
            resolved_key={
                **requested,
                "num_tokens": lo,
                "exec_mode": used_exec_mode,
            },
            resolution=linear_resolution(axes),
            kernel_source=kernel_source,
            exec_mode=used_exec_mode,
            axes=axes,
            substitutions=substitutions,
        )
