"""Silicon-backed Kimi Delta Attention module operation."""

from __future__ import annotations

from typing import ClassVar

from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution
from simopus.sdk.contracts.database import GEMMQuantMode
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.operations.interpolation import (
    bracket_1d_linear,
    interp_1d_linear,
)
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.estimator.operations.query import resolve_kernel_source
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op

_PREFILL_OP = "kda_prefill_module"
_DECODE_OP = "kda_decode_module"


def _load_kda_rows(rows, *, is_prefill: bool) -> dict[tuple, float] | None:
    if rows is None:
        return None
    op = _PREFILL_OP if is_prefill else _DECODE_OP
    spec = spec_by_plan_op(op)
    data: dict[tuple, float] = {}
    for row in rows:
        values = row_query_identity(spec, row)
        key = (
            row_kernel_source(spec, row),
            values["exec_mode"],
            values["attn_dtype"],
            values["conv_state_dtype"],
            values["temporal_state_dtype"],
            values["quant"],
            values["num_heads"],
            values["head_dim"],
        )
        if is_prefill:
            key += (values["extend_len"], values["batch_size"])
        else:
            key += (values["batch_size"],)
        data[key] = require_latency_ms(row)
    return data


def _interp_1d(rows: list[tuple[int, float]], requested: int) -> float | None:
    if not rows:
        return None
    table = {int(x): float(lat) for x, lat in rows}
    if requested in table:
        return table[requested]
    xs = sorted(table)
    if len(xs) == 1:
        return table[xs[0]]
    return interp_1d_linear(xs, table, requested)


def _axis(name: str, rows: list[tuple[int, float]], requested: int) -> dict:
    """The bracket of ``requested`` on the measured coordinates of ``rows``."""
    return linear_axis(
        name, requested, *bracket_1d_linear(sorted(x for x, _ in rows), requested)
    )


class KDAModule(Operation):
    """Full KDA projection, recurrent kernel, norm/gate, and output projection."""

    _prefill_cache: ClassVar[dict] = {}
    _decode_cache: ClassVar[dict] = {}
    _op_family = "kda_module"

    def __init__(
        self,
        name: str,
        *,
        is_prefill: bool,
        num_heads: int,
        head_dim: int,
        attn_dtype: str,
        conv_state_dtype: str,
        temporal_state_dtype: str,
        gemm_quant_mode: GEMMQuantMode,
        exec_mode: str,
        kernel_source: str | None = None,
        model_path: str | None = None,
    ) -> None:
        super().__init__(name)
        # The model whose module rows are read; None reads the rows of every model of the runs.
        self.model_path = model_path
        self.is_prefill = is_prefill
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.attn_dtype = attn_dtype
        self.conv_state_dtype = conv_state_dtype
        self.temporal_state_dtype = temporal_state_dtype
        self.gemm_quant_mode = gemm_quant_mode
        self.exec_mode = exec_mode
        self.kernel_source = kernel_source

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        if key in cls._prefill_cache and key in cls._decode_cache:
            return
        cls._prefill_cache[key] = _load_kda_rows(
            database.read_rows("kda_prefill_module"),
            is_prefill=True,
        )
        cls._decode_cache[key] = _load_kda_rows(
            database.read_rows("kda_decode_module"),
            is_prefill=False,
        )

    def _model_rows(self, database: PerfDB):
        """The rows of this operation's model, completed with what the model determines."""
        return database.model_rows(
            self.model_path,
            {
                "attn_dtype": self.attn_dtype,
                "conv_state_dtype": self.conv_state_dtype,
                "temporal_state_dtype": self.temporal_state_dtype,
                "quant": self.gemm_quant_mode.value,
                "head_dim": self.head_dim,
            },
        )

    def _prefix(self, database: PerfDB) -> tuple:
        op = _PREFILL_OP if self.is_prefill else _DECODE_OP
        kernel_source = resolve_kernel_source(
            database,
            op,
            self.kernel_source,
            quant="fp8",
            exec_mode=self.exec_mode,
        )
        return (
            kernel_source,
            self.exec_mode,
            self.attn_dtype,
            self.conv_state_dtype,
            self.temporal_state_dtype,
            self.gemm_quant_mode.value,
            self.num_heads,
            self.head_dim,
        )

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        rows = self._model_rows(database)
        type(self).load_data(rows)
        batch = int(kwargs["batch_size"])
        op = _PREFILL_OP if self.is_prefill else _DECODE_OP
        data = (
            type(self)._prefill_cache if self.is_prefill else type(self)._decode_cache
        ).get(type(self)._cache_key(rows))
        prefix = self._prefix(database)
        requested = {
            "batch_size": batch,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "attn_dtype": self.attn_dtype,
            "conv_state_dtype": self.conv_state_dtype,
            "temporal_state_dtype": self.temporal_state_dtype,
            "quant": self.gemm_quant_mode.value,
            "exec_mode": self.exec_mode,
        }
        if not data:
            raise database.perf_data_not_available(op, "no KDA silicon module table")

        axes: tuple[dict, ...] = ()
        if self.is_prefill:
            extend_len = int(kwargs["s"])
            requested["extend_len"] = extend_len
            exact = prefix + (extend_len, batch)
            if exact in data:
                latency = data[exact]
            else:
                by_batch: dict[int, list[tuple[int, float]]] = {}
                for key, row_latency in data.items():
                    if key[:8] == prefix:
                        by_batch.setdefault(int(key[9]), []).append(
                            (int(key[8]), row_latency)
                        )
                batch_rows = [
                    (known_batch, value)
                    for known_batch, seq_rows in by_batch.items()
                    if (value := _interp_1d(seq_rows, extend_len)) is not None
                ]
                latency = _interp_1d(batch_rows, batch)
                if latency is not None:
                    batch_axis = _axis("batch_size", batch_rows, batch)
                    axes = (
                        *(
                            _axis(
                                f"extend_len@batch={known}",
                                by_batch[known],
                                extend_len,
                            )
                            for known in dict.fromkeys(
                                (batch_axis["lower"], batch_axis["upper"])
                            )
                        ),
                        batch_axis,
                    )
        else:
            exact = prefix + (batch,)
            if exact in data:
                latency = data[exact]
            else:
                batch_rows = [
                    (int(key[8]), row_latency)
                    for key, row_latency in data.items()
                    if key[:8] == prefix
                ]
                latency = _interp_1d(batch_rows, batch)
                if latency is not None:
                    axes = (_axis("batch_size", batch_rows, batch),)

        if latency is None:
            raise database.perf_data_not_available(
                op,
                "no exact KDA categorical identity "
                f"for heads={self.num_heads}, head_dim={self.head_dim}, "
                f"exec_mode={self.exec_mode}",
            )
        result = PerformanceResult(float(latency), source="silicon")
        return self._record_query(
            result,
            component=op,
            requested_key=requested,
            resolved_key=requested,
            kernel_source=str(prefix[0]),
            exec_mode=self.exec_mode,
            resolution=linear_resolution(axes),
            axes=axes,
        )
