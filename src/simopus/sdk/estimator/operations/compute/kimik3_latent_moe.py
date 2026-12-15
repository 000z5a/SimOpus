"""Kimi-K3 complete Stable LatentMoE half-layer operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution
from simopus.sdk.perfdb.op_registry import spec_by_plan_op
from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.operations.compute.dsv4_moe import load_dsv4_moe_data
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


def kimik3_latent_moe_op(*, is_prefill: bool) -> str:
    phase = "prefill" if is_prefill else "decode"
    return f"kimik3_latent_moe_{phase}_module"


def interpolate_num_tokens(
    data: Mapping[tuple, float],
    *,
    op: str,
    kernel_source: str,
    requested: Mapping[str, Any],
) -> tuple[float, int, int, float] | None:
    """Interpolate a MoE module row linearly along ``num_tokens``, clamped at the ends.

    ``data`` holds the rows of ``op`` by ``(kernel source, *query keys)``; the rows of
    the other query keys of ``requested`` are the candidates. Returns ``(latency_ms,
    lower, upper, weight)`` of the bracket, or ``None`` without a candidate row.

    Example:
        Rows of 1024 tokens (2.0 ms) and 4096 tokens (5.0 ms) at a request of 2048
        tokens -> ``(3.0, 1024, 4096, 1/3)``
    """
    spec = spec_by_plan_op(op)
    token_index = spec.query_key_fields.index("num_tokens")
    others = [name for name in spec.query_key_fields if name != "num_tokens"]
    by_tokens: dict[int, float] = {}
    for key, latency in data.items():
        if key[0] != kernel_source:
            continue
        values = dict(zip(spec.query_key_fields, key[1:], strict=True))
        if any(values[name] != requested[name] for name in others):
            continue
        by_tokens[int(key[1 + token_index])] = latency
    if not by_tokens:
        return None
    tokens = sorted(by_tokens)
    target = int(requested["num_tokens"])
    lower, upper, weight = bracket_1d_linear(tokens, target)
    return interp_1d_linear(tokens, by_tokens, target), lower, upper, weight


class Kimik3LatentMoEModule(Operation):
    """Silicon lookup for one complete Kimi-K3 ``layers.N.mlp`` Stable LatentMoE."""

    _table_cache: ClassVar[dict[tuple, dict[tuple, float] | None]] = {}

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        is_prefill: bool,
        hidden_size: int,
        routed_expert_hidden_size: int,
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
        self.op = kimik3_latent_moe_op(is_prefill=is_prefill)
        self.hidden_size = hidden_size
        self.routed_expert_hidden_size = routed_expert_hidden_size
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

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        for is_prefill in (True, False):
            op = kimik3_latent_moe_op(is_prefill=is_prefill)
            key = (*cls._cache_key(database), op)
            if key in cls._table_cache:
                continue
            rows = database.read_rows(op)
            cls._table_cache[key] = load_dsv4_moe_data(rows, op=op)

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        num_tokens = int(kwargs["num_tokens"])
        rows = database.model_rows(
            None,
            {
                "hidden_size": self.hidden_size,
                "routed_expert_hidden_size": self.routed_expert_hidden_size,
                "num_experts": self.num_experts,
                "num_shared_experts": self.num_shared_experts,
                "num_experts_per_tok": self.num_experts_per_tok,
                "moe_intermediate_size": self.moe_intermediate_size,
                "quant": self.quant,
            },
        )
        type(self).load_data(rows)
        cache_key = (*type(self)._cache_key(rows), self.op)
        data = type(self)._table_cache.get(cache_key)
        if not data:
            raise database.perf_data_not_available(self.op, "no complete module table")
        kernel_source = resolve_kernel_source(
            database,
            self.op,
            self.kernel_source,
            quant="mxfp4",
            exec_mode=self.exec_mode,
        )
        identity = {
            "num_tokens": num_tokens,
            "hidden_size": self.hidden_size,
            "routed_expert_hidden_size": self.routed_expert_hidden_size,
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
        ordered = (kernel_source,) + tuple(
            identity[name] for name in spec.query_key_fields
        )
        if ordered in data:
            latency_ms = data[ordered]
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
        try:
            picked = interpolate_num_tokens(
                data, op=self.op, kernel_source=kernel_source, requested=identity
            )
        except KeyError as exc:
            raise database.perf_data_not_available(
                self.op, f"no num_tokens coverage for {identity!r}"
            ) from exc
        if picked is None:
            raise database.perf_data_not_available(
                self.op, f"no exact row for {identity!r}"
            )
        latency_ms, lo, hi, weight = picked
        result = self._scaled(PerformanceResult(latency_ms, source="silicon"))
        if not self._evidence_active():
            return result
        axes = (linear_axis("num_tokens", num_tokens, lo, hi, weight),)
        return self._record_query(
            result,
            component=self.op,
            requested_key=identity,
            resolved_key={**identity, "num_tokens": lo},
            kernel_source=kernel_source,
            exec_mode=self.exec_mode,
            resolution=linear_resolution(axes),
            axes=axes,
        )


class Kimik3DecodeComponent(Operation):
    """One independently measured Kimi-K3 decode component."""

    _data_cache: ClassVar[dict[tuple, dict[tuple, float] | None]] = {}
    _op_family = "kimik3_decode_component"

    def __init__(
        self,
        name: str,
        *,
        component: str,
        tp_size: int,
        moe_ep_size: int,
        exec_mode: str = "cuda_graph",
        kernel_source: str = "rocprof",
    ) -> None:
        super().__init__(name)
        self.component = component
        self.tp_size = tp_size
        self.moe_ep_size = moe_ep_size
        self.exec_mode = exec_mode
        self.kernel_source = kernel_source

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        if key in cls._data_cache:
            return
        rows = database.read_rows("kimik3_decode_component")
        if rows is None:
            cls._data_cache[key] = None
            return
        spec = spec_by_plan_op("kimik3_decode_component")
        data: dict[tuple, float] = {}
        for row in rows:
            values = row_query_identity(spec, row)
            data[
                (
                    row_kernel_source(spec, row),
                    values["component"],
                    values["tp_size"],
                    values["moe_ep_size"],
                    values["exec_mode"],
                    values["batch_size"],
                )
            ] = require_latency_ms(row)
        cls._data_cache[key] = data

    def query(self, database: PerfDB, *, batch_size: int) -> PerformanceResult:
        type(self).load_data(database)
        data = type(self)._data_cache.get(type(self)._cache_key(database))
        if not data:
            raise database.perf_data_not_available(
                "kimik3_decode_component", "no component table"
            )
        prefix = (
            self.kernel_source,
            self.component,
            self.tp_size,
            self.moe_ep_size,
            self.exec_mode,
        )
        grid = {
            int(key[5]): latency for key, latency in data.items() if key[:5] == prefix
        }
        if not grid:
            raise database.perf_data_not_available(
                "kimik3_decode_component",
                f"no rows for component={self.component!r},tp={self.tp_size},"
                f"ep={self.moe_ep_size}",
            )
        keys = sorted(grid)
        axes: tuple[dict[str, object], ...] = ()
        if batch_size in grid:
            latency = grid[batch_size]
        else:
            latency = interp_1d_linear(keys, grid, batch_size)
            axes = (
                linear_axis(
                    "batch_size", batch_size, *bracket_1d_linear(keys, batch_size)
                ),
            )
        requested = {
            "component": self.component,
            "batch_size": batch_size,
            "tp_size": self.tp_size,
            "moe_ep_size": self.moe_ep_size,
            "exec_mode": self.exec_mode,
        }
        return self._record_query(
            PerformanceResult(float(latency), source="silicon"),
            component="kimik3_decode_component",
            requested_key=requested,
            resolved_key=requested,
            kernel_source=self.kernel_source,
            exec_mode=self.exec_mode,
            resolution=linear_resolution(axes),
            axes=axes,
        )
