"""The two stages of a Qwen4-Exp decoder layer, measured inside the server.

The rows are those of the ``server_modules`` Collection of Qwen3.8-Flash-Next: a
``ServerAttnModule`` row per attention stage (``gdn``, ``gdn_ple``, ``qsa``) and a
``MoeModule`` row per FFN stage. They are looked up as the other modules measured in a
server are: an attention stage over its batch size and sequence length
(:func:`~simopus.sdk.estimator.operations.compute.dsv4_attention.interpolate_batch_sequence`),
an FFN stage over its tokens
(:func:`~simopus.sdk.estimator.operations.compute.kimik3_latent_moe.interpolate_num_tokens`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.operations.compute.dsv4_attention import (
    interpolate_batch_sequence,
    load_dsv4_attention_data,
)
from simopus.sdk.estimator.operations.compute.kimik3_latent_moe import (
    interpolate_num_tokens,
)
from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.perfdb.op_registry import spec_by_plan_op
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.estimator.operations.query import resolve_kernel_source

PHASES = ("prefill", "decode")
ATTENTION_OPS = tuple(
    f"qwen4exp_{group}_{phase}_module"
    for phase in PHASES
    for group in ("gdn", "gdn_ple", "qsa")
)
MOE_OPS = tuple(f"qwen4exp_moe_{phase}_module" for phase in PHASES)
STAGE_OPS = (*ATTENTION_OPS, *MOE_OPS)


class Qwen4ExpStage(Operation):
    """One attention or FFN stage of a Qwen4-Exp decoder layer.

    A stored point answers exactly; another point is interpolated between the stored
    points of the same other query keys, and the result records how. The rows are those
    of the model the shape names.
    """

    _table_cache: ClassVar[dict[tuple, dict[tuple, float] | None]] = {}

    def __init__(self, name: str, *, op: str, shape: Mapping[str, Any]) -> None:
        super().__init__(name)
        self.op = op
        self.identity = spec_by_plan_op(op).plan_identity(shape)

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        for op in STAGE_OPS:
            key = (*cls._cache_key(database), op)
            if key not in cls._table_cache:
                cls._table_cache[key] = load_dsv4_attention_data(
                    database.read_rows(op), op=op
                )

    def query(self, database: PerfDB) -> PerformanceResult:
        spec = spec_by_plan_op(self.op)
        rows = database.model_rows(str(self.identity["model_path"]))
        type(self).load_data(rows)
        data = type(self)._table_cache.get((*type(self)._cache_key(rows), self.op))
        if not data:
            raise database.perf_data_not_available(
                self.op, "no stage rows of the model"
            )
        exec_mode = str(self.identity["exec_mode"])
        kernel_source = resolve_kernel_source(
            database,
            self.op,
            None,
            quant=spec.resolve_dispatch_quant(None),
            exec_mode=exec_mode,
        )
        requested = {name: self.identity[name] for name in spec.query_key_fields}
        exact = data.get((kernel_source, *requested.values()))
        resolved: Mapping[str, Any] = requested
        axes: tuple[Mapping[str, Any], ...] = ()
        if exact is not None:
            latency_ms = exact
        elif self.op in MOE_OPS:
            tokens = interpolate_num_tokens(
                data, op=self.op, kernel_source=kernel_source, requested=requested
            )
            if tokens is None:
                raise database.perf_data_not_available(
                    self.op, f"no row for {requested!r}"
                )
            latency_ms, lower, upper, weight = tokens
            resolved = {**requested, "num_tokens": lower}
            axes = (
                linear_axis(
                    "num_tokens", requested["num_tokens"], lower, upper, weight
                ),
            )
        else:
            picked = interpolate_batch_sequence(
                data,
                op=self.op,
                kernel_source=kernel_source,
                requested=dict(requested),
                sequence_field="extend_len"
                if "extend_len" in requested
                else "prefix_len",
            )
            if picked is None:
                raise database.perf_data_not_available(
                    self.op, f"no row for {requested!r}"
                )
            latency_ms, resolved, axes = picked
        return self._record_query(
            self._scaled(PerformanceResult(latency_ms, source="silicon")),
            component=self.op,
            requested_key=requested,
            resolved_key=resolved,
            kernel_source=kernel_source,
            exec_mode=exec_mode,
            resolution=linear_resolution(axes) if axes else "exact",
            axes=axes,
        )


__all__ = ["ATTENTION_OPS", "MOE_OPS", "STAGE_OPS", "Qwen4ExpStage"]
