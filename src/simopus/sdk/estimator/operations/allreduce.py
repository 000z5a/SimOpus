"""All-reduce of a tensor-parallel group: the rows of ``allreduce`` and their lookup."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.estimator.operations.interpolation import (
    bracket_1d_linear_extrapolate,
    interp_1d_linear_extrapolate,
)
from simopus.sdk.estimator.operations.query import require_silicon_or
from simopus.sdk.perfdb.database import database_name
from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.operations.decode_trace import (
    is_full_trace as _decode_trace_full,
)
from simopus.sdk.estimator.operations.decode_trace import line as _decode_trace_line
from simopus.sdk.estimator.operations.work import Work
from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op

if TYPE_CHECKING:
    from simopus.sdk.perfdb.database import PerfDB

logger = logging.getLogger(__name__)


def load_allreduce_data(rows) -> dict | None:
    """Parse ``allreduce`` rows into ``data[kernel_source][tensor_dtype][tp_size][size_bytes] -> latency_ms``."""
    if rows is None:
        return None
    # Plain dict at leaves so missing (tp_size, size) does not auto-resolve to 0.0.
    data: dict = {}
    spec = spec_by_plan_op("allreduce")
    for row in rows:
        values = row_query_identity(spec, row)
        ks = row_kernel_source(spec, row)
        tensor_dtype = values["tensor_dtype"]
        tp_size = values["tp_size"]
        size = values["size_bytes"]
        latency = require_latency_ms(row)
        by_ks = data.setdefault(ks, {})
        by_dt = by_ks.setdefault(tensor_dtype, {})
        by_rank = by_dt.setdefault(tp_size, {})
        if size in by_rank:
            continue
        by_rank[size] = latency
    return data


def nearest_allreduce_latency_ms(
    data: dict,
    *,
    ks: str,
    tensor_dtype: str,
    tp_size: int,
    size_bytes: int,
) -> float | None:
    """The latency of :func:`nearest_allreduce_pick` only."""
    picked = nearest_allreduce_pick(
        data, ks=ks, tensor_dtype=tensor_dtype, tp_size=tp_size, size_bytes=size_bytes
    )
    return None if picked is None else picked[0]


def nearest_allreduce_pick(
    data: dict,
    *,
    ks: str,
    tensor_dtype: str,
    tp_size: int,
    size_bytes: int,
) -> tuple[float, int, int] | None:
    """
    Return ``(latency_ms, picked_tp_size, size_bracket_lo)`` for silicon-backed lookup.

    Order: match ``kernel_source`` + ``tensor_dtype``, then **nearest** ``tp_size`` bucket, then
    **linear interpolation** in ``size_bytes`` over that bucket's sorted grid (linear
    extrapolation outside ``[min_size, max_size]``).
    ``size_bracket_lo`` is the low-end grid point used for the size axis (for tracing).
    """
    try:
        by_rank = data[ks][tensor_dtype]
    except KeyError:
        return None
    if not by_rank:
        return None
    rank_pick = min(by_rank.keys(), key=lambda r: abs(r - tp_size))
    sizes = by_rank[rank_pick]
    if not sizes:
        return None
    sorted_sizes = sorted(sizes.keys())
    lat = interp_1d_linear_extrapolate(sorted_sizes, sizes, size_bytes)
    s_lo, _, _ = bracket_1d_linear_extrapolate(sorted_sizes, size_bytes)
    return float(lat), int(rank_pick), int(s_lo)


class Allreduce(Operation):
    """
    All-reduce of a tensor-parallel group; resolves latency via :meth:`query`.

    ``kernel_source`` is optional: PerfDB rows are stored under ``"rccl"`` (collector
    default). Pass it only when reading data that uses a different bucket key.

    Example::

        op = Allreduce("tp_ar", 1.0, size_bytes=67108864, tp_size=8)
        op.query(db)  # PerformanceResult(2.10, source="silicon")
    """

    _data_cache: ClassVar[dict] = {}
    _op_family = "allreduce"

    def __init__(
        self,
        name: str,
        scale_factor: float,
        size_bytes: int,
        tp_size: int,
        tensor_dtype: str = "bfloat16",
        kernel_source: str | None = None,
        *,
        trace_context: str | None = None,
    ):
        super().__init__(name, scale_factor)
        self.size_bytes = size_bytes
        self.tp_size = tp_size
        self.tensor_dtype = tensor_dtype
        # ``allreduce`` rows use ``kernel_source="rccl"`` (see collector comm hooks).
        # An all-reduce is not routed through GEMM-style dispatch; only set when overriding table keys.
        self.kernel_source = kernel_source
        self.trace_context = trace_context

    def work(self) -> Work:
        """Return what enters one GPU of the group in the call.

        The sum of the other GPUs' parts is as large as the tensor, so ``size_bytes``
        enter each GPU of a group of several; a group of one crosses no link.

        Example:
            ``Allreduce("tp_ar", 1.0, size_bytes=67108864, tp_size=8).work()`` ->
            ``Work(link_bytes=67108864, collective_calls=1)``
        """
        return Work(
            link_bytes=self.size_bytes if self.tp_size > 1 else 0, collective_calls=1
        )

    def query(self, database: PerfDB) -> PerformanceResult:
        data = type(self)._cached_table(database)
        size_bytes, tp_size = self.size_bytes, self.tp_size
        tensor_dtype = self.tensor_dtype
        ks = self.kernel_source or "rccl"

        if data is None:
            return self._estimated(
                database, f"size={size_bytes}", ks, "no_allreduce_table"
            )

        try:
            lat = data[ks][tensor_dtype][tp_size][size_bytes]
            out = self._scaled(PerformanceResult(lat, source="silicon"))
            self._trace_allreduce(database, ks, "exact", tp_size, size_bytes, out)
            return out
        except KeyError:
            picked = nearest_allreduce_pick(
                data,
                ks=ks,
                tensor_dtype=tensor_dtype,
                tp_size=tp_size,
                size_bytes=size_bytes,
            )
            if picked is not None:
                lat, rank_pick, size_pick = picked
                out = self._scaled(PerformanceResult(lat, source="silicon"))
                # A measured size is its own point, not a bracket with a neighbour.
                measured = size_bytes in data[ks][tensor_dtype][rank_pick]
                axes: tuple[dict[str, object], ...] = ()
                if self._evidence_active():
                    sizes = sorted(data[ks][tensor_dtype][rank_pick].keys())
                    size_lo, size_hi, size_weight = (
                        (size_bytes, size_bytes, 0.0)
                        if measured
                        else bracket_1d_linear_extrapolate(sizes, size_bytes)
                    )
                    axes = (
                        {
                            "name": "tp_size",
                            "method": "nearest",
                            "requested": tp_size,
                            "lower": rank_pick,
                            "upper": rank_pick,
                            "weight": 0.0,
                        },
                        linear_axis(
                            "size_bytes",
                            size_bytes,
                            size_lo,
                            size_hi,
                            size_weight,
                        ),
                    )
                self._trace_allreduce(
                    database,
                    ks,
                    "linear_size_nearest_tp_size",
                    rank_pick,
                    size_bytes if measured else size_pick,
                    out,
                    requested_tp_size=tp_size,
                    requested_size=size_bytes,
                    axes=axes,
                )
                return out
            return self._estimated(
                database,
                f"ks={ks},tensor_dtype={tensor_dtype},tp_size={tp_size},size={size_bytes}",
                ks,
                "sol_fallback",
            )

    def _estimated(
        self, database: PerfDB, detail: str, ks: str, mode: str
    ) -> PerformanceResult:
        """Answer the miss ``detail`` with the estimate; in SILICON it is raised."""
        out = self._scaled(
            require_silicon_or(
                database, "allreduce", detail, lambda: self.estimate(database)
            )
        )
        self._trace_allreduce(database, ks, mode, self.tp_size, self.size_bytes, out)
        return out

    def _trace_allreduce(
        self,
        database: PerfDB,
        ks: str,
        mode: str,
        eff_tp_size: int,
        eff_size: int,
        out: PerformanceResult,
        *,
        requested_tp_size: int | None = None,
        requested_size: int | None = None,
        axes: tuple[dict[str, object], ...] = (),
    ) -> None:
        ms, source = float(out), out.source
        requested_tp_size = (
            eff_tp_size if requested_tp_size is None else requested_tp_size
        )
        requested_size = eff_size if requested_size is None else requested_size
        if source == "sol":
            resolution = "sol"
        elif mode == "exact":
            resolution = "exact"
        else:
            resolution = linear_resolution(axes)
        self._record_query(
            out,
            component="allreduce",
            requested_key={
                "tp_size": requested_tp_size,
                "size_bytes": requested_size,
                "tensor_dtype": self.tensor_dtype,
            },
            resolved_key={
                "tp_size": eff_tp_size,
                "size_bytes": eff_size,
                "tensor_dtype": self.tensor_dtype,
            },
            kernel_source=ks,
            resolution=resolution,
            axes=axes,
            substitutions=(
                (
                    {
                        "field": "tp_size",
                        "requested": requested_tp_size,
                        "used": eff_tp_size,
                        "reason": "nearest collected all-reduce TP size",
                    },
                )
                if eff_tp_size != requested_tp_size
                else ()
            ),
            miss_detail=None
            if resolution in {"exact", "interpolated", "extrapolated"}
            else mode,
        )
        if not _decode_trace_full():
            return
        if self.trace_context != "decode":
            return
        req = ""
        if requested_tp_size is not None and requested_size is not None:
            req = f" requested_tp_size={requested_tp_size} requested_size_bytes={requested_size}"
        _decode_trace_line(
            "decode allreduce op=%s family=allreduce database=%s mode=%s kernel_source=%s tensor_dtype=%s "
            "picked_tp_size=%s picked_size_bytes=%s latency_ms=%.6f source=%s%s",
            self.name,
            database_name(database),
            mode,
            ks,
            self.tensor_dtype,
            eff_tp_size,
            eff_size,
            ms,
            source,
            req,
        )

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        cls._load_data_call_count[cls.__name__] = (
            cls._load_data_call_count.get(cls.__name__, 0) + 1
        )
        if key in cls._data_cache:
            return
        cls._data_cache[key] = load_allreduce_data(database.read_rows("allreduce"))
