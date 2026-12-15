"""DeepSeek V4 complete attention half-layer operations."""

from __future__ import annotations

from typing import ClassVar

from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.operations.interpolation import (
    bracket_1d_linear,
    bracket_1d_linear_extrapolate,
    interp_1d_linear,
    interp_1d_linear_extrapolate,
)
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.estimator.operations.query import resolve_kernel_source
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op
from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution


def dsv4_attention_op(*, is_prefill: bool, compression_ratio: int) -> str:
    if compression_ratio not in (4, 128):
        raise ValueError("DeepSeek V4 attention compression_ratio must be 4 or 128")
    phase = "prefill" if is_prefill else "decode"
    return f"dsv4_c{compression_ratio}_{phase}_module"


# A requested sequence this far beyond a batch's measured endpoint is not a
# clamp: batch 8 of the 16k-1k walk sits at 16384 while the token cap only
# keeps prefix 8192. A neighbor that measured the long sequence carries the
# shape, scaled by the two batches' ratio at a shared shorter anchor.
_SEQUENCE_SCALE_GAP = 0.25


def _sequence_endpoint_gap(table: dict[int, float], requested: int) -> float:
    """Relative distance outside the measured sequence range, or 0 inside it."""
    sequences = sorted(table)
    if sequences[0] <= requested <= sequences[-1]:
        return 0.0
    nearest = sequences[0] if requested < sequences[0] else sequences[-1]
    if nearest == 0:
        return _SEQUENCE_SCALE_GAP + 1.0
    return abs(requested - nearest) / nearest


def _needs_sequence_scale(table: dict[int, float], requested: int) -> bool:
    return _sequence_endpoint_gap(table, requested) > _SEQUENCE_SCALE_GAP


def _slope_anchored_at_zero(table: dict[int, float], requested: int) -> bool:
    """True when the local chord past this table starts at an empty prefix.

    Prefix 0 is a one-token trace, not a point on the long-context slope.
    Batch 8 of the 8k-1k walk only keeps that point and 8192, so extending it
    would price 9214 from an empty cache instead of a neighbor that measured
    the same prefix.
    """
    sequences = sorted(table)
    if len(sequences) < 2:
        return False
    if requested > sequences[-1]:
        return sequences[-2] == 0
    if requested < sequences[0]:
        return sequences[1] == 0
    return False


def load_dsv4_attention_data(rows, *, op: str) -> dict[tuple, float] | None:
    """Load one V4 attention table keyed by its exact runtime row identity."""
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


def interpolate_batch_sequence(
    data: dict[tuple, float],
    *,
    op: str,
    kernel_source: str,
    requested: dict[str, object],
    sequence_field: str,
) -> tuple[float, dict[str, object], tuple[dict[str, object], ...]] | None:
    """Interpolate a module measured in a server over its batch size and sequence length.

    ``data`` holds the rows of ``op`` by ``(kernel source, *query keys)``; the rows of
    the other query keys of ``requested`` are the candidates. Returns the latency, the
    identity of the row it is read from and the axes of the interpolation, or ``None``
    without a candidate row.
    """
    spec = spec_by_plan_op(op)
    numeric_fields = {"batch_size", sequence_field}
    candidates: list[tuple[int, int, float, dict[str, object]]] = []
    for key, latency in data.items():
        if key[0] != kernel_source:
            continue
        identity = dict(zip(spec.query_key_fields, key[1:], strict=True))
        if any(
            identity[field] != requested[field]
            for field in spec.query_key_fields
            if field not in numeric_fields
        ):
            continue
        candidates.append(
            (
                int(identity["batch_size"]),
                int(identity[sequence_field]),
                float(latency),
                identity,
            )
        )
    if not candidates:
        return None

    requested_batch = int(requested["batch_size"])
    requested_sequence = int(requested[sequence_field])
    by_batch: dict[int, dict[int, float]] = {}
    for batch, sequence, latency, _ in candidates:
        by_batch.setdefault(batch, {})[sequence] = latency

    # A neighbor just past its own endpoint stays the donor. Switching to a
    # farther batch that happens to contain the next token makes the 16k-1k
    # decode walk jump as soon as the prefix leaves 16384.
    donors = {
        batch: table
        for batch, table in by_batch.items()
        if batch != requested_batch
        and _sequence_endpoint_gap(table, requested_sequence) <= _SEQUENCE_SCALE_GAP
    }
    requested_table = by_batch.get(requested_batch)
    if (
        donors
        and requested_table is not None
        and (
            _needs_sequence_scale(requested_table, requested_sequence)
            or _slope_anchored_at_zero(requested_table, requested_sequence)
        )
    ):
        donor = min(donors, key=lambda batch: (abs(batch - requested_batch), batch))
        donor_table = donors[donor]
        donor_sequences = sorted(donor_table)
        lower, upper, weight = bracket_1d_linear_extrapolate(
            donor_sequences, requested_sequence
        )
        donor_latency = interp_1d_linear_extrapolate(
            donor_sequences, donor_table, requested_sequence
        )
        latency = donor_latency
        applied_scale = False
        if requested_table is not None:
            shared = sorted(set(requested_table) & set(donor_table))
            if shared:
                anchor = min(
                    shared,
                    key=lambda value: (abs(value - requested_sequence), value),
                )
                donor_base = donor_table[anchor]
                if donor_base > 0:
                    latency = donor_latency * (requested_table[anchor] / donor_base)
                    applied_scale = True
        if requested_table is not None:
            # A sequence beyond this batch's measured endpoint cannot cost less
            # than that endpoint, even when the donor row is non-monotonic.
            endpoint = max(requested_table)
            if requested_sequence > endpoint:
                latency = max(latency, requested_table[endpoint])
            elif requested_sequence < min(requested_table):
                latency = min(latency, requested_table[min(requested_table)])
        representative = min(
            (item for item in candidates if item[0] == donor),
            key=lambda item: (abs(item[1] - requested_sequence), item[1]),
        )[3]
        if applied_scale:
            batch_lower, batch_upper, batch_weight = donor, requested_batch, 1.0
        else:
            batch_lower, batch_upper, batch_weight = donor, donor, 0.0
        axes = (
            linear_axis(
                "batch_size",
                requested_batch,
                batch_lower,
                batch_upper,
                batch_weight,
            ),
            linear_axis(sequence_field, requested_sequence, lower, upper, weight),
        )
        if applied_scale:
            # The requested batch answers with its row at the shared anchor: its
            # own rows do not reach the requested sequence.
            axes += (
                linear_axis(
                    f"{sequence_field}@batch={requested_batch}",
                    requested_sequence,
                    anchor,
                    anchor,
                    0.0,
                ),
            )
        return latency, representative, axes

    latencies: dict[int, float] = {}
    sequence_axes: dict[int, dict[str, object]] = {}
    for batch, table in by_batch.items():
        sequences = sorted(table)
        # Batch 4 of the 16k-1k walk keeps 8192 and 16384 but loses 17408 to
        # the token cap. A short step past that endpoint follows this batch's
        # own slope. One measured point still clamps.
        gap = _sequence_endpoint_gap(table, requested_sequence)
        if (
            batch == requested_batch
            and len(sequences) >= 2
            and 0 < gap <= _SEQUENCE_SCALE_GAP
            and not _slope_anchored_at_zero(table, requested_sequence)
        ):
            lower, upper, weight = bracket_1d_linear_extrapolate(
                sequences, requested_sequence
            )
            latency = interp_1d_linear_extrapolate(sequences, table, requested_sequence)
            if requested_sequence > sequences[-1]:
                latency = max(latency, table[sequences[-1]])
            elif requested_sequence < sequences[0]:
                latency = min(latency, table[sequences[0]])
        else:
            lower, upper, weight = bracket_1d_linear(sequences, requested_sequence)
            latency = interp_1d_linear(sequences, table, requested_sequence)
        latencies[batch] = latency
        sequence_axes[batch] = linear_axis(
            sequence_field,
            requested_sequence,
            lower,
            upper,
            weight,
        )

    batches = sorted(latencies)
    lower_batch, upper_batch, batch_weight = bracket_1d_linear(batches, requested_batch)
    latency = interp_1d_linear(batches, latencies, requested_batch)
    representative = min(
        candidates,
        key=lambda item: (
            abs(item[0] - requested_batch),
            abs(item[1] - requested_sequence),
            item[0],
            item[1],
        ),
    )[3]
    representative_batch = int(representative["batch_size"])
    axes = (
        linear_axis(
            "batch_size",
            requested_batch,
            lower_batch,
            upper_batch,
            batch_weight,
        ),
        sequence_axes[representative_batch],
        # The other batch of the bracket answers at its own sequence bracket.
        *(
            {**sequence_axes[batch], "name": f"{sequence_field}@batch={batch}"}
            for batch in (lower_batch, upper_batch)
            if batch != representative_batch
        ),
    )
    return latency, representative, axes


class DSV4AttentionModule(Operation):
    """Silicon lookup for one complete c4/c128 attention half-layer."""

    _table_cache: ClassVar[dict[tuple, dict[tuple, float] | None]] = {}

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        is_prefill: bool,
        compression_ratio: int,
        num_heads: int,
        tp_size: int,
        attention_dp_size: int = 1,
        attn_dtype: str = "fp8",
        kv_cache_dtype: str = "fp8",
        kernel_source: str | None = None,
        exec_mode: str = "eager",
    ) -> None:
        super().__init__(name, scale_factor)
        self.op = dsv4_attention_op(
            is_prefill=is_prefill, compression_ratio=compression_ratio
        )
        self.is_prefill = is_prefill
        self.num_heads = num_heads
        self.tp_size = tp_size
        self.attention_dp_size = attention_dp_size
        self.attn_dtype = attn_dtype
        self.kv_cache_dtype = kv_cache_dtype
        self.kernel_source = kernel_source
        self.exec_mode = exec_mode

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        for is_prefill in (True, False):
            for ratio in (4, 128):
                op = dsv4_attention_op(is_prefill=is_prefill, compression_ratio=ratio)
                key = (*cls._cache_key(database), op)
                if key in cls._table_cache:
                    continue
                rows = database.read_rows(op)
                cls._table_cache[key] = load_dsv4_attention_data(rows, op=op)

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        batch_size = int(kwargs["batch_size"])
        sequence = int(kwargs["s"])
        rows = database.model_rows(None, {"num_heads": self.num_heads})
        type(self).load_data(rows)
        cache_key = (*type(self)._cache_key(rows), self.op)
        data = type(self)._table_cache.get(cache_key)
        if not data:
            raise database.perf_data_not_available(self.op, "no complete module table")
        kernel_source = resolve_kernel_source(
            database,
            self.op,
            self.kernel_source,
            quant="fp8",
            exec_mode=self.exec_mode,
        )
        identity = {
            "batch_size": batch_size,
            "extend_len" if self.is_prefill else "prefix_len": sequence,
            "num_heads": self.num_heads,
            "tp_size": self.tp_size,
            "attention_dp_size": self.attention_dp_size,
            "attn_dtype": self.attn_dtype,
            "kv_cache_dtype": self.kv_cache_dtype,
            "exec_mode": self.exec_mode,
        }
        spec = spec_by_plan_op(self.op)
        key = (kernel_source,) + tuple(identity[name] for name in spec.query_key_fields)
        try:
            latency_ms = data[key]
        except KeyError:
            picked = interpolate_batch_sequence(
                data,
                op=self.op,
                kernel_source=kernel_source,
                requested=identity,
                sequence_field=("extend_len" if self.is_prefill else "prefix_len"),
            )
            if picked is None:
                raise database.perf_data_not_available(
                    self.op, f"no compatible row for {identity!r}"
                ) from None
            latency_ms, resolved_identity, axes = picked
        else:
            resolved_identity = identity
            axes = ()
        result = self._scaled(PerformanceResult(latency_ms, source="silicon"))
        return self._record_query(
            result,
            component=self.op,
            requested_key=identity,
            resolved_key=resolved_identity,
            kernel_source=kernel_source,
            exec_mode=self.exec_mode,
            resolution=linear_resolution(axes),
            axes=axes,
        )
