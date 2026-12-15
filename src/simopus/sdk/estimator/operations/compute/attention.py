"""Dense attention as an operator: the prefill and decode rows of ``attn``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.operations.interpolation import (
    bracket_1d_linear,
    interp_1d_linear,
)
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.estimator.operations.query import (
    require_silicon_or,
    resolve_kernel_source,
)
from simopus.sdk.perfdb.database import database_name
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op
from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.operations.decode_trace import (
    is_full_trace as _decode_trace_full,
)
from simopus.sdk.estimator.operations.decode_trace import line as _decode_trace_line
from simopus.sdk.estimator.operations.work import ELEMENT_BYTES, Work, precision
from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution

_PREFILL_OP = "attn_prefill"
_DECODE_OP = "attn_decode"

# Attention PerfDB key layout (9-tuple):
#   (kernel_source, exec_mode, batch, seq, num_heads, num_kv_heads, head_dim, attn_dtype, kv_cache_dtype)
# seq is extend_len (prefill) or prefix_len (decode); index 3 in both.
_ATTN_SEQ_IDX = 3


def _interp_seq(rows: list[tuple[int, float]], seq: int) -> float | None:
    """Linear interpolation on ``(seq, latency_ms)`` rows (clamped at grid ends)."""
    if not rows:
        return None
    table = {int(s): float(lat) for s, lat in rows}
    if seq in table:
        return table[seq]
    xs = sorted(table)
    if len(xs) == 1:
        return table[xs[0]]
    return interp_1d_linear(xs, table, seq)


def _bilinear_batch_seq(
    rows: list[tuple[int, int, float]], batch: int, seq: int
) -> float | None:
    """2-D linear interpolation: interp ``seq`` within each batch, then interp across batches.

    Clamped at grid ends (mirrors the MLA-module lookup). Exact grid points return their value.
    """
    by_batch: dict[int, list[tuple[int, float]]] = {}
    for b, s, lat in rows:
        by_batch.setdefault(int(b), []).append((int(s), float(lat)))
    if not by_batch:
        return None

    def _lat_at_batch(b: int) -> float | None:
        return _interp_seq(by_batch.get(b, []), seq)

    if batch in by_batch:
        exact = _lat_at_batch(batch)
        if exact is not None:
            return exact
    known = sorted(by_batch)
    if len(known) == 1:
        return _lat_at_batch(known[0])
    xs: list[int] = []
    ys: list[float] = []
    for b in known:
        lat = _lat_at_batch(b)
        if lat is not None:
            xs.append(b)
            ys.append(lat)
    if not xs:
        return None
    if batch in xs:
        return ys[xs.index(batch)]
    return interp_1d_linear(xs, dict(zip(xs, ys)), batch)


def _select_layout_rows(
    data: dict,
    ks: str,
    exec_mode: str,
    *,
    attn_dtype: str,
    kv_cache_dtype: str,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
) -> list[tuple[int, int, float, tuple]]:
    """Rows ``(batch, seq, lat, key)`` at the nearest ``(num_heads, num_kv_heads)`` head layout.

    Head layout is categorical (model geometry), so it is matched exactly on ``head_dim`` and
    nearest on ``(num_heads, num_kv_heads)``; the numeric ``batch`` / ``seq`` axes are left for
    :func:`_bilinear_batch_seq` to interpolate.
    """
    by_layout: dict[tuple[int, int], list[tuple[int, int, float, tuple]]] = {}
    for key, lat in data.items():
        if len(key) != 9:
            continue
        k_ks, k_mode, k_bs, k_seq, k_nh, k_nkv, k_hd, k_ad, k_kv = key
        if (
            k_ks != ks
            or k_mode != exec_mode
            or k_ad != attn_dtype
            or k_kv != kv_cache_dtype
            or k_hd != head_dim
        ):
            continue
        by_layout.setdefault((int(k_nh), int(k_nkv)), []).append(
            (int(k_bs), int(k_seq), float(lat), key)
        )
    if not by_layout:
        return []
    layout = min(
        by_layout, key=lambda lay: abs(lay[0] - num_heads) + abs(lay[1] - num_kv_heads)
    )
    return by_layout[layout]


def _attention_axes(
    rows: list[tuple[int, int, float, tuple]],
    *,
    batch: int,
    seq: int,
    num_heads: int,
    num_kv_heads: int,
) -> tuple[dict[str, object], ...]:
    if not rows:
        return ()
    first_key = rows[0][3]
    picked_heads = int(first_key[4])
    picked_kv_heads = int(first_key[5])
    batch_keys = sorted({row[0] for row in rows})
    b0, b1, wb = bracket_1d_linear(batch_keys, batch)
    sequence_axes: list[dict[str, object]] = []
    for batch_key in dict.fromkeys((b0, b1)):
        seq_keys = sorted({row[1] for row in rows if row[0] == batch_key})
        s0, s1, ws = bracket_1d_linear(seq_keys, seq)
        sequence_axes.append(
            linear_axis(
                f"sequence@batch={batch_key}",
                seq,
                s0,
                s1,
                ws,
            )
        )
    return (
        {
            "name": "head_layout",
            "method": "nearest",
            "requested": [num_heads, num_kv_heads],
            "lower": [picked_heads, picked_kv_heads],
            "upper": [picked_heads, picked_kv_heads],
            "weight": 0.0,
        },
        *sequence_axes,
        linear_axis("batch_size", batch, b0, b1, wb),
    )


def _head_layout_substitutions(
    requested_key: Mapping[str, object], resolved_key: Mapping[str, object]
) -> tuple[dict[str, object], ...]:
    """The head-layout fields that the rows of another collected layout answered."""
    return tuple(
        {
            "field": field,
            "requested": requested_key[field],
            "used": resolved_key[field],
            "reason": "nearest collected attention head layout",
        }
        for field in ("num_heads", "num_kv_heads")
        if resolved_key[field] != requested_key[field]
    )


def load_attn_prefill_data(rows) -> dict | None:
    """
    Build lookup:
    ``(kernel_source, exec_mode, batch, extend_len, nh, nkv, hd, attn_dtype, kv_cache_dtype) -> latency_ms``.

    Rows are the prefill rows of ``attn``.
    """
    if rows is None:
        return None
    if not rows:
        return {}
    data: dict[tuple, float] = {}
    spec = spec_by_plan_op(_PREFILL_OP)
    for row in rows:
        values = row_query_identity(spec, row)
        key = (
            row_kernel_source(spec, row),
            values["exec_mode"],
            values["batch_size"],
            values["extend_len"],
            values["num_heads"],
            values["num_kv_heads"],
            values["head_dim"],
            values["attn_dtype"],
            values["kv_cache_dtype"],
        )
        lat = require_latency_ms(row)
        data.setdefault(key, lat)
    return data


def load_attn_decode_data(rows) -> dict | None:
    """
    Build lookup:
    ``(kernel_source, exec_mode, batch, prefix_len, nh, nkv, hd, attn_dtype, kv_cache_dtype) -> latency_ms``.

    ``prefix_len`` is the number of tokens of one request in the KV cache before the decode
    forward. It is **not** a decode-iteration index and **not** milliseconds; latency is the
    mapped float value (``latency_ms``).
    """
    if rows is None:
        return None
    if not rows:
        return {}
    data: dict[tuple, float] = {}
    spec = spec_by_plan_op(_DECODE_OP)
    for row in rows:
        values = row_query_identity(spec, row)
        key = (
            row_kernel_source(spec, row),
            values["exec_mode"],
            values["batch_size"],
            values["prefix_len"],
            values["num_heads"],
            values["num_kv_heads"],
            values["head_dim"],
            values["attn_dtype"],
            values["kv_cache_dtype"],
        )
        lat = require_latency_ms(row)
        data.setdefault(key, lat)
    return data


def attention_work(
    *,
    pairs: float,
    queries: int,
    context: int,
    num_heads: int,
    score_dim: int,
    value_dim: int,
    cached: int,
    attn_dtype: str,
    kv_cache_dtype: str,
) -> Work | None:
    """Return the work of an attention over ``pairs`` query-key pairs.

    ``queries`` counts the query tokens of the batch and ``context`` the tokens it
    reads ``cached`` stored elements of each. A pair takes, in each head, a
    multiply-add for each of the ``score_dim`` dimensions of its score and one for
    each of the ``value_dim`` dimensions of its share of the output, and the two
    vector operations of its entry in the softmax of the head: its exponential and
    its add to the sum. ``None`` at a precision the hardware description gives no
    rate or width of.

    Example:
        ``attention_work(pairs=1025, queries=1, context=1025, num_heads=64,
        score_dim=128, value_dim=128, cached=2048, attn_dtype="bfloat16",
        kv_cache_dtype="bfloat16")`` ->
        ``Work(flops={"bf16": 33587200}, vector_flops=131200, hbm_bytes=4231168)``
    """
    computed, stored = precision(attn_dtype), precision(kv_cache_dtype)
    if computed is None or stored is None:
        return None
    width = num_heads * (score_dim + value_dim)
    return Work(
        flops={computed: 2 * pairs * width},
        vector_flops=2 * pairs * num_heads,
        # The queries and the output at BF16, the context as cached.
        hbm_bytes=2 * queries * width + context * cached * ELEMENT_BYTES[stored],
    )


def _resolve_attention_exec_mode(data: dict | None, ks: str, requested: str) -> str:
    if not data:
        return requested
    modes = {key[1] for key in data if key[0] == ks}
    if requested in modes:
        return requested
    for pref in ("eager", "cuda_graph"):
        if pref in modes:
            return pref
    return requested


class AttnPrefill(Operation):
    """Prefill attention; one row per (batch, extend_len, head layout)."""

    _data_cache: ClassVar[dict] = {}
    _op_family = "attn_prefill"

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        batch_size: int,
        extend_len: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        kernel_source: str | None = None,
        exec_mode: str = "eager",
        attn_dtype: str = "bfloat16",
        kv_cache_dtype: str = "bfloat16",
        correction_metadata: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(name, scale_factor)
        self.batch_size = batch_size
        self.extend_len = extend_len
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kernel_source = kernel_source
        self.exec_mode = exec_mode
        self.attn_dtype = attn_dtype
        self.kv_cache_dtype = kv_cache_dtype
        self.correction_metadata = dict(correction_metadata or {})

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        cls._load_data_call_count[cls.__name__] = (
            cls._load_data_call_count.get(cls.__name__, 0) + 1
        )
        if key in cls._data_cache:
            return
        cls._data_cache[key] = load_attn_prefill_data(
            database.read_rows("attn_prefill")
        )

    def work(self) -> Work | None:
        """Return the work of the causal attention of ``extend_len`` new tokens.

        Each token of a request attends to itself and to the tokens before it.

        Example:
            ``AttnPrefill("attn", 1.0, batch_size=1, extend_len=1024, num_heads=64,
            num_kv_heads=8, head_dim=128).work()`` ->
            ``Work(flops={"bf16": 17196646400.0}, vector_flops=67174400.0,
            hbm_bytes=37748736)``
        """
        tokens = self.batch_size * self.extend_len
        return attention_work(
            pairs=tokens * (self.extend_len + 1) / 2,
            queries=tokens,
            context=tokens,
            num_heads=self.num_heads,
            score_dim=self.head_dim,
            value_dim=self.head_dim,
            cached=2 * self.num_kv_heads * self.head_dim,
            attn_dtype=self.attn_dtype,
            kv_cache_dtype=self.kv_cache_dtype,
        )

    def query(self, database: PerfDB) -> PerformanceResult:
        data = type(self)._cached_table(database)
        ks = resolve_kernel_source(
            database,
            self._op_family,
            self.kernel_source,
            quant="bfloat16",
            exec_mode=self.exec_mode,
        )
        used_exec_mode = _resolve_attention_exec_mode(data, ks, self.exec_mode)
        requested_key = {
            "batch_size": self.batch_size,
            "extend_len": self.extend_len,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "attn_dtype": self.attn_dtype,
            "kv_cache_dtype": self.kv_cache_dtype,
            "exec_mode": self.exec_mode,
        }
        substitutions = (
            (
                {
                    "field": "exec_mode",
                    "requested": self.exec_mode,
                    "used": used_exec_mode,
                    "reason": "requested execution mode has no collected attention rows",
                },
            )
            if used_exec_mode != self.exec_mode
            else ()
        )

        def estimated(detail: str) -> PerformanceResult:
            """Answer the miss ``detail`` with the estimate; in SILICON it is raised."""
            out = self._scaled(
                require_silicon_or(
                    database, "attn_prefill", detail, lambda: self.estimate(database)
                )
            )
            return self._record_query(
                out,
                component="attn_prefill",
                requested_key=requested_key,
                resolved_key=requested_key,
                resolution="sol",
                kernel_source=ks,
                exec_mode=used_exec_mode,
                miss_detail=detail,
                row_metadata=self.correction_metadata,
            )

        if not data:
            return estimated("no table")

        exact = (
            ks,
            used_exec_mode,
            self.batch_size,
            self.extend_len,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.attn_dtype,
            self.kv_cache_dtype,
        )
        if exact in data:
            out = self._scaled(PerformanceResult(data[exact], source="silicon"))
            return self._record_query(
                out,
                component="attn_prefill",
                requested_key=requested_key,
                resolved_key={**requested_key, "exec_mode": used_exec_mode},
                resolution="exact",
                kernel_source=ks,
                exec_mode=used_exec_mode,
                substitutions=substitutions,
                row_metadata=self.correction_metadata,
            )

        picked = self._nearest_prefill_pick(data, ks, used_exec_mode)
        if picked is None:
            return estimated(f"no near shape for extend_len={self.extend_len}")
        lat, representative, axes = picked
        resolved_key = {
            "batch_size": representative[2],
            "extend_len": representative[3],
            "num_heads": representative[4],
            "num_kv_heads": representative[5],
            "head_dim": representative[6],
            "attn_dtype": representative[7],
            "kv_cache_dtype": representative[8],
            "exec_mode": used_exec_mode,
        }
        out = self._scaled(PerformanceResult(lat, source="silicon"))
        return self._record_query(
            out,
            component="attn_prefill",
            requested_key=requested_key,
            resolved_key=resolved_key,
            resolution=linear_resolution(axes),
            kernel_source=ks,
            exec_mode=used_exec_mode,
            axes=axes,
            substitutions=substitutions
            + _head_layout_substitutions(requested_key, resolved_key),
            row_metadata=self.correction_metadata,
        )

    def _nearest_prefill_row(self, data: dict, ks: str, exec_mode: str) -> float | None:
        """Latency at ``(batch, extend_len)`` by 2-D linear interpolation on the collected grid.

        Head layout (num_heads, num_kv_heads, head_dim) is categorical, matched exactly on
        head_dim and nearest on (nh, nkv); ``extend_len`` and ``batch`` are then linearly interpolated
        (clamped at grid ends) so a sparse collect grid no longer misses non-grid points.
        """
        picked = self._nearest_prefill_pick(data, ks, exec_mode)
        return None if picked is None else picked[0]

    def _nearest_prefill_pick(
        self, data: dict, ks: str, exec_mode: str
    ) -> tuple[float, tuple, tuple[dict[str, object], ...]] | None:
        rows = _select_layout_rows(
            data,
            ks,
            exec_mode,
            attn_dtype=self.attn_dtype,
            kv_cache_dtype=self.kv_cache_dtype,
            head_dim=self.head_dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
        )
        if not rows:
            return None
        lat = _bilinear_batch_seq(
            [(b, s, value) for b, s, value, _key in rows],
            self.batch_size,
            self.extend_len,
        )
        if lat is None:
            return None
        if not self._evidence_active():
            return lat, rows[0][3], ()
        representative = min(
            rows,
            key=lambda row: (
                abs(row[0] - self.batch_size),
                abs(row[1] - self.extend_len),
            ),
        )[3]
        return (
            lat,
            representative,
            _attention_axes(
                rows,
                batch=self.batch_size,
                seq=self.extend_len,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
            ),
        )


class AttnDecode(Operation):
    """Decode attention.

    ``prefix_len`` is the number of tokens of one request in the KV cache before the decode
    forward, as in the decode rows of ``attn``. Latency is ``latency_ms`` on the row.
    """

    _data_cache: ClassVar[dict] = {}
    _op_family = "attn_decode"

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        batch_size: int,
        prefix_len: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        kernel_source: str | None = None,
        exec_mode: str = "eager",
        attn_dtype: str = "bfloat16",
        kv_cache_dtype: str = "bfloat16",
    ) -> None:
        super().__init__(name, scale_factor)
        self.batch_size = batch_size
        self.prefix_len = prefix_len
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kernel_source = kernel_source
        self.exec_mode = exec_mode
        self.attn_dtype = attn_dtype
        self.kv_cache_dtype = kv_cache_dtype

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        cls._load_data_call_count[cls.__name__] = (
            cls._load_data_call_count.get(cls.__name__, 0) + 1
        )
        if key in cls._data_cache:
            return
        cls._data_cache[key] = load_attn_decode_data(database.read_rows("attn_decode"))

    def work(self) -> Work | None:
        """Return the work of one new token of each request over its context.

        The token attends to the ``prefix_len`` cached tokens and to itself.

        Example:
            ``AttnDecode("attn", 1.0, batch_size=1, prefix_len=1024, num_heads=64,
            num_kv_heads=8, head_dim=128).work()`` ->
            ``Work(flops={"bf16": 33587200}, vector_flops=131200, hbm_bytes=4231168)``
        """
        context = self.batch_size * (self.prefix_len + 1)
        return attention_work(
            pairs=context,
            queries=self.batch_size,
            context=context,
            num_heads=self.num_heads,
            score_dim=self.head_dim,
            value_dim=self.head_dim,
            cached=2 * self.num_kv_heads * self.head_dim,
            attn_dtype=self.attn_dtype,
            kv_cache_dtype=self.kv_cache_dtype,
        )

    def _estimated(
        self, database: PerfDB, detail: str, ks: str, used_exec_mode: str
    ) -> PerformanceResult:
        """Answer the miss ``detail`` with the estimate; in SILICON it is raised."""
        out = self._scaled(
            require_silicon_or(
                database, "attn_decode", detail, lambda: self.estimate(database)
            )
        )
        self._trace_decode(
            database, ks, used_exec_mode, "estimate", (), out, miss_detail=detail
        )
        return out

    def query(self, database: PerfDB) -> PerformanceResult:
        data = type(self)._cached_table(database)
        ks = resolve_kernel_source(
            database,
            self._op_family,
            self.kernel_source,
            quant="bfloat16",
            exec_mode=self.exec_mode,
        )
        used_exec_mode = _resolve_attention_exec_mode(data, ks, self.exec_mode)

        if not data:
            return self._estimated(database, "no table", ks, used_exec_mode)

        exact = (
            ks,
            used_exec_mode,
            self.batch_size,
            self.prefix_len,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.attn_dtype,
            self.kv_cache_dtype,
        )
        if exact in data:
            lat = float(data[exact])
            out = self._scaled(PerformanceResult(lat, source="silicon"))
            self._trace_decode(database, ks, used_exec_mode, "exact_key", exact, out)
            return out

        picked = self._nearest_decode_pick(data, ks, used_exec_mode)
        if picked is None:
            return self._estimated(
                database,
                f"no near shape for prefix_len={self.prefix_len}",
                ks,
                used_exec_mode,
            )
        lat, win_key = picked
        axes: tuple[dict[str, object], ...] = ()
        if self._evidence_active():
            rows = _select_layout_rows(
                data,
                ks,
                used_exec_mode,
                attn_dtype=self.attn_dtype,
                kv_cache_dtype=self.kv_cache_dtype,
                head_dim=self.head_dim,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
            )
            axes = _attention_axes(
                rows,
                batch=self.batch_size,
                seq=self.prefix_len,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
            )
        out = self._scaled(PerformanceResult(lat, source="silicon"))
        self._trace_decode(
            database, ks, used_exec_mode, "nearest_key", win_key, out, axes=axes
        )
        return out

    def _trace_decode(
        self,
        database: PerfDB,
        ks: str,
        used_exec_mode: str,
        mode: str,
        key: tuple,
        out: PerformanceResult,
        *,
        miss_detail: str | None = None,
        axes: tuple[dict[str, object], ...] = (),
    ) -> None:
        ms, source = float(out), out.source
        requested_key = {
            "batch_size": self.batch_size,
            "prefix_len": self.prefix_len,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "attn_dtype": self.attn_dtype,
            "kv_cache_dtype": self.kv_cache_dtype,
            "exec_mode": self.exec_mode,
        }
        if len(key) == 9:
            resolved_key = {
                "batch_size": key[2],
                "prefix_len": key[3],
                "num_heads": key[4],
                "num_kv_heads": key[5],
                "head_dim": key[6],
                "attn_dtype": key[7],
                "kv_cache_dtype": key[8],
                "exec_mode": key[1],
            }
        else:
            resolved_key = requested_key
        resolution = (
            "exact"
            if mode == "exact_key"
            else linear_resolution(axes)
            if mode == "nearest_key"
            else "sol"
        )
        self._record_query(
            out,
            component="attn_decode",
            requested_key=requested_key,
            resolved_key=resolved_key,
            kernel_source=ks,
            exec_mode=used_exec_mode,
            resolution=resolution,
            axes=axes,
            substitutions=(
                (
                    {
                        "field": "exec_mode",
                        "requested": self.exec_mode,
                        "used": used_exec_mode,
                        "reason": "requested execution mode has no collected attention rows",
                    },
                )
                if source == "silicon" and used_exec_mode != self.exec_mode
                else ()
            )
            + _head_layout_substitutions(requested_key, resolved_key),
            miss_detail=miss_detail,
        )
        if not _decode_trace_full():
            return
        _decode_trace_line(
            "decode attn_decode database=%s mode=%s kernel_source=%s "
            "exec_mode=%s row_key=%s latency_ms=%.6f source=%s",
            database_name(database),
            mode,
            ks,
            used_exec_mode,
            key,
            ms,
            source,
        )

    def _nearest_decode_pick(
        self, data: dict, ks: str, exec_mode: str
    ) -> tuple[float, tuple] | None:
        """Return ``(latency_ms, representative_row_key)`` for the ``(batch, prefix_len)`` query.

        Head layout is categorical (exact head_dim, nearest nh/nkv); ``prefix_len`` and
        ``batch`` are then linearly interpolated (clamped at grid ends). The representative key
        is the collected row nearest to (batch, prefix_len) in the chosen layout, kept for tracing.
        """
        rows = _select_layout_rows(
            data,
            ks,
            exec_mode,
            attn_dtype=self.attn_dtype,
            kv_cache_dtype=self.kv_cache_dtype,
            head_dim=self.head_dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
        )
        if not rows:
            return None
        lat = _bilinear_batch_seq(
            [(batch, prefix_len, latency) for batch, prefix_len, latency, _key in rows],
            self.batch_size,
            self.prefix_len,
        )
        if lat is None:
            return None
        rep = min(
            rows,
            key=lambda r: (abs(r[0] - self.batch_size), abs(r[1] - self.prefix_len)),
        )
        return lat, rep[3]
