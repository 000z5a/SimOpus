"""MLA module + kernel-level fallback operations (DeepSeek-V3 / R1)."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import ClassVar

from simopus.sdk.contracts.runtime.decode import DecodeComponentRealizationError
from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution
from simopus.sdk.contracts.runtime.extend import ExtendBatchShape
from simopus.sdk.perfdb.op_registry import spec_by_plan_op
from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.operations.compute.attention import attention_work
from simopus.sdk.estimator.operations.work import ELEMENT_BYTES, Work, precision
from simopus.sdk.contracts.database import GEMMQuantMode
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.operations.interpolation import (
    bracket_1d_linear_extrapolate,
    interp_1d_linear,
)
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.estimator.operations.query import (
    require_silicon_or,
    resolve_kernel_source,
)
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)

logger = logging.getLogger(__name__)

_PREFILL_MODULE_OP = "mla_prefill_module"
_EXTEND_MODULE_OP = "mla_extend_module"
_RAGGED_EXTEND_MODULE_OP = "mla_ragged_extend_module"
_DECODE_MODULE_OP = "mla_decode_module"
_DEFAULT_ATTENTION_TYPE = "mla"
# Identity fields the model determines; a stored row does not repeat them.
_MODEL_DETERMINED = ("architecture", "attention_type", "attn_dtype", "quant")
# (kernel_source, exec_mode, attention_type, attn_dtype, kv_cache_dtype, gemm, num_heads)
_MODULE_PREFIX_LEN = 7


def _prefill_row_point(key: tuple, prefix_len: int) -> tuple[int, int] | None:
    """Return ``(batch, extend_len)`` for one prefill key at ``prefix_len``, else ``None``.

    A prefill key ends with ``(prefix_len, extend_len, batch)``.
    """
    row_prefix, extend_len, batch = int(key[7]), int(key[8]), int(key[9])
    if row_prefix != prefix_len:
        return None
    return batch, extend_len


def _module_query_key(spec, row, *tail: int) -> tuple:
    values = row_query_identity(spec, row)
    return (
        row_kernel_source(spec, row),
        values["exec_mode"],
        values["attention_type"],
        values["attn_dtype"],
        values["kv_cache_dtype"],
        values["quant"],
        values["num_heads"],
        *tail,
    )


def load_prefill_mla_module_data(rows) -> dict | None:
    """
    Build lookup:
    ``(kernel_source, exec_mode, attention_type, attn_dtype, kv_cache_dtype, gemm_type, num_heads, prefix_len, extend_len, batch) -> latency_ms``.

    ``exec_mode`` (eager / cuda_graph) labels the execution mode. ``attention_type``,
    ``attn_dtype`` and the GEMM dtype are those of the model whose rows are read.
    """
    if rows is None:
        return None
    if not rows:
        return {}
    data: dict[tuple, float] = {}
    spec = spec_by_plan_op(_PREFILL_MODULE_OP)
    for row in rows:
        values = row_query_identity(spec, row)
        data[
            _module_query_key(
                spec,
                row,
                values["prefix_len"],
                values["extend_len"],
                values["batch_size"],
            )
        ] = require_latency_ms(row)
    return data


def load_decode_mla_module_data(rows) -> dict | None:
    """
    Build lookup:
    ``(kernel_source, exec_mode, attention_type, attn_dtype, kv_cache_dtype, gemm_type, num_heads, batch, prefix_len) -> latency_ms``.

    ``prefix_len`` is the prefix length the collector measured. Runtime prefix lengths
    off that grid interpolate between the collected points.
    """
    if rows is None:
        return None
    if not rows:
        return {}
    data: dict[tuple, float] = {}
    spec = spec_by_plan_op(_DECODE_MODULE_OP)
    for row in rows:
        values = row_query_identity(spec, row)
        data[
            _module_query_key(spec, row, values["batch_size"], values["prefix_len"])
        ] = require_latency_ms(row)
    return data


def load_extend_mla_module_data(rows) -> dict[tuple, float] | None:
    """Load prefix-aware MLA rows by their complete, exact runtime identity."""
    if rows is None:
        return None
    if not rows:
        return {}
    spec = spec_by_plan_op(_EXTEND_MODULE_OP)
    data: dict[tuple, float] = {}
    for row in rows:
        values = row_query_identity(spec, row)
        key = (row_kernel_source(spec, row),) + tuple(
            values[name] for name in spec.query_key_fields
        )
        data[key] = require_latency_ms(row)
    return data


def load_ragged_extend_mla_module_data(rows) -> dict[tuple, float] | None:
    """Load reviewed ragged signatures by complete exact identity."""
    if rows is None:
        return None
    if not rows:
        return {}
    spec = spec_by_plan_op(_RAGGED_EXTEND_MODULE_OP)
    data: dict[tuple, float] = {}
    for row in rows:
        # The stored row holds the request vector; the plan identity names it by its
        # canonical JSON text.
        try:
            batch = ExtendBatchShape.from_dict(
                {
                    "forward_mode": row["forward_mode"],
                    "requests": [
                        {"extend_len": extend_len, "prefix_len": prefix_len}
                        for prefix_len, extend_len in row["requests"]
                    ],
                    "execution_metadata": {},
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid ragged MLA request vector") from exc
        if batch.forward_mode != row["forward_mode"]:
            raise ValueError("ragged MLA forward mode differs from its request vector")
        shape = {
            "request_shape_json": json.dumps(
                batch.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ),
        }
        values = row_query_identity(spec, {**row, **shape})
        key = (row_kernel_source(spec, row),) + tuple(
            values[name] for name in spec.query_key_fields
        )
        if key in data:
            raise ValueError("duplicate exact ragged MLA module identity")
        data[key] = require_latency_ms(row)
    return data


class MLARaggedExtendModule(Operation):
    """Exact lookup with an explicitly selected request-local range reduction."""

    _data_cache: ClassVar[dict] = {}

    def __init__(
        self,
        name: str,
        *,
        identity: dict[str, object],
        kernel_source: str | None,
        range_policy: str = "exact_only",
        range_scale_factor: float = 1.0,
    ):
        super().__init__(name, 1.0)
        self.identity = dict(identity)
        self.kernel_source = kernel_source
        self.range_policy = range_policy
        self.range_scale_factor = float(range_scale_factor)
        if not 0.0 < self.range_scale_factor <= 2.0:
            raise ValueError("ragged range scale factor must be in (0, 2]")

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        if key in cls._data_cache:
            return
        cls._data_cache[key] = load_ragged_extend_mla_module_data(
            database.read_rows("mla_ragged_extend_module")
        )

    def _model_rows(self, database: PerfDB):
        """The rows of this operation's model, completed with what the model determines."""
        return database.model_rows(
            str(self.identity["model_path"]),
            {
                name: self.identity[name]
                for name in _MODEL_DETERMINED + ("kv_cache_layout", "mask_semantics")
            },
        )

    def query(self, database: PerfDB, **_kwargs) -> PerformanceResult:
        rows = self._model_rows(database)
        type(self).load_data(rows)
        data = type(self)._data_cache.get(type(self)._cache_key(rows))
        if not data:
            raise database.perf_data_not_available(
                _RAGGED_EXTEND_MODULE_OP, "no ragged MLA module table"
            )
        exec_mode = str(self.identity["exec_mode"])
        kernel_source = resolve_kernel_source(
            database,
            _RAGGED_EXTEND_MODULE_OP,
            self.kernel_source,
            quant="fp8",
            exec_mode=exec_mode,
        )
        spec = spec_by_plan_op(_RAGGED_EXTEND_MODULE_OP)
        key = (kernel_source,) + tuple(
            self.identity[name] for name in spec.query_key_fields
        )
        latency_ms = data.get(key)
        if latency_ms is None and self.range_policy == "exact_only":
            raise database.perf_data_not_available(
                _RAGGED_EXTEND_MODULE_OP,
                f"no exact row for {self.identity!r}",
            )
        if latency_ms is None and self.range_policy != "sum_request_local_b1_v1":
            raise ValueError(f"unsupported ragged range policy: {self.range_policy!r}")
        if latency_ms is None:
            try:
                batch = ExtendBatchShape.from_dict(
                    json.loads(str(self.identity["request_shape_json"]))
                )
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError("invalid ragged range request vector") from exc
            components: list[PerformanceResult] = []
            for index, request in enumerate(batch.requests):
                if request.prefix_len > 0:
                    component = MLAExtendModule(
                        f"{self.name}.request_{index}",
                        1.0,
                        model_path=str(self.identity["model_path"]),
                        architecture=str(self.identity["architecture"]),
                        attention_type=str(self.identity["attention_type"]),
                        num_heads=int(self.identity["num_heads"]),
                        attn_dtype=str(self.identity["attn_dtype"]),
                        kv_cache_dtype=str(self.identity["kv_cache_dtype"]),
                        gemm_quant_mode=GEMMQuantMode(str(self.identity["quant"])),
                        kv_cache_layout=str(self.identity["kv_cache_layout"]),
                        mask_semantics=str(self.identity["mask_semantics"]),
                        exec_mode=exec_mode,
                    ).query(
                        database,
                        batch_size=1,
                        extend_len=request.extend_len,
                        prefix_len=request.prefix_len,
                    )
                else:
                    component = MLAModule(
                        f"{self.name}.request_{index}",
                        1.0,
                        True,
                        int(self.identity["num_heads"]),
                        attn_dtype=str(self.identity["attn_dtype"]),
                        kv_cache_dtype=str(self.identity["kv_cache_dtype"]),
                        gemm_quant_mode=GEMMQuantMode(str(self.identity["quant"])),
                        exec_mode=exec_mode,
                        attention_type=str(self.identity["attention_type"]),
                        model_path=str(self.identity["model_path"]),
                    ).query(
                        database,
                        batch_size=1,
                        s=request.extend_len,
                        prefix=0,
                    )
                components.append(component)
            unscaled = sum(components, PerformanceResult(0.0, source="silicon"))
            result = unscaled * self.range_scale_factor
            return self._record_query(
                result,
                component=_RAGGED_EXTEND_MODULE_OP,
                requested_key=self.identity,
                resolved_key={"request_count": len(batch.requests)},
                kernel_source=kernel_source,
                exec_mode=exec_mode,
                resolution="delegated",
                row_metadata={
                    "range_policy": self.range_policy,
                    "range_scale_factor": self.range_scale_factor,
                    "unscaled_latency_ms": float(unscaled),
                    "component_latencies_ms": [float(item) for item in components],
                },
            )
        result = PerformanceResult(latency_ms, source="silicon")
        return self._record_query(
            result,
            component=_RAGGED_EXTEND_MODULE_OP,
            requested_key=self.identity,
            resolved_key=self.identity,
            kernel_source=kernel_source,
            exec_mode=exec_mode,
            resolution="exact",
        )


class MLAExtendModule(Operation):
    """Silicon lookup for one homogeneous prefix-aware MLA extend batch.

    Requires an exact row for the requested batch and execution identity.
    """

    _data_cache: ClassVar[dict] = {}

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        model_path: str,
        architecture: str,
        attention_type: str,
        num_heads: int,
        attn_dtype: str,
        kv_cache_dtype: str,
        gemm_quant_mode: GEMMQuantMode,
        kv_cache_layout: str,
        mask_semantics: str,
        kernel_source: str | None = None,
        exec_mode: str = "eager",
    ) -> None:
        super().__init__(name, scale_factor)
        self.model_path = model_path
        self.architecture = architecture
        self.attention_type = attention_type
        self.num_heads = num_heads
        self.attn_dtype = attn_dtype
        self.kv_cache_dtype = kv_cache_dtype
        self.gemm_quant_mode = gemm_quant_mode
        self.kv_cache_layout = kv_cache_layout
        self.mask_semantics = mask_semantics
        self.kernel_source = kernel_source
        self.exec_mode = exec_mode

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        if key in cls._data_cache:
            return
        cls._data_cache[key] = load_extend_mla_module_data(
            database.read_rows("mla_extend_module")
        )

    def _model_rows(self, database: PerfDB):
        """The rows of this operation's model, completed with what the model determines."""
        return database.model_rows(
            self.model_path,
            {
                "architecture": self.architecture,
                "attention_type": self.attention_type,
                "attn_dtype": self.attn_dtype,
                "quant": self.gemm_quant_mode.value,
                "kv_cache_layout": self.kv_cache_layout,
                "mask_semantics": self.mask_semantics,
            },
        )

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        batch_size = int(kwargs["batch_size"])
        extend_len = int(kwargs["extend_len"])
        prefix_len = int(kwargs["prefix_len"])
        if batch_size < 1 or extend_len < 1 or prefix_len < 1:
            raise ValueError(
                "MLAExtendModule requires batch_size, extend_len, and prefix_len >= 1"
            )

        rows = self._model_rows(database)
        type(self).load_data(rows)
        data = type(self)._data_cache.get(type(self)._cache_key(rows))
        if not data:
            raise database.perf_data_not_available(
                _EXTEND_MODULE_OP, "no prefix-aware MLA module table"
            )
        kernel_source = resolve_kernel_source(
            database,
            _EXTEND_MODULE_OP,
            self.kernel_source,
            quant="fp8",
            exec_mode=self.exec_mode,
        )
        identity: dict[str, object] = {
            "model_path": self.model_path,
            "architecture": self.architecture,
            "attention_type": self.attention_type,
            "attn_dtype": self.attn_dtype,
            "kv_cache_dtype": self.kv_cache_dtype,
            "quant": self.gemm_quant_mode.value,
            "num_heads": self.num_heads,
            "batch_size": batch_size,
            "extend_len": extend_len,
            "prefix_len": prefix_len,
            "kv_cache_layout": self.kv_cache_layout,
            "mask_semantics": self.mask_semantics,
            "exec_mode": self.exec_mode,
        }
        spec = spec_by_plan_op(_EXTEND_MODULE_OP)
        key = (kernel_source,) + tuple(identity[name] for name in spec.query_key_fields)
        latency_ms = data.get(key)
        if latency_ms is not None:
            result = self._scaled(PerformanceResult(latency_ms, source="silicon"))
            return self._record_query(
                result,
                component=_EXTEND_MODULE_OP,
                requested_key=identity,
                resolved_key=identity,
                kernel_source=kernel_source,
                exec_mode=self.exec_mode,
                resolution="exact",
                row_metadata={
                    "seq_imbalance_correction_scale": self.scale_factor,
                },
            )

        raise database.perf_data_not_available(
            _EXTEND_MODULE_OP, f"no exact row for {identity!r}"
        )


@dataclass(frozen=True)
class _ModuleLookup:
    latency_ms: float
    row_prefix: tuple
    axes: tuple[dict[str, object], ...]
    resolved_batch: int
    resolved_sequence: int
    quality: int  # 0: in-domain, 1: measured slope, 2: nearest endpoint.
    transfers: tuple[dict[str, object], ...] = ()


def _module_axis(table: dict[int, float], target: int, name: str):
    """Use the existing linear primitive and retain the actual projection axes.

    A lone anchor cannot supply a slope. Keep it as an explicit last-resort
    endpoint estimate; do not let it hide a supported cell in another bucket.
    """
    if target in table:
        return table[target], linear_axis(name, target, target, target, 0.0), 0, target
    keys = sorted(table)
    lo, hi, weight = bracket_1d_linear_extrapolate(keys, target)
    value = table[lo] if lo == hi else (1 - weight) * table[lo] + weight * table[hi]
    quality = int(target < keys[0] or target > keys[-1])
    if (lo == hi and lo != target) or not math.isfinite(value) or value < 0:
        lo = hi = min(keys, key=lambda key: (abs(key - target), key))
        weight = 0.0
        value = table[lo]
        quality = 2
    return value, linear_axis(name, target, lo, hi, weight), quality, lo


def _module_grid(
    data: dict,
    row_prefix: tuple,
    batch: int,
    sequence: int,
    *,
    prefill_prefix_len: int | None,
):
    by_batch: dict[int, dict[int, float]] = {}
    for key, value in data.items():
        if key[:_MODULE_PREFIX_LEN] != row_prefix:
            continue
        point = (
            _prefill_row_point(key, prefill_prefix_len)
            if prefill_prefix_len is not None
            else (int(key[7]), int(key[8]))
        )
        if point is not None:
            b, length = point
            by_batch.setdefault(b, {})[length] = value
    if not by_batch:
        return None
    name = "extend_len" if prefill_prefix_len is not None else "prefix_len"
    # Preserve measured anchors exactly, even when the surrounding grid is sparse.
    if batch in by_batch and sequence in by_batch[batch]:
        return _ModuleLookup(
            by_batch[batch][sequence], row_prefix, (), batch, sequence, 0
        )
    projected = {
        b: _module_axis(rows, sequence, f"{name}@batch={b}")
        for b, rows in by_batch.items()
    }

    def distance(b):
        keys = by_batch[b]
        lo, hi = min(keys), max(keys)
        return max(lo - sequence, sequence - hi, 0) / max(hi - lo, 1)

    # A ragged grid must not compare long-length slopes from different length
    # bands. Transfer a better-covered length trend only through an overlapping
    # measured anchor of this batch. The anchor preserves the batch's own cost;
    # the reference supplies length dependence, not a replacement batch latency.
    transfers = {}
    transfer_axes = {}
    reference = min(projected, key=lambda b: (projected[b][2], distance(b), b))
    reference_rows = by_batch[reference]
    for b, projection in list(projected.items()):
        if (
            projection[2] == 0
            or projected[reference][2] > 1
            or distance(b) <= distance(reference)
        ):
            continue
        anchors = [
            x for x in by_batch[b] if min(reference_rows) <= x <= max(reference_rows)
        ]
        if not anchors:
            continue
        anchor = min(anchors, key=lambda x: (abs(x - sequence), x))
        ref_anchor, ref_axis, _, _ = _module_axis(
            reference_rows, anchor, f"{name}@reference_batch={reference}"
        )
        if ref_anchor <= 0:
            continue
        value = by_batch[b][anchor] * projected[reference][0] / ref_anchor
        if not math.isfinite(value) or value < 0:
            continue
        projected[b] = (
            value,
            linear_axis(f"{name}@batch={b}", sequence, anchor, anchor, 0),
            max(1, projected[reference][2]),
            anchor,
        )
        transfer_axes[b] = (projected[reference][1], ref_axis)
        transfers[b] = dict(
            batch=b,
            reference_batch=reference,
            anchor_length=anchor,
            batch_anchor_ms=by_batch[b][anchor],
            reference_anchor_ms=ref_anchor,
            method="shared_length_trend",
        )
    # Compare batches at one requested length. A clamped short row must not
    # displace another batch's measured length trend.
    best = min(value[2] for value in projected.values())
    projected = {
        b: value for b, value in projected.items() if value[2] == best or b in transfers
    }
    value, batch_axis, batch_quality, b0 = _module_axis(
        {b: row[0] for b, row in projected.items()}, batch, "batch_size"
    )
    used_batches = dict.fromkeys((int(batch_axis["lower"]), int(batch_axis["upper"])))
    axes = tuple(
        axis
        for b in used_batches
        for axis in (projected[b][1], *transfer_axes.get(b, ()))
    ) + (batch_axis,)
    return _ModuleLookup(
        value,
        row_prefix,
        axes,
        b0,
        projected[b0][3],
        max(batch_quality, *(projected[b][2] for b in used_batches)),
        tuple(transfers[b] for b in used_batches if b in transfers),
    )


def _interp_prefix_latency(
    rows: list[tuple[int, float]], prefix_len: int
) -> float | None:
    """Linear 1-D interpolation on ``(prefix_len, latency_ms)`` silicon rows."""
    if not rows:
        return None
    table = {int(length): float(lat) for length, lat in rows}
    if prefix_len in table:
        return table[prefix_len]
    xs = sorted(table.keys())
    if len(xs) == 1:
        return table[xs[0]]
    return interp_1d_linear(xs, table, prefix_len)


class _Uncollected(Operation):
    """A kernel of the fallback chain that no table is collected of: its estimate answers."""

    num_heads: int

    def _estimated(
        self, database: PerfDB, shape: dict[str, int], **identity: object
    ) -> PerformanceResult:
        """Answer ``shape`` with the estimate; in SILICON the miss is raised."""
        detail = f"granular {self._op_family} table not collected"
        out = self._scaled(
            require_silicon_or(
                database,
                self._op_family,
                detail,
                lambda: self.estimate(database, **shape),
            )
        )
        key = {**shape, "num_heads": self.num_heads, **identity}
        return self._record_query(
            out,
            component=self._op_family,
            requested_key=key,
            resolved_key=key,
            resolution="sol",
            miss_detail=detail,
        )


class MlaPrefill(_Uncollected):
    """Kernel-level MLA prefill core (``mla_pfl_*`` family); estimated until granular tables exist."""

    _op_family = "mla_prefill"

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        num_heads: int,
        qk_head_dim: int,
        v_head_dim: int,
        attn_dtype: str = "fp8",
        kv_cache_dtype: str = "fp8",
    ) -> None:
        super().__init__(name, scale_factor)
        self.num_heads = num_heads
        self.qk_head_dim = qk_head_dim
        self.v_head_dim = v_head_dim
        self.attn_dtype = attn_dtype
        self.kv_cache_dtype = kv_cache_dtype

    def work(self, *, batch_size: int, extend_len: int, prefix_len: int) -> Work | None:
        """Return the work of the causal attention of ``extend_len`` new tokens.

        Each token of a request attends to the ``prefix_len`` tokens before the new
        ones, to the new tokens before it and to itself, and the call reads the keys
        and the values of every head of every token of the context.

        Example:
            ``MlaPrefill("core", 1.0, num_heads=128, qk_head_dim=192,
            v_head_dim=128).work(batch_size=1, extend_len=1024, prefix_len=0)`` ->
            ``Work(flops={"fp8": 42991616000.0}, vector_flops=134348800.0,
            hbm_bytes=125829120)``
        """
        tokens = batch_size * extend_len
        return attention_work(
            pairs=tokens * ((extend_len + 1) / 2 + prefix_len),
            queries=tokens,
            context=batch_size * (extend_len + prefix_len),
            num_heads=self.num_heads,
            score_dim=self.qk_head_dim,
            value_dim=self.v_head_dim,
            cached=self.num_heads * (self.qk_head_dim + self.v_head_dim),
            attn_dtype=self.attn_dtype,
            kv_cache_dtype=self.kv_cache_dtype,
        )

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        shape = {
            "batch_size": int(kwargs["batch_size"]),
            "extend_len": int(kwargs["s"]),
            "prefix_len": int(kwargs.get("prefix", 0)),
        }
        return self._estimated(database, shape)


class MlaDecode(_Uncollected):
    """Kernel-level MLA decode core (``mla_dec_stage1_*``); estimated until granular tables exist."""

    _op_family = "mla_decode"

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        num_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        kv_cache_dtype: str = "fp8",
        attn_dtype: str = "fp8",
    ) -> None:
        super().__init__(name, scale_factor)
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_dtype = attn_dtype

    def work(self, *, batch_size: int, prefix_len: int) -> Work | None:
        """Return the work of one new token of each request over its context.

        The token attends to the ``prefix_len`` cached tokens and to itself in the
        latent space: every head scores the one latent of a token, ``kv_lora_rank``
        and ``qk_rope_head_dim`` wide, and writes ``kv_lora_rank`` wide.

        Example:
            ``MlaDecode("core", 1.0, num_heads=128, kv_lora_rank=512,
            qk_rope_head_dim=64).work(batch_size=1, prefix_len=1024)`` ->
            ``Work(flops={"fp8": 285491200}, vector_flops=262400, hbm_bytes=868928)``
        """
        context = batch_size * (prefix_len + 1)
        latent = self.kv_lora_rank + self.qk_rope_head_dim
        return attention_work(
            pairs=context,
            queries=batch_size,
            context=context,
            num_heads=self.num_heads,
            score_dim=latent,
            value_dim=self.kv_lora_rank,
            cached=latent,
            attn_dtype=self.attn_dtype,
            kv_cache_dtype=self.kv_cache_dtype,
        )

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        if kwargs.get("beam_width", 1) != 1:
            raise ValueError("MlaDecode only supports beam_width=1")
        shape = {
            "batch_size": int(kwargs["batch_size"]),
            "prefix_len": int(kwargs["s"]),
        }
        return self._estimated(database, shape)


class MLABmm(_Uncollected):
    """Decode BMM bookends around ``MlaDecode`` (kernel fallback path)."""

    _op_family = "mla_bmm"

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        num_heads: int,
        head_dim: int,
        kv_lora_rank: int,
        if_pre: bool,
        quant_mode: GEMMQuantMode = GEMMQuantMode.fp8_block,
    ) -> None:
        super().__init__(name, scale_factor)
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.kv_lora_rank = kv_lora_rank
        self.if_pre = if_pre
        self.quant_mode = quant_mode

    def work(self, *, batch_size: int) -> Work | None:
        """Return the work of the product that takes the heads into the latent space or out.

        Every head multiplies its vector of each request by its matrix of ``head_dim``
        by ``kv_lora_rank``. ``None`` at a precision the hardware description gives
        no rate or width of.

        Example:
            ``MLABmm("pre", 1.0, num_heads=128, head_dim=128, kv_lora_rank=512,
            if_pre=True).work(batch_size=1)`` ->
            ``Work(flops={"fp8": 16777216}, hbm_bytes=8552448)``
        """
        dtype = precision(self.quant_mode.value)
        if dtype is None:
            return None
        weights = self.num_heads * self.head_dim * self.kv_lora_rank
        return Work(
            flops={dtype: 2 * batch_size * weights},
            # The vectors in and out at BF16, the matrices as stored.
            hbm_bytes=2
            * batch_size
            * self.num_heads
            * (self.head_dim + self.kv_lora_rank)
            + weights * ELEMENT_BYTES[dtype],
        )

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        if kwargs.get("beam_width", 1) != 1:
            raise ValueError("MLABmm only supports beam_width=1")
        shape = {"batch_size": int(kwargs["batch_size"])}
        return self._estimated(
            database, shape, if_pre=self.if_pre, quant=self.quant_mode.value
        )


class MLAModule(Operation):
    """Module-level MLA (primary path): ``mla_prefill_module`` / ``mla_decode_module`` tables."""

    _prefill_cache: ClassVar[dict] = {}
    _decode_cache: ClassVar[dict] = {}
    _op_family = "mla_module"

    def __init__(
        self,
        name: str,
        scale_factor: float,
        is_prefill: bool,
        num_heads: int,
        *,
        attn_dtype: str = "fp8",
        kv_cache_dtype: str = "fp8",
        gemm_quant_mode: GEMMQuantMode = GEMMQuantMode.fp8_block,
        kernel_source: str | None = None,
        exec_mode: str = "eager",
        attention_type: str = _DEFAULT_ATTENTION_TYPE,
        strict_exec_mode: bool = False,
        model_path: str | None = None,
    ) -> None:
        super().__init__(name, scale_factor)
        # The model whose module rows are read; None reads the rows of every model of the runs.
        self.model_path = model_path
        self.is_prefill = is_prefill
        self.num_heads = num_heads
        self.attn_dtype = attn_dtype
        self.kv_cache_dtype = kv_cache_dtype
        self.gemm_quant_mode = gemm_quant_mode
        self.kernel_source = kernel_source
        # Execution mode (eager / cuda_graph) — selects the serving-matching collected row.
        self.exec_mode = exec_mode
        self.attention_type = attention_type
        self.strict_exec_mode = strict_exec_mode

    def _row_prefix(
        self, ks: str, exec_mode: str, gemm: str, *, kv: str | None = None
    ) -> tuple:
        return (
            ks,
            exec_mode,
            self.attention_type,
            self.attn_dtype,
            self.kv_cache_dtype if kv is None else kv,
            gemm,
            self.num_heads,
        )

    def _available_kv_dtypes(self, data: dict, ks: str, gemm: str) -> list[str]:
        """KV dtypes present for this kernel, requested dtype first."""
        dtypes = {
            key[4]
            for key in data
            if key[0] == ks
            and key[2] == self.attention_type
            and key[3] == self.attn_dtype
            and key[5] == gemm
        }
        ordered: list[str] = []
        if self.kv_cache_dtype in dtypes:
            ordered.append(self.kv_cache_dtype)
        for pref in ("fp8", "bfloat16"):
            if pref in dtypes and pref not in ordered:
                ordered.append(pref)
        for extra in sorted(dtypes):
            if extra not in ordered:
                ordered.append(extra)
        return ordered or [self.kv_cache_dtype]

    def _resolve_kv_cache_dtype(self, data: dict, ks: str, gemm: str) -> str:
        """First available KV dtype, preferring the requested bucket when any row exists."""
        return self._available_kv_dtypes(data, ks, gemm)[0]

    def _ordered_exec_modes(self, data: dict, ks: str, gemm: str, kv: str) -> list[str]:
        """Execution modes present for this KV dtype, requested mode first."""
        modes = {
            key[1]
            for key in data
            if (key[0], key[2], key[3], key[4], key[5])
            == (ks, self.attention_type, self.attn_dtype, kv, gemm)
        }
        ordered: list[str] = []
        if self.exec_mode in modes:
            ordered.append(self.exec_mode)
        if self.strict_exec_mode:
            return ordered
        for pref in ("eager", "cuda_graph"):
            if pref in modes and pref not in ordered:
                ordered.append(pref)
        for extra in sorted(modes):
            if extra not in ordered:
                ordered.append(extra)
        return ordered

    def _layouts_for_kv(
        self, data: dict, ks: str, gemm: str, kv: str
    ) -> list[tuple[str, int, tuple]]:
        """Candidate ``(exec_mode, heads, row_prefix)`` layouts for one KV dtype.

        The requested execution mode stays first. Other collected modes are
        visible so an exact prefix row is not hidden by a different mode that
        only measured other prefixes. Strict decode components do not cross modes.
        """
        if self.strict_exec_mode:
            exec_mode = self._resolve_exec_mode(data, ks, gemm, kv=kv)
            heads = self._resolve_num_heads(data, ks, exec_mode, gemm, kv=kv)
            return [
                (
                    exec_mode,
                    heads,
                    (
                        ks,
                        exec_mode,
                        self.attention_type,
                        self.attn_dtype,
                        kv,
                        gemm,
                        heads,
                    ),
                )
            ]
        layouts: list[tuple[str, int, tuple]] = []
        for exec_mode in self._ordered_exec_modes(data, ks, gemm, kv):
            heads = self._resolve_num_heads(data, ks, exec_mode, gemm, kv=kv)
            layouts.append(
                (
                    exec_mode,
                    heads,
                    (
                        ks,
                        exec_mode,
                        self.attention_type,
                        self.attn_dtype,
                        kv,
                        gemm,
                        heads,
                    ),
                )
            )
        return layouts

    def _lookup_module(
        self,
        data,
        ks,
        gemm,
        *,
        batch,
        sequence,
        prefill_prefix_len,
        resolved_prefix=None,
    ):
        """Select a supported data bucket before looking for isolated exact rows."""
        if resolved_prefix is not None:
            return _module_grid(
                data,
                resolved_prefix,
                batch,
                sequence,
                prefill_prefix_len=prefill_prefix_len,
            )
        best = None
        for kv in self._available_kv_dtypes(data, ks, gemm):
            for _exec_mode, _heads, row_prefix in self._layouts_for_kv(
                data, ks, gemm, kv
            ):
                lookup = _module_grid(
                    data,
                    row_prefix,
                    batch,
                    sequence,
                    prefill_prefix_len=prefill_prefix_len,
                )
                if lookup is not None and (
                    best is None or lookup.quality < best.quality
                ):
                    best = lookup
                if best is not None and best.quality == 0:
                    return best
        return best

    def _select_prefill_kv(self, data, ks, gemm, *, prefix_len, extend_len, batch):
        lookup = self._lookup_module(
            data,
            ks,
            gemm,
            batch=batch,
            sequence=extend_len,
            prefill_prefix_len=prefix_len,
        )
        return (
            (lookup.row_prefix[4], lookup.row_prefix[1], lookup.row_prefix[6])
            if lookup
            else (self.kv_cache_dtype, self.exec_mode, self.num_heads)
        )

    def _select_decode_kv(self, data, ks, gemm, *, batch, prefix_len):
        lookup = self._lookup_module(
            data, ks, gemm, batch=batch, sequence=prefix_len, prefill_prefix_len=None
        )
        return (
            (lookup.row_prefix[4], lookup.row_prefix[1], lookup.row_prefix[6])
            if lookup
            else (self.kv_cache_dtype, self.exec_mode, self.num_heads)
        )

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        if key in cls._prefill_cache and key in cls._decode_cache:
            return
        cls._prefill_cache[key] = load_prefill_mla_module_data(
            database.read_rows("mla_prefill_module")
        )
        cls._decode_cache[key] = load_decode_mla_module_data(
            database.read_rows("mla_decode_module")
        )

    def _model_rows(self, database: PerfDB):
        """The rows of this operation's model, completed with what the model determines."""
        return database.model_rows(
            self.model_path,
            {
                "attention_type": self.attention_type,
                "attn_dtype": self.attn_dtype,
                "quant": self.gemm_quant_mode.value,
            },
        )

    def _resolve_ks(self, database: PerfDB) -> str:
        dispatch_op = "mla_prefill_module" if self.is_prefill else "mla_decode_module"
        return resolve_kernel_source(
            database,
            dispatch_op,
            self.kernel_source,
            quant="fp8",
            exec_mode=self.exec_mode,
        )

    def _resolve_exec_mode(
        self, data: dict, ks: str, gemm: str, *, kv: str | None = None
    ) -> str:
        """The requested exec_mode if collected, else fall back (prefer eager). Lets an
        eager-only table still serve a cuda_graph request (and vice versa) instead of missing.
        """
        kv_dtype = (
            kv if kv is not None else self._resolve_kv_cache_dtype(data, ks, gemm)
        )
        modes = {
            key[1]
            for key in data
            if (key[0], key[2], key[3], key[4], key[5])
            == (ks, self.attention_type, self.attn_dtype, kv_dtype, gemm)
        }
        if self.exec_mode in modes:
            return self.exec_mode
        if self.strict_exec_mode:
            raise DecodeComponentRealizationError(
                "decode component data has no row of the requested execution mode",
                details={
                    "requested_exec_mode": self.exec_mode,
                    "available_exec_modes": sorted(modes),
                    "kernel_source": ks,
                },
            )
        for pref in ("eager", "cuda_graph"):
            if pref in modes:
                return pref
        return self.exec_mode

    def _collected_heads(
        self, data: dict, ks: str, exec_mode: str, gemm: str, *, kv: str | None = None
    ) -> set[int]:
        prefix = self._row_prefix(ks, exec_mode, gemm, kv=kv)[:-1]
        return {int(key[6]) for key in data if key[:6] == prefix}

    def _resolve_num_heads(
        self, data: dict, ks: str, exec_mode: str, gemm: str, *, kv: str | None = None
    ) -> int:
        """Match exact ``num_heads`` when collected; otherwise use the legacy nearest layout."""
        heads = self._collected_heads(data, ks, exec_mode, gemm, kv=kv)
        if not heads or self.num_heads in heads:
            return self.num_heads
        return min(heads, key=lambda h: abs(h - self.num_heads))

    def _record_module(
        self,
        result: PerformanceResult,
        *,
        lookup: _ModuleLookup | None,
        ks: str,
        gemm: str,
        batch: int,
        sequence: int,
        resolution: str,
        resolved_num_heads: int | None = None,
        resolved_kv_cache_dtype: str | None = None,
        resolved_exec_mode: str | None = None,
        miss_detail: str | None = None,
        row_metadata: dict[str, object] | None = None,
        prefill_prefix_len: int = 0,
    ) -> PerformanceResult:
        if not self._evidence_active():
            return result
        sequence_name = "extend_len" if self.is_prefill else "prefix_len"
        used_exec_mode = resolved_exec_mode or self.exec_mode
        used_kv = resolved_kv_cache_dtype or self.kv_cache_dtype
        requested = {
            "batch_size": batch,
            sequence_name: sequence,
            "num_heads": self.num_heads,
            "attn_dtype": self.attn_dtype,
            "kv_cache_dtype": self.kv_cache_dtype,
            "quant": gemm,
            "exec_mode": self.exec_mode,
            "attention_type": self.attention_type,
        }
        if self.is_prefill:
            requested["prefix_len"] = prefill_prefix_len
        used_heads = (
            self.num_heads if resolved_num_heads is None else resolved_num_heads
        )
        resolved = {
            **requested,
            "num_heads": used_heads,
            "exec_mode": used_exec_mode,
            "kv_cache_dtype": used_kv,
        }
        axes = lookup.axes if lookup is not None else ()
        if lookup is not None and axes:
            resolved.update(
                batch_size=lookup.resolved_batch,
                **{sequence_name: lookup.resolved_sequence},
            )
            resolution = linear_resolution(axes)
        if lookup is not None and lookup.quality:
            row_metadata = {
                **(row_metadata or {}),
                "lookup_support": "measured_slope_extrapolation"
                if lookup.quality == 1
                else "nearest_endpoint_estimate",
            }
        if lookup is not None and lookup.transfers:
            row_metadata = {
                **(row_metadata or {}),
                "length_trend_transfers": list(lookup.transfers),
            }
        substitutions: tuple[dict[str, object], ...] = ()
        if used_kv != self.kv_cache_dtype:
            substitutions += (
                {
                    "field": "kv_cache_dtype",
                    "requested": self.kv_cache_dtype,
                    "used": used_kv,
                    "reason": "compatible KV dtype selected for usable shape support",
                },
            )
        if used_exec_mode != self.exec_mode:
            substitutions += (
                {
                    "field": "exec_mode",
                    "requested": self.exec_mode,
                    "used": used_exec_mode,
                    "reason": "compatible execution mode selected for usable shape support",
                },
            )
        if used_heads != self.num_heads:
            substitutions += (
                {
                    "field": "num_heads",
                    "requested": self.num_heads,
                    "used": used_heads,
                    "reason": "nearest available collected MLA head layout",
                },
            )
        return self._record_query(
            result,
            component=(
                "mla_prefill_module" if self.is_prefill else "mla_decode_module"
            ),
            requested_key=requested,
            resolved_key=resolved,
            kernel_source=ks,
            exec_mode=used_exec_mode,
            resolution=resolution,
            axes=axes,
            substitutions=substitutions,
            miss_detail=miss_detail,
            row_metadata=row_metadata,
        )

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        batch, sequence = int(kwargs["batch_size"]), int(kwargs["s"])
        if not self.is_prefill and kwargs.get("beam_width", 1) != 1:
            raise ValueError("MLAModule decode only supports beam_width=1")
        rows = self._model_rows(database)
        type(self).load_data(rows)
        ks, gemm = self._resolve_ks(database), self.gemm_quant_mode.value
        prefill_prefix_len = int(kwargs.get("prefix", 0)) if self.is_prefill else None
        cache = (
            type(self)._prefill_cache if self.is_prefill else type(self)._decode_cache
        )
        data = cache.get(type(self)._cache_key(rows))
        lookup = (
            self._lookup_module(
                data,
                ks,
                gemm,
                batch=batch,
                sequence=sequence,
                prefill_prefix_len=prefill_prefix_len,
            )
            if data
            else None
        )
        detail = None
        if lookup is not None:
            result = PerformanceResult(lookup.latency_ms, source="silicon")
        else:
            if not data:
                detail = "no module table"
            elif self.is_prefill:
                detail = (
                    f"no prefix-extend row for prefix_len={prefill_prefix_len} extend_len={sequence}"
                    if prefill_prefix_len
                    else f"no row for extend_len={sequence}"
                )
            else:
                detail = f"no row for prefix_len={sequence}"
            result = require_silicon_or(
                database,
                _PREFILL_MODULE_OP if self.is_prefill else _DECODE_MODULE_OP,
                detail,
                lambda: self.estimate(database),
            )
        return self._record_module(
            self._scaled(result),
            lookup=lookup,
            ks=ks,
            gemm=gemm,
            batch=batch,
            sequence=sequence,
            resolution=("exact" if not lookup.axes else "interpolated")
            if lookup
            else "sol",
            resolved_num_heads=lookup.row_prefix[6] if lookup else None,
            resolved_kv_cache_dtype=lookup.row_prefix[4] if lookup else None,
            resolved_exec_mode=lookup.row_prefix[1] if lookup else None,
            miss_detail=detail,
            row_metadata={"seq_imbalance_correction_scale": self.scale_factor}
            if self.is_prefill
            else None,
            prefill_prefix_len=prefill_prefix_len or 0,
        )

    def _nearest_prefill(
        self, data, ks, gemm, batch, extend_len, *, prefix_len=0, resolved_prefix=None
    ):
        lookup = self._lookup_module(
            data,
            ks,
            gemm,
            batch=batch,
            sequence=extend_len,
            prefill_prefix_len=prefix_len,
            resolved_prefix=resolved_prefix,
        )
        return lookup.latency_ms if lookup else None

    def _nearest_decode(
        self, data, ks, gemm, batch, prefix_len, *, resolved_prefix=None
    ):
        lookup = self._lookup_module(
            data,
            ks,
            gemm,
            batch=batch,
            sequence=prefix_len,
            prefill_prefix_len=None,
            resolved_prefix=resolved_prefix,
        )
        return lookup.latency_ms if lookup else None
