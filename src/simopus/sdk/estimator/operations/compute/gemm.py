"""GEMM operation and loader (dummy silicon tables)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from simopus.sdk.contracts import database as common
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
from simopus.sdk.perfdb.schema.rows import UNRECORDED
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op
from simopus.sdk.contracts.runtime.execution import require_exec_mode
from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.operations.decode_trace import (
    is_full_trace as _decode_trace_full,
)
from simopus.sdk.estimator.operations.decode_trace import line as _decode_trace_line
from simopus.sdk.estimator.operations.work import ELEMENT_BYTES, Work, precision
from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution

if TYPE_CHECKING:
    from simopus.sdk.perfdb.database import PerfDB

logger = logging.getLogger(__name__)


def _recorded_mode(exec_mode: str | None) -> str | None:
    """Return the execution mode of a row, or ``None`` for a row stored without one."""
    return None if exec_mode == UNRECORDED else exec_mode


def load_gemm_data(rows) -> dict | None:
    """
    Parse GEMM perf file(s) into a nested lookup table.

    Structure: ``data[kernel_source][quant][exec_mode][m][n][k] -> latency_ms``.
    A row whose execution mode is unrecorded was timed with eager launches. Such rows
    are kept under the mode ``None`` and also answer eager queries; rows that name the
    eager mode take precedence. Graph queries prefer Graph rows and may use the
    unrecorded rows as a declared eager approximation.
    """
    if rows is None:
        return None
    data: dict = {}
    spec = spec_by_plan_op("gemm")
    for row in rows:
        values = row_query_identity(spec, row)
        ks = row_kernel_source(spec, row)
        quant = values["quant"]
        m, n, k = values["m"], values["n"], values["k"]
        latency = require_latency_ms(row)
        leaf = (
            data.setdefault(ks, {})
            .setdefault(quant, {})
            .setdefault(_recorded_mode(values.get("exec_mode")), {})
            .setdefault(m, {})
            .setdefault(n, {})
        )
        if k in leaf:
            continue
        leaf[k] = latency
    for source in data.values():
        for modes in source.values():
            unrecorded = modes.get(None)
            if unrecorded is None:
                continue
            eager = modes.setdefault("eager", {})
            for m, columns in unrecorded.items():
                for n, depths in columns.items():
                    bucket = eager.setdefault(m, {}).setdefault(n, {})
                    for k, latency in depths.items():
                        bucket.setdefault(k, latency)
    return data


class GEMM(Operation):
    """
    GEMM in a model pipeline; resolves latency via :meth:`query`.

    Example::

        op = GEMM("ffn_proj", 1.0, m=1024, n=1024, k=1024,
                  quant_mode=GEMMQuantMode.bfloat16, kernel_source="hipblaslt")
        op.query(db)  # PerformanceResult(1.25, source="silicon")
    """

    _data_cache: ClassVar[dict] = {}
    _op_family = "gemm"

    def __init__(
        self,
        name: str,
        scale_factor: float,
        m: int,
        n: int,
        k: int,
        quant_mode: common.GEMMQuantMode,
        kernel_source: str | None = None,
        exec_mode: str | None = None,
        phase_exec_mode: str | None = None,
    ):
        """``exec_mode`` is the mode the product names. ``phase_exec_mode`` is the mode
        of the phase that a model node is priced in: a product that names no mode reads
        its rows when the runs hold no row without a mode for the source and precision."""
        if exec_mode is not None:
            require_exec_mode("exec_mode", exec_mode)
        super().__init__(name, scale_factor)
        self.m = m
        self.n = n
        self.k = k
        self.quant_mode = quant_mode
        self.kernel_source = kernel_source
        self.exec_mode = exec_mode
        self.phase_exec_mode = None if exec_mode is not None else phase_exec_mode

    def work(self) -> Work | None:
        """Return the work of the product; ``None`` at a precision without a matrix rate.

        Example:
            ``GEMM("proj", 1.0, 1024, 2112, 7168, GEMMQuantMode.fp8_block).work()`` ->
            ``Work(flops={"fp8": 31004295168}, hbm_bytes=34144256)``
        """
        dtype = precision(self.quant_mode.value)
        if dtype is None:
            return None
        m, n, k = self.m, self.n, self.k
        return Work(
            flops={dtype: 2 * m * n * k},
            # The input and the output at BF16, the weight at its stored width.
            hbm_bytes=2 * m * k + ELEMENT_BYTES[dtype] * n * k + 2 * m * n,
        )

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        data = type(self)._cached_table(database)
        m, n, k = self.m, self.n, self.k
        quant = self.quant_mode.value

        if data is None:
            return self._estimated(
                database, f"m={m},n={n},k={k}", quant, "?", "no_gemm_table"
            )

        mode, ks = self._lookup(database, data, quant)
        if ks not in data:
            return self._estimated(
                database, f"kernel_source={ks}", quant, ks, "missing_kernel_bucket"
            )

        quant_table = data[ks].get(quant)
        if not quant_table:
            return self._estimated(
                database, f"quant={quant}", quant, ks, "missing_quant_bucket"
            )

        table = quant_table.get(mode)
        resolved_mode = mode
        substitutions: tuple[dict[str, object], ...] = ()
        if not table and self.exec_mode == "cuda_graph":
            # Only pre-mode records qualify for this compatibility path. Do not
            # turn a new eager-only dataset into Graph coverage.
            table = quant_table.get(None)
            if table:
                resolved_mode = "eager"
                substitutions = (
                    {
                        "field": "exec_mode",
                        "requested": "cuda_graph",
                        "used": "eager",
                        "reason": "historical eager GEMM used as a CUDA Graph approximation",
                    },
                )
        if not table:
            detail = f"quant={quant},exec_mode={self.exec_mode!r}"
            if self.phase_exec_mode is not None:
                # Neither a row without a mode nor a row of the mode of the phase.
                detail += f",phase_exec_mode={self.phase_exec_mode!r}"
            return self._estimated(
                database, detail, quant, ks, "missing_execution_mode_bucket"
            )

        try:
            lat = float(table[m][n][k])
            out = self._scaled(PerformanceResult(lat, source="silicon"))
            self._trace_gemm(
                database,
                quant,
                ks,
                "exact_table",
                m,
                n,
                k,
                out,
                resolved_mode=resolved_mode,
                substitutions=substitutions,
            )
            return out
        except KeyError:
            # Separable linear interpolation on (m, n, k): at each m-slab we linearly blend
            # n, then k; then blend across m. Clamped outside the collected grid on each axis.
            # Still silicon-backed; do not wrap in require_silicon_or (see comment above).
            try:
                lat, mp, np, kp, axes = self._interpolate_pick(table, m, n, k)
                out = self._scaled(PerformanceResult(lat, source="silicon"))
                self._trace_gemm(
                    database,
                    quant,
                    ks,
                    "separable_linear_mnk",
                    mp,
                    np,
                    kp,
                    out,
                    requested_mnk=(m, n, k),
                    axes=axes,
                    resolved_mode=resolved_mode,
                    substitutions=substitutions,
                )
                return out
            except (KeyError, LookupError, ValueError):
                return self._estimated(
                    database,
                    f"m={m},n={n},k={k},quant={quant},ks={ks}",
                    quant,
                    ks,
                    "sol_fallback",
                )

    def _lookup(
        self, database: PerfDB, data: dict, quant: str
    ) -> tuple[str | None, str]:
        """Return the execution mode whose rows answer this product, and their source.

        The mode is the one the product names. A product that names none reads the rows
        stored without a mode. Runs whose rows all record their mode hold none for the
        source and the precision: the product of a model node then reads the rows of
        the mode of its phase (``phase_exec_mode``), when the runs hold rows of that mode.
        The source is the one the dispatch names for the mode that answers.
        """

        def source_of(mode: str | None) -> str:
            return resolve_kernel_source(
                database,
                self._op_family,
                self.kernel_source,
                quant=quant,
                exec_mode=mode,
            )

        def rows(source: str, mode: str | None) -> dict | None:
            return data.get(source, {}).get(quant, {}).get(mode)

        # A product with the mode of a phase names none itself (see ``__init__``).
        named = self.exec_mode, source_of(self.exec_mode)
        of_phase = self.phase_exec_mode
        if of_phase is None or rows(named[1], None):
            return named
        source = source_of(of_phase)
        return (of_phase, source) if rows(source, of_phase) else named

    def _estimated(
        self, database: PerfDB, detail: str, quant: str, ks: str, mode: str
    ) -> PerformanceResult:
        """Answer the miss ``detail`` with the estimate; in SILICON it is raised."""
        out = self._scaled(
            require_silicon_or(
                database, "gemm", detail, lambda: self.estimate(database)
            )
        )
        self._trace_gemm(database, quant, ks, mode, self.m, self.n, self.k, out)
        return out

    def _trace_gemm(
        self,
        database: PerfDB,
        quant: str,
        ks: str,
        mode: str,
        m_pick: int,
        n_pick: int,
        k_pick: int,
        out: PerformanceResult,
        *,
        requested_mnk: tuple[int, int, int] | None = None,
        axes: tuple[dict[str, object], ...] = (),
        resolved_mode: str | None = None,
        substitutions: tuple[dict[str, object], ...] = (),
    ) -> None:
        ms, source = float(out), out.source
        requested = requested_mnk or (m_pick, n_pick, k_pick)
        used_mode = self.exec_mode if resolved_mode is None else resolved_mode
        resolution = (
            "exact"
            if mode == "exact_table"
            else linear_resolution(axes)
            if mode == "separable_linear_mnk"
            else "sol"
            if source == "sol"
            else "fallback"
        )
        self._record_query(
            out,
            component="gemm",
            requested_key={
                "m": requested[0],
                "n": requested[1],
                "k": requested[2],
                "quant": quant,
                **({"exec_mode": self.exec_mode} if self.exec_mode is not None else {}),
            },
            resolved_key={
                "m": m_pick,
                "n": n_pick,
                "k": k_pick,
                "quant": quant,
                **({"exec_mode": used_mode} if used_mode is not None else {}),
            },
            kernel_source=ks,
            exec_mode=used_mode,
            resolution=resolution,
            axes=axes,
            substitutions=substitutions,
            execution_mode_approximation=bool(substitutions),
            miss_detail=None
            if resolution in {"exact", "interpolated", "extrapolated"}
            else mode,
        )
        if not _decode_trace_full():
            return
        if "decode" not in self.name:
            return
        req = "" if requested_mnk is None else f" requested_mnk={requested_mnk}"
        _decode_trace_line(
            "decode GEMM op=%s family=gemm database=%s mode=%s kernel_source=%s quant=%s "
            "picked_mnk=(%s,%s,%s) latency_ms=%.6f source=%s%s",
            self.name,
            database_name(database),
            mode,
            ks,
            quant,
            m_pick,
            n_pick,
            k_pick,
            ms,
            source,
            req,
        )

    def _sorted_m_keys_for_n(self, table: dict, n: int) -> list[int]:
        """
        ``m`` grid points that actually carry the requested ``n`` column.

        Excludes unrelated ``m`` slabs (e.g. a tiny square matmul row) so ``m``
        interpolation does not blend gate shapes with unrelated benchmarks.
        """
        out: list[int] = []
        for mk in sorted(table.keys()):
            sub = table.get(mk)
            if not isinstance(sub, dict):
                continue
            leaf = sub.get(n)
            if not isinstance(leaf, dict) or not leaf:
                continue
            out.append(int(mk))
        return out if out else sorted(int(x) for x in table.keys())

    def _interp_nested_linear_k(
        self, leaf: dict, k: int
    ) -> tuple[float, int, int, float]:
        k_keys = sorted(leaf.keys())
        k0, k1, wk = bracket_1d_linear(k_keys, k)
        return interp_1d_linear(k_keys, leaf, k), int(k0), int(k1), wk

    def _interp_nested_linear_at_m(
        self, sub: dict, n: int, k: int
    ) -> tuple[float, int, int, float, tuple[tuple[int, int, int, float], ...]]:
        n_keys = sorted(sub.keys())
        n0, n1, wn = bracket_1d_linear(n_keys, n)
        v0, k00, k01, wk0 = self._interp_nested_linear_k(sub[n0], k)
        k_brackets = [(int(n0), k00, k01, wk0)]
        if n1 == n0:
            return v0, int(n0), int(n1), wn, tuple(k_brackets)
        v1, k10, k11, wk1 = self._interp_nested_linear_k(sub[n1], k)
        k_brackets.append((int(n1), k10, k11, wk1))
        return (
            (1.0 - wn) * v0 + wn * v1,
            int(n0),
            int(n1),
            wn,
            tuple(k_brackets),
        )

    def _interpolate_pick(
        self, table: dict, m: int, n: int, k: int
    ) -> tuple[float, int, int, int, tuple[dict[str, object], ...]]:
        """
        Separable linear blend along ``k``, then ``n``, then ``m`` (clamped at grid edges).

        Trace tuple ``(m_pick, n_pick, k_pick)`` is the low-corner bracket on ``m`` and the
        corresponding low corners used under ``table[m_pick]`` for ``n`` / ``k``.
        """
        m_keys = self._sorted_m_keys_for_n(table, n)
        m0, m1, wm = bracket_1d_linear(m_keys, m)
        v0, n00, n01, wn0, k_brackets0 = self._interp_nested_linear_at_m(
            table[m0], n, k
        )
        slab_evidence = [(int(m0), n00, n01, wn0, k_brackets0)]
        if m1 == m0:
            lat = v0
        else:
            v1, n10, n11, wn1, k_brackets1 = self._interp_nested_linear_at_m(
                table[m1], n, k
            )
            slab_evidence.append((int(m1), n10, n11, wn1, k_brackets1))
            lat = (1.0 - wm) * v0 + wm * v1
        axes: tuple[dict[str, object], ...] = ()
        if self._evidence_active():
            axis_list = [linear_axis("m", m, m0, m1, wm)]
            for m_key, n0, n1, wn, k_brackets in slab_evidence:
                axis_list.append(linear_axis(f"n@m={m_key}", n, n0, n1, wn))
                for n_key, k0, k1, wk in k_brackets:
                    axis_list.append(
                        linear_axis(f"k@m={m_key},n={n_key}", k, k0, k1, wk)
                    )
            axes = tuple(axis_list)
        first_m, first_n, _, _, first_k_brackets = slab_evidence[0]
        first_k = first_k_brackets[0][1]
        return float(lat), first_m, first_n, first_k, axes

    def _interpolate(self, table: dict, m: int, n: int, k: int) -> PerformanceResult:
        lat, _, _, _, _ = self._interpolate_pick(table, m, n, k)
        return PerformanceResult(lat, source="silicon")

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        cls._load_data_call_count[cls.__name__] = (
            cls._load_data_call_count.get(cls.__name__, 0) + 1
        )
        if key in cls._data_cache:
            return
        cls._data_cache[key] = load_gemm_data(database.read_rows("gemm"))
