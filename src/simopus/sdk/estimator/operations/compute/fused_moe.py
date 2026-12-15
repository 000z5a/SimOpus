"""The routed experts of a MoE as one operator (``fused_moe``; DeepSeek-V3 / R1)."""

from __future__ import annotations

import logging
from typing import ClassVar

from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution
from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.contracts.database import MoEQuantMode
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
from simopus.sdk.estimator.operations.work import ELEMENT_BYTES, Work, precision
from simopus.sdk.perfdb.schema.rows import UNRECORDED
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op
from simopus.sdk.contracts.runtime.execution import require_exec_mode

logger = logging.getLogger(__name__)

_FUSED_MOE_OP = "fused_moe"


def load_fused_moe_data(rows) -> dict | None:
    """
    Build nested lookup::

        data[kernel_source][quant][exec_mode][distribution][num_experts_per_tok][num_experts][hidden_size][moe_intermediate_size][moe_tp_size][moe_ep_size][num_tokens] -> latency_ms

    Rows without an execution mode retain their original unspecified bucket;
    they cannot establish an explicit eager or Graph measurement.
    """
    if rows is None:
        return None
    if not rows:
        return {}
    data: dict = {}
    spec = spec_by_plan_op(_FUSED_MOE_OP)
    for row in rows:
        values = row_query_identity(spec, row)
        kernel_source = row_kernel_source(spec, row)
        quant = values["quant"]
        dist = values["distribution"]
        num_experts_per_tok = values["num_experts_per_tok"]
        num_experts = values["num_experts"]
        hidden_size = values["hidden_size"]
        moe_intermediate_size = values["moe_intermediate_size"]
        moe_tp_size = values["moe_tp_size"]
        moe_ep_size = values["moe_ep_size"]
        num_tokens = values["num_tokens"]
        latency = require_latency_ms(row)
        leaf = (
            data.setdefault(kernel_source, {})
            .setdefault(quant, {})
            .setdefault(
                None
                if values.get("exec_mode") == UNRECORDED
                else values.get("exec_mode"),
                {},
            )
            .setdefault(dist, {})
            .setdefault(num_experts_per_tok, {})
            .setdefault(num_experts, {})
            .setdefault(hidden_size, {})
            .setdefault(moe_intermediate_size, {})
            .setdefault(moe_tp_size, {})
            .setdefault(moe_ep_size, {})
        )
        if num_tokens not in leaf:
            leaf[num_tokens] = latency
    return data


class FusedMoe(Operation):
    """
    Fused routed MoE kernel latency from the ``FusedMoe`` rows (``prediction_fused_moe``).

    Query kwargs:
        ``num_tokens`` or ``x``: token count before top-k routing (per rank).
    """

    _data_cache: ClassVar[dict] = {}
    _op_family = "fused_moe"

    def __init__(
        self,
        name: str,
        scale_factor: float,
        *,
        hidden_size: int,
        moe_intermediate_size: int,
        num_experts_per_tok: int,
        num_experts: int,
        moe_tp_size: int,
        moe_ep_size: int,
        quant_mode: MoEQuantMode = MoEQuantMode.fp8_block,
        workload_distribution: str = "balanced",
        is_gated: bool = True,
        kernel_source: str | None = None,
        exec_mode: str | None = None,
        phase_exec_mode: str | None = None,
    ) -> None:
        """``exec_mode`` is the mode the operation names. ``phase_exec_mode`` is the mode
        of the phase that a model node is priced in: an operation that names no mode
        reads its rows when the runs hold no row without a mode for the geometry."""
        if exec_mode is not None:
            require_exec_mode("exec_mode", exec_mode)
        super().__init__(name, scale_factor)
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.num_experts = num_experts
        self.moe_tp_size = moe_tp_size
        self.moe_ep_size = moe_ep_size
        self.quant_mode = quant_mode
        self.workload_distribution = workload_distribution
        self.is_gated = is_gated
        self.kernel_source = kernel_source
        self.exec_mode = exec_mode
        self.phase_exec_mode = None if exec_mode is not None else phase_exec_mode

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        if key in cls._data_cache:
            return
        cls._data_cache[key] = load_fused_moe_data(database.read_rows("fused_moe"))

    def work(self, *, num_tokens: int) -> Work:
        """Return the work of one rank on ``num_tokens`` tokens routed over the experts.

        The rank holds ``num_experts / moe_ep_size`` experts, each with
        ``1 / moe_tp_size`` of its intermediate size, and serves as large a share of the
        ``num_tokens * num_experts_per_tok`` assignments. An assignment is a product
        with each matrix of its expert, three in a gated expert and two otherwise: it
        reads its token, writes and reads the intermediate activations and writes its
        output, all at BF16. Each of its intermediate values also takes the vector
        operations of its activation: four in a gated expert, an exponential, an add
        and a divide for the SiLU of the gate and the product with the up value, and
        at least one otherwise. The weights read are those of the experts the tokens
        touch: ``min(num_experts, num_tokens * num_experts_per_tok)`` under
        ``balanced`` routing, which spreads its assignments evenly, and the number
        expected under uniform routing for any other distribution.

        Example:
            ``FusedMoe("moe", 1.0, hidden_size=7168, moe_intermediate_size=2048,
            num_experts_per_tok=8, num_experts=256, moe_tp_size=1,
            moe_ep_size=1).work(num_tokens=1024)`` ->
            ``Work(flops={"fp8": 721554505728.0}, vector_flops=67108864.0,
            hbm_bytes=11609833472.0)``
        """
        dtype = precision(self.quant_mode.value)
        matrices = 3 if self.is_gated else 2
        intermediate = self.moe_intermediate_size / self.moe_tp_size
        assignments = num_tokens * self.num_experts_per_tok / self.moe_ep_size
        if self.workload_distribution == "balanced":
            touched = min(self.num_experts, num_tokens * self.num_experts_per_tok)
        else:
            touched = self.num_experts * (
                1 - (1 - self.num_experts_per_tok / self.num_experts) ** num_tokens
            )
        weights = matrices * self.hidden_size * intermediate
        return Work(
            flops={dtype: 2 * assignments * weights},
            vector_flops=(4 if self.is_gated else 1) * assignments * intermediate,
            hbm_bytes=2 * assignments * (2 * self.hidden_size + matrices * intermediate)
            + touched / self.moe_ep_size * weights * ELEMENT_BYTES[dtype],
        )

    def _token_dict(
        self, data: dict, kernel_source: str, *, exec_mode: str | None
    ) -> dict[int, float] | None:
        quant = self.quant_mode.value
        quant_table = data.get(kernel_source, {}).get(quant, {}).get(exec_mode)
        if not quant_table:
            return None
        dist_table = quant_table.get(self.workload_distribution)
        if not dist_table:
            return None
        try:
            return dist_table[self.num_experts_per_tok][self.num_experts][
                self.hidden_size
            ][self.moe_intermediate_size][self.moe_tp_size][self.moe_ep_size]
        except KeyError:
            return None

    def query(self, database: PerfDB, **kwargs) -> PerformanceResult:
        num_tokens = int(kwargs.get("num_tokens", kwargs.get("x", 1)))
        data = type(self)._cached_table(database)
        quant = self.quant_mode.value
        used_distribution = self.workload_distribution
        substitutions = ()
        base_key = {
            "num_tokens": num_tokens,
            "hidden_size": self.hidden_size,
            "moe_intermediate_size": self.moe_intermediate_size,
            "num_experts_per_tok": self.num_experts_per_tok,
            "num_experts": self.num_experts,
            "moe_tp_size": self.moe_tp_size,
            "moe_ep_size": self.moe_ep_size,
            "quant": quant,
            "distribution": self.workload_distribution,
        }
        if self.exec_mode is not None:
            base_key["exec_mode"] = self.exec_mode

        def estimated(detail: str, kernel_source: str | None) -> PerformanceResult:
            """Answer the miss ``detail`` with the estimate; in SILICON it is raised."""
            out = self._scaled(
                require_silicon_or(
                    database,
                    _FUSED_MOE_OP,
                    detail,
                    lambda: self.estimate(database, num_tokens=num_tokens),
                )
            )
            return self._record_query(
                out,
                component="fused_moe",
                exec_mode=self.exec_mode,
                requested_key=base_key,
                resolved_key={**base_key, "distribution": used_distribution},
                resolution="sol",
                kernel_source=kernel_source,
                substitutions=substitutions,
                miss_detail=detail,
            )

        if not data:
            return estimated("no fused_moe table", self.kernel_source)

        # Select the exact source bucket declared by versioned dispatch.
        spec = spec_by_plan_op(_FUSED_MOE_OP)
        kernel_source = resolve_kernel_source(
            database,
            self._op_family,
            self.kernel_source,
            quant=spec.resolve_dispatch_quant(self.quant_mode.value),
            exec_mode=self.exec_mode,
        )
        resolved_mode = self.exec_mode
        resolved_key: dict[str, object] = dict(base_key)
        token_dict = self._token_dict(data, kernel_source, exec_mode=self.exec_mode)
        # Historical rows remain usable without claiming a measured execution mode.
        if not token_dict and self.exec_mode is not None:
            token_dict = self._token_dict(data, kernel_source, exec_mode=None)
            if token_dict:
                resolved_mode = None
                resolved_key["exec_mode"] = None
                substitutions = (
                    {
                        "field": "exec_mode",
                        "requested": self.exec_mode,
                        "used": None,
                        "reason": "historical MoE measurement does not record execution mode",
                    },
                )
        # Runs whose rows all record their mode hold no row without one: a model node
        # that names no mode then reads the rows of the mode of its phase.
        of_phase = self.phase_exec_mode
        if not token_dict and of_phase is not None:
            source = resolve_kernel_source(
                database,
                self._op_family,
                self.kernel_source,
                quant=spec.resolve_dispatch_quant(self.quant_mode.value),
                exec_mode=of_phase,
            )
            token_dict = self._token_dict(data, source, exec_mode=of_phase)
            if token_dict:
                kernel_source = source
                resolved_mode = of_phase
                resolved_key["exec_mode"] = of_phase
        if not token_dict:
            detail = (
                f"shape hidden_size={self.hidden_size} "
                f"moe_intermediate_size={self.moe_intermediate_size} "
                f"num_experts_per_tok={self.num_experts_per_tok} "
                f"num_experts={self.num_experts} "
                f"moe_tp_size={self.moe_tp_size} moe_ep_size={self.moe_ep_size} quant={quant} "
                f"distribution={self.workload_distribution}"
                f" exec_mode={self.exec_mode!r}"
            )
            by_mode = data.get(kernel_source, {}).get(quant, {})
            if of_phase is not None and by_mode and not by_mode.get(None):
                # The rows of the source and the precision all record their mode, so
                # those of the mode of the phase were the ones to answer. Runs with a
                # row without a mode, or with no row of this source and precision,
                # report the miss as an operation that names no mode does.
                detail += f" phase_exec_mode={of_phase!r}"
            return estimated(detail, kernel_source)

        if num_tokens in token_dict:
            out = self._scaled(
                PerformanceResult(token_dict[num_tokens], source="silicon")
            )
            return self._record_query(
                out,
                component="fused_moe",
                exec_mode=resolved_mode,
                requested_key=base_key,
                resolved_key={
                    **resolved_key,
                    "distribution": used_distribution,
                },
                resolution="exact",
                kernel_source=kernel_source,
                substitutions=substitutions,
            )

        keys = sorted(token_dict.keys())
        try:
            lat = interp_1d_linear(keys, token_dict, num_tokens)
            out = self._scaled(PerformanceResult(lat, source="silicon"))
            if not self._evidence_active():
                return out
            lo, hi, weight = bracket_1d_linear(keys, num_tokens)
            axes = (linear_axis("num_tokens", num_tokens, lo, hi, weight),)
            return self._record_query(
                out,
                component="fused_moe",
                exec_mode=resolved_mode,
                requested_key=base_key,
                resolved_key={
                    **resolved_key,
                    "num_tokens": lo,
                    "distribution": used_distribution,
                },
                resolution=linear_resolution(axes),
                kernel_source=kernel_source,
                axes=axes,
                substitutions=substitutions,
            )
        except KeyError:
            return estimated(f"num_tokens={num_tokens}", kernel_source)
