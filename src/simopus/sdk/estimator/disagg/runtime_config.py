"""Runtime inputs for static disaggregated (prefill / decode) prediction."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from simopus.schema import RuntimeValidationError
from simopus.sdk.contracts.runtime.parallelism import (
    SglangParallelLayout,
    resolve_sglang_parallel_layout,
)
from simopus.sdk.contracts.runtime.contract import (
    require_optional_string as _require_optional_string,
    require_positive_int as _require_positive_int,
    runtime_payload,
    runtime_to_dict,
)
from simopus.sdk.contracts.runtime.execution import (
    read_phase_exec_mode_payload,
    resolve_phase_exec_modes,
    serialize_phase_exec_modes,
)

_DISAGG_RUNTIME_FIELDS = (
    "isl",
    "osl",
    "prefill_tp_size",
    "prefill_pp_size",
    "decode_tp_size",
    "decode_pp_size",
    "prefill_attention_dp_size",
    "decode_attention_dp_size",
    "prefill_moe_tp_size",
    "prefill_moe_ep_size",
    "decode_moe_tp_size",
    "decode_moe_ep_size",
    "prefill_batch_size",
    "decode_batch_size",
    "prefill_num_workers",
    "decode_num_workers",
    "attn_dtype",
    "kv_cache_dtype",
    "moe_distribution",
    "prefill_latency_factor",
    "decode_latency_factor",
    "rate_matching_prefill_degradation",
    "rate_matching_decode_degradation",
    "disagg_ttft_merge_factor",
    "disagg_ttft_prefill_queue_ms",
    "disagg_ttft_prefill_queue_kappa",
    "chunked_prefill_size",
    "kv_transfer_backend",
    "kv_transfer_fixed_ms",
    "kv_transfer_bandwidth_bps",
    "kv_transfer_latency_factor",
    "kv_transfer_tp_parallel",
    "kv_transfer_ms_override",
)


def _require_string(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} ({value!r}) must be a non-empty string.")


def _require_number(name: str, value: Any, *, minimum: float, inclusive: bool) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (value < minimum if inclusive else value <= minimum)
    ):
        operator = ">=" if inclusive else ">"
        raise ValueError(
            f"{name} ({value!r}) must be a finite number {operator} {minimum}."
        )


@dataclass(frozen=True, slots=True)
class DisaggRuntimeConfig:
    """
    One static disagg evaluation point: independent prefill vs decode placement and workers.

    The slower of prefill and decode limits throughput (see ``disagg.summary``).
    ``seq/s = min(prefill_seq/s * Wp * α, decode_seq/s * Wd * β)`` with default ``α=0.9``, ``β=0.92``.

    Without a matching fixed PD TTFT parameter set, ``disagg_ttft_merge_factor`` scales
    reported prefill TTFT to account for queueing. The default factor is ``1.8``.
    Set it to ``1.0`` to omit the multiplier. A matching parameter set replaces the
    reported mean TTFT and bypasses both the multiplier and the legacy queue term.

    Attributes:
        isl: Prompt length (prefill).
        osl: Output sequence length (same semantics as :class:`StaticRuntimeConfig`).
        prefill_tp_size / prefill_pp_size: Tensor / pipeline parallel on prefill workers.
        decode_tp_size / decode_pp_size: Tensor / pipeline parallel on decode workers.
        prefill_attention_dp_size / decode_attention_dp_size: Role-specific attention DP.
        prefill_batch_size: Micro-batch on each prefill worker (``global_bs`` for static_prefill).
        decode_batch_size: Micro-batch on each decode worker (``global_bs`` for static_decode).
        prefill_num_workers: Number of prefill replicas (``Wp``).
        decode_num_workers: Number of decode replicas (``Wd``).
        prefill_exec_mode: Prefill measurement mode; defaults to ``eager``.
        decode_exec_mode: Decode measurement mode; defaults to ``cuda_graph``.
        exec_mode: Deprecated shared-mode override; cannot accompany phase modes.
        attn_dtype / kv_cache_dtype: PerfDB keys shared across roles.
        moe_distribution: DeepSeek decode routed-expert workload distribution.
        prefill_latency_factor: Multiplier on prefill wall ms.
        decode_latency_factor: Multiplier on decode sequence wall ms.
        rate_matching_prefill_degradation: ``α`` in rate matching (default ``0.9``).
        rate_matching_decode_degradation: ``β`` in rate matching (default ``0.92``).
        disagg_ttft_merge_factor: Raw TTFT multiplier when no fixed PD TTFT parameters match.
        kv_transfer_backend: ``none`` (default) or ``mori`` / ``mooncake`` / ``nixl`` for PD KV
            transfer added to TTFT and prefill worker cycle. ``auto`` → ``mori``.
        kv_transfer_fixed_ms: Bootstrap + alloc overhead (ms); ``None`` uses backend default.
        kv_transfer_bandwidth_bps: Single sending/receiving pair's one-way payload bytes per
            second at the modeled concurrency. Defaults to the link rate in the GPU description.
        kv_transfer_latency_factor: Multiplier on computed KV transfer ms.
        kv_transfer_tp_parallel: When true, ``tp`` prefill→decode links run in parallel
            (bytes per link ``≈ total / prefill_tp``).
        kv_transfer_ms_override: If set, bypasses byte/BW model (still scaled by ``kv_transfer_latency_factor``).
    """

    isl: int
    osl: int
    prefill_tp_size: int = 1
    prefill_pp_size: int = 1
    decode_tp_size: int = 1
    decode_pp_size: int = 1
    prefill_attention_dp_size: int = 1
    decode_attention_dp_size: int = 1
    prefill_moe_tp_size: int | None = None
    prefill_moe_ep_size: int = 1
    decode_moe_tp_size: int | None = None
    decode_moe_ep_size: int = 1
    prefill_batch_size: int = 1
    decode_batch_size: int = 1
    prefill_num_workers: int = 1
    decode_num_workers: int = 1
    exec_mode: str | None = None
    attn_dtype: str | None = None
    kv_cache_dtype: str | None = None
    moe_distribution: str | None = None
    prefill_latency_factor: float = 1.0
    decode_latency_factor: float = 1.0
    rate_matching_prefill_degradation: float = 0.9
    rate_matching_decode_degradation: float = 0.92
    disagg_ttft_merge_factor: float = 1.8
    # Prefill-queue TTFT term (ms per unit of per-instance offered concurrency above 1):
    #   ttft += slope * max(0, decode_batch_size / prefill_num_workers - 1)
    # Concurrency uses decode_batch_size (steady in-flight requests); prefill_num_workers is
    # the request-level parallelism (prefill instances), NOT tp.
    #
    # The slope is set one of two ways (kappa takes precedence when > 0):
    #   * disagg_ttft_prefill_queue_kappa (PREFERRED): a *dimensionless, framework-level*
    #     coefficient reused across models / parallelism. The actual slope is computed as
    #     ``kappa * marginal_prefill_ms`` where ``marginal_prefill_ms = ISL / T_pref`` is the
    #     per-request prefill service at the chunked-prefill saturated throughput T_pref, a
    #     model/config quantity SimOpus computes. So changing model or parallelism
    #     auto-recomputes the slope; only kappa is calibrated once per platform+framework.
    #   * disagg_ttft_prefill_queue_ms: a direct ms slope (fallback / manual override).
    # 0 for both disables the term (legacy constant-factor TTFT).
    disagg_ttft_prefill_queue_ms: float = 0.0
    disagg_ttft_prefill_queue_kappa: float = 0.0
    # Chunked-prefill token cap (sglang --chunked-prefill-size / max_prefill_tokens); sets the
    # batch used to measure the saturated prefill throughput T_pref for the kappa slope.
    chunked_prefill_size: int = 16384
    kv_transfer_backend: str = "none"
    kv_transfer_fixed_ms: float | None = None
    kv_transfer_bandwidth_bps: float | None = None
    kv_transfer_latency_factor: float = 1.0
    kv_transfer_tp_parallel: bool = True
    kv_transfer_ms_override: float | None = None
    prefill_exec_mode: str | None = None
    decode_exec_mode: str | None = None
    _legacy_execution: bool = field(
        default=False, repr=False, compare=False, kw_only=True
    )

    def __post_init__(self) -> None:
        prefill, decode = resolve_phase_exec_modes(
            self.prefill_exec_mode,
            self.decode_exec_mode,
            self.exec_mode,
            legacy_payload=self._legacy_execution,
        )
        if self.exec_mode is None and not self._legacy_execution:
            object.__setattr__(self, "prefill_exec_mode", prefill)
            object.__setattr__(self, "decode_exec_mode", decode)
        for name, v in (
            ("isl", self.isl),
            ("osl", self.osl),
            ("prefill_tp_size", self.prefill_tp_size),
            ("prefill_pp_size", self.prefill_pp_size),
            ("decode_tp_size", self.decode_tp_size),
            ("decode_pp_size", self.decode_pp_size),
            ("prefill_attention_dp_size", self.prefill_attention_dp_size),
            ("decode_attention_dp_size", self.decode_attention_dp_size),
            ("prefill_moe_ep_size", self.prefill_moe_ep_size),
            ("decode_moe_ep_size", self.decode_moe_ep_size),
            ("prefill_batch_size", self.prefill_batch_size),
            ("decode_batch_size", self.decode_batch_size),
            ("prefill_num_workers", self.prefill_num_workers),
            ("decode_num_workers", self.decode_num_workers),
            ("chunked_prefill_size", self.chunked_prefill_size),
        ):
            _require_positive_int(name, v)
        for name, value in (
            ("prefill_moe_tp_size", self.prefill_moe_tp_size),
            ("decode_moe_tp_size", self.decode_moe_tp_size),
        ):
            if value is not None:
                _require_positive_int(name, value)
        for name, value in (
            ("exec_mode", self.exec_mode),
            ("attn_dtype", self.attn_dtype),
            ("kv_cache_dtype", self.kv_cache_dtype),
            ("moe_distribution", self.moe_distribution),
        ):
            _require_optional_string(name, value)
        _require_string("kv_transfer_backend", self.kv_transfer_backend)
        if type(self.kv_transfer_tp_parallel) is not bool:
            raise ValueError(
                "kv_transfer_tp_parallel "
                f"({self.kv_transfer_tp_parallel!r}) must be a boolean."
            )
        for name, value in (
            ("prefill_latency_factor", self.prefill_latency_factor),
            ("decode_latency_factor", self.decode_latency_factor),
            ("disagg_ttft_merge_factor", self.disagg_ttft_merge_factor),
            (
                "rate_matching_prefill_degradation",
                self.rate_matching_prefill_degradation,
            ),
            ("rate_matching_decode_degradation", self.rate_matching_decode_degradation),
            ("kv_transfer_latency_factor", self.kv_transfer_latency_factor),
        ):
            _require_number(name, value, minimum=0, inclusive=False)
        for name, value in (
            ("disagg_ttft_prefill_queue_ms", self.disagg_ttft_prefill_queue_ms),
            ("disagg_ttft_prefill_queue_kappa", self.disagg_ttft_prefill_queue_kappa),
        ):
            _require_number(name, value, minimum=0, inclusive=True)
        for name, value, inclusive in (
            ("kv_transfer_fixed_ms", self.kv_transfer_fixed_ms, True),
            ("kv_transfer_bandwidth_bps", self.kv_transfer_bandwidth_bps, False),
            ("kv_transfer_ms_override", self.kv_transfer_ms_override, True),
        ):
            if value is not None:
                _require_number(name, value, minimum=0, inclusive=inclusive)
        self.resolved_prefill_layout()
        self.resolved_decode_layout()

    def to_dict(self) -> dict[str, Any]:
        result = runtime_to_dict(self, kind="disagg")
        serialize_phase_exec_modes(self, result["payload"])
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DisaggRuntimeConfig":
        payload = runtime_payload(
            data,
            kind="disagg",
            fields=_DISAGG_RUNTIME_FIELDS,
            optional_fields=(
                "exec_mode",
                "prefill_exec_mode",
                "decode_exec_mode",
            ),
        )
        try:
            return cls(**read_phase_exec_mode_payload(payload))
        except (TypeError, ValueError) as exc:
            raise RuntimeValidationError(
                f"invalid disagg runtime payload: {exc}"
            ) from exc

    def resolved_prefill_moe_tp_size(self) -> int:
        """MoE TP for prefill PerfDB lookup (SGLang ``moe_tp_size = tp/ep`` when hybrid)."""
        return self.resolved_prefill_layout().moe_tp_size

    def resolved_decode_moe_tp_size(self) -> int:
        """MoE TP for decode PerfDB lookup."""
        return self.resolved_decode_layout().moe_tp_size

    @property
    def resolved_prefill_exec_mode(self) -> str | None:
        return resolve_phase_exec_modes(
            self.prefill_exec_mode,
            self.decode_exec_mode,
            self.exec_mode,
            legacy_payload=self._legacy_execution,
        )[0]

    @property
    def resolved_decode_exec_mode(self) -> str | None:
        return resolve_phase_exec_modes(
            self.prefill_exec_mode,
            self.decode_exec_mode,
            self.exec_mode,
            legacy_payload=self._legacy_execution,
        )[1]

    def resolved_prefill_layout(self) -> SglangParallelLayout:
        return resolve_sglang_parallel_layout(
            attention_tp=self.prefill_tp_size,
            attention_dp_size=self.prefill_attention_dp_size,
            ep_size=self.prefill_moe_ep_size,
            moe_tp_override=self.prefill_moe_tp_size,
            pp_size=self.prefill_pp_size,
        )

    def resolved_decode_layout(self) -> SglangParallelLayout:
        return resolve_sglang_parallel_layout(
            attention_tp=self.decode_tp_size,
            attention_dp_size=self.decode_attention_dp_size,
            ep_size=self.decode_moe_ep_size,
            moe_tp_override=self.decode_moe_tp_size,
            pp_size=self.decode_pp_size,
        )
