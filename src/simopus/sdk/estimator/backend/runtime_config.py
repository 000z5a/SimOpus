"""Runtime inputs for Phase 1 static prediction."""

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

_STATIC_RUNTIME_FIELDS = (
    "isl",
    "osl",
    "batch_size",
    "tp_size",
    "pp_size",
    "attention_dp_size",
    "moe_tp_size",
    "moe_ep_size",
    "attn_dtype",
    "kv_cache_dtype",
    "moe_distribution",
    "prefill_latency_factor",
    "decode_latency_factor",
)


def _require_positive_factor(name: str, value: Any) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} ({value}) must be > 0.")


@dataclass(frozen=True, slots=True)
class StaticRuntimeConfig:
    """
    Runtime parameters for one static evaluation point.

    Attributes:
        isl: Input (prompt) sequence length.
        osl: Output sequence length (including final EOS if modeled in length).
        batch_size: Decode micro-batch (global concurrent tokens / requests for this row).
        tp_size: Tensor parallel width (1 = no TP).
        pp_size: Pipeline-parallel size. Latency scales by ``1 + (pp-1)*arch.pp_bubble_per_extra_rank`` when set.
        attention_dp_size: Attention data-parallel width for families that support DP attention.
        prefill_exec_mode: Prefill measurement mode; defaults to ``eager``.
        decode_exec_mode: Decode measurement mode; defaults to ``cuda_graph``.
        exec_mode: Deprecated shared-mode override. Cannot be combined with
            either phase mode; historical serialized records retain their original semantics.
        attn_dtype: PerfDB attention row ``attn_dtype`` (must match collected CSV; decode rows are typically
            ``"bfloat16"`` per collector ``precision_cases``).
        kv_cache_dtype: PerfDB ``kv_cache_dtype`` (``"bfloat16"`` vs ``"fp8"``), matching ``attention_*`` YAML
            ``precision_cases`` (e.g. ``fp8_kv_cache: true`` → ``"fp8"``).
        moe_distribution: DeepSeek decode routed-expert workload distribution. Ignored by
            families without MoE.
        prefill_latency_factor: Scale factor for prefill wall time, defaulting to 1.0.
        decode_latency_factor: Multiplier on decode wall ms (sum over decode forwards; default 1.0).
        chunked_prefill_size: Optional SGLang prefill token budget per scheduler
            request. ``None`` preserves the legacy monolithic static estimate
            and its serialized identity.
        max_prefill_tokens: Optional scheduler-wide token budget. When omitted,
            chunked prefill keeps its historical one-request-per-wave behavior.
        prefix_len: Prompt tokens restored from prefix cache. ``isl`` remains
            the total visible prompt length, so prefill computes
            ``isl - prefix_len`` new tokens.
        prefill_max_requests: Optional SGLang ``--prefill-max-requests``. When
            set, a wave cannot admit more requests than this even if the token
            budget still has room. ``None`` keeps the historical pack-by-budget
            schedule used by published Dashboard rows.
        mean_acceptance: Tokens a request accepts per decode step of a speculative
            worker, on average: from 1 to 6, the tokens a DeepSeek V4.1 step verifies.
            Required for that family and refused for every other.
    """

    isl: int
    osl: int
    batch_size: int = 1
    tp_size: int = 1
    pp_size: int = 1
    attention_dp_size: int = 1
    moe_tp_size: int | None = None
    moe_ep_size: int = 1
    exec_mode: str | None = None
    attn_dtype: str | None = None
    kv_cache_dtype: str | None = None
    moe_distribution: str | None = None
    prefill_latency_factor: float = 1.0
    decode_latency_factor: float = 1.0
    chunked_prefill_size: int | None = None
    max_prefill_tokens: int | None = None
    prefix_len: int = 0
    prefill_max_requests: int | None = None
    prefill_exec_mode: str | None = None
    decode_exec_mode: str | None = None
    mean_acceptance: float | None = None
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
        for name, value in (
            ("isl", self.isl),
            ("osl", self.osl),
            ("batch_size", self.batch_size),
            ("tp_size", self.tp_size),
            ("pp_size", self.pp_size),
            ("attention_dp_size", self.attention_dp_size),
        ):
            _require_positive_int(name, value)
        _require_positive_int("moe_ep_size", self.moe_ep_size)
        if self.moe_tp_size is not None:
            _require_positive_int("moe_tp_size", self.moe_tp_size)
        for name, value in (
            ("exec_mode", self.exec_mode),
            ("attn_dtype", self.attn_dtype),
            ("kv_cache_dtype", self.kv_cache_dtype),
            ("moe_distribution", self.moe_distribution),
        ):
            _require_optional_string(name, value)
        _require_positive_factor("prefill_latency_factor", self.prefill_latency_factor)
        _require_positive_factor("decode_latency_factor", self.decode_latency_factor)
        if self.chunked_prefill_size is not None:
            _require_positive_int("chunked_prefill_size", self.chunked_prefill_size)
        if self.max_prefill_tokens is not None:
            _require_positive_int("max_prefill_tokens", self.max_prefill_tokens)
            if self.chunked_prefill_size is None:
                raise ValueError(
                    "max_prefill_tokens requires chunked_prefill_size to be set."
                )
            if self.max_prefill_tokens < self.chunked_prefill_size:
                raise ValueError(
                    "max_prefill_tokens must be at least chunked_prefill_size."
                )
        if type(self.prefix_len) is not int or not 0 <= self.prefix_len < self.isl:
            raise ValueError(
                f"prefix_len ({self.prefix_len!r}) must be an integer in [0, isl)."
            )
        if self.prefill_max_requests is not None:
            _require_positive_int("prefill_max_requests", self.prefill_max_requests)
        if self.mean_acceptance is not None and (
            isinstance(self.mean_acceptance, bool)
            or not isinstance(self.mean_acceptance, (int, float))
            or not 1 <= self.mean_acceptance <= 6
        ):
            raise ValueError(
                f"mean_acceptance ({self.mean_acceptance!r}) must be a number in [1, 6]."
            )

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

    def resolved_layout(self) -> SglangParallelLayout:
        """Derive a transient layout without changing authored runtime fields."""
        return resolve_sglang_parallel_layout(
            attention_tp=self.tp_size,
            attention_dp_size=self.attention_dp_size,
            ep_size=self.moe_ep_size,
            moe_tp_override=self.moe_tp_size,
            pp_size=self.pp_size,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = runtime_to_dict(self, kind="static")
        serialize_phase_exec_modes(self, payload["payload"])
        if self.chunked_prefill_size is None:
            # Keep checked-in v1 releases and their canonical case IDs stable.
            del payload["payload"]["chunked_prefill_size"]
        if self.max_prefill_tokens is None:
            del payload["payload"]["max_prefill_tokens"]
        if self.prefix_len == 0:
            del payload["payload"]["prefix_len"]
        if self.prefill_max_requests is None:
            del payload["payload"]["prefill_max_requests"]
        if self.mean_acceptance is None:
            del payload["payload"]["mean_acceptance"]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StaticRuntimeConfig":
        payload = runtime_payload(
            data,
            kind="static",
            fields=_STATIC_RUNTIME_FIELDS,
            optional_fields=(
                "exec_mode",
                "prefill_exec_mode",
                "decode_exec_mode",
                "chunked_prefill_size",
                "max_prefill_tokens",
                "prefix_len",
                "prefill_max_requests",
                "mean_acceptance",
            ),
        )
        payload.setdefault("chunked_prefill_size", None)
        payload.setdefault("max_prefill_tokens", None)
        payload.setdefault("prefix_len", 0)
        payload.setdefault("prefill_max_requests", None)
        try:
            return cls(**read_phase_exec_mode_payload(payload))
        except (TypeError, ValueError) as exc:
            raise RuntimeValidationError(
                f"invalid static runtime payload: {exc}"
            ) from exc
