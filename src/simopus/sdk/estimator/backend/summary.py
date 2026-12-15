"""Structured outputs from static backend runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from simopus.sdk.estimator.backend.runtime_config import StaticRuntimeConfig
from simopus.sdk.contracts.runtime.execution import serialize_phase_exec_modes


def static_request_throughput(
    *, batch_size: int, pp_size: int, request_ms: float
) -> float:
    """Request rate, including prefill-only requests with no decode intervals."""
    return 0.0 if request_ms <= 0 else batch_size / request_ms * 1000.0 * pp_size


@dataclass(frozen=True, slots=True)
class StaticRunSummary:
    """TTFT, TPOT and decode throughput for one static evaluation.

    Static e2e/gen throughput excludes the first token (``decode_tokens=osl-1``).
    At OSL=1, TPOT and decode throughput stay zero for compatibility: no
    post-first-token interval exists. This is not a zero-latency request.
    Prefill-only mode uses its existing one-request throughput numerator.
    """

    runtime: StaticRuntimeConfig
    ttft_ms: float
    tpot_ms: float
    decode_tokens: int
    tokens_per_s: float
    tokens_per_s_per_gpu: float
    tokens_per_s_per_user: float
    mode: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize public metrics and runtime fields without compatibility state."""
        result = asdict(self)
        serialize_phase_exec_modes(self.runtime, result["runtime"])
        if self.runtime.mean_acceptance is None:
            # The summaries of the other families keep their fields.
            del result["runtime"]["mean_acceptance"]
        return result

    @staticmethod
    def from_latencies(
        *,
        runtime: StaticRuntimeConfig,
        prefill_ms: float,
        decode_forward_ms: float,
        mode: str,
        throughput_decode_tokens: int | None = None,
        decode_total_ms: float | None = None,
    ) -> StaticRunSummary:
        """Build summary from prefill and decode latencies.

        ``decode_forward_ms`` is wall-clock **milliseconds** for one decode forward when
        ``decode_total_ms`` is not used (constant TPOT model).

        If ``decode_total_ms`` is set and ``osl > 1``, decode wall time is
        ``decode_total_ms`` (sum of per-forward ms with growing KV) and ``tpot_ms`` is
        ``decode_total_ms / (osl - 1)``. Otherwise decode time is
        ``decode_forward_ms * max(osl - 1, 0)``.
        """
        _, osl = runtime.isl, runtime.osl
        decode_tokens = max(osl - 1, 0)
        ttft_ms = prefill_ms
        if decode_tokens <= 0:
            tpot_ms = 0.0
            decode_ms_total = 0.0
        elif decode_total_ms is not None:
            decode_ms_total = decode_total_ms
            tpot_ms = decode_total_ms / decode_tokens
        else:
            tpot_ms = decode_forward_ms
            decode_ms_total = decode_forward_ms * decode_tokens
        request_ms = ttft_ms + decode_ms_total
        global_bs = runtime.batch_size
        seq_s = static_request_throughput(
            batch_size=global_bs, pp_size=runtime.pp_size, request_ms=request_ms
        )
        tok_mult = (
            decode_tokens
            if throughput_decode_tokens is None
            else throughput_decode_tokens
        )
        tokens_per_s = seq_s * tok_mult
        num_gpus = runtime.resolved_layout().gpu_count
        tokens_per_s_per_gpu = tokens_per_s / num_gpus
        tokens_per_s_per_user = 0.0 if tpot_ms <= 0 else 1000.0 / tpot_ms
        return StaticRunSummary(
            runtime=runtime,
            ttft_ms=round(ttft_ms, 4),
            tpot_ms=round(tpot_ms, 4),
            decode_tokens=decode_tokens,
            tokens_per_s=round(tokens_per_s, 4),
            tokens_per_s_per_gpu=round(tokens_per_s_per_gpu, 4),
            tokens_per_s_per_user=round(tokens_per_s_per_user, 4),
            mode=mode,
        )
