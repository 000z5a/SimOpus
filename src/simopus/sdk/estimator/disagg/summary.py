"""Match prefill and decode rates for a disaggregated deployment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from simopus.sdk.contracts.runtime.parallelism import resolve_sglang_parallel_layout
from simopus.sdk.estimator.disagg.runtime_config import DisaggRuntimeConfig
from simopus.sdk.contracts.runtime.execution import serialize_phase_exec_modes


def worker_gpus_per_pool(
    *,
    tp_size: int,
    pp_size: int,
    moe_tp_size: int | None,
    moe_ep_size: int,
    attention_dp_size: int = 1,
) -> int:
    """GPUs per worker replica (SGLang ``world_size`` on one PD pool)."""
    return resolve_sglang_parallel_layout(
        attention_tp=tp_size,
        attention_dp_size=attention_dp_size,
        ep_size=moe_ep_size,
        moe_tp_override=moe_tp_size,
        pp_size=pp_size,
    ).gpu_count


def worker_seq_per_s_prefill(
    *, batch_size: int, pp_size: int, prefill_wall_ms: float
) -> float:
    """
    Requests/s for a **prefill-only** worker from wall prefill time (matches ``static_prefill`` path).

    Uses the same core formula as :meth:`StaticRunSummary.from_latencies` when decode time is zero:
    ``seq/s = batch / request_ms * 1000 * pp``.
    """
    if prefill_wall_ms <= 0:
        return 0.0
    return batch_size / prefill_wall_ms * 1000.0 * pp_size


def worker_seq_per_s_decode(
    *, batch_size: int, pp_size: int, decode_total_ms: float
) -> float:
    """
    Requests/s for a **decode-only** worker from full decode-sequence wall (matches ``static_decode`` path).

    Same as ``static_decode`` with ``prefill_ms=0`` and ``decode_total_ms`` set: ``request_ms = decode_total``.
    """
    if decode_total_ms <= 0:
        return 0.0
    return batch_size / decode_total_ms * 1000.0 * pp_size


def rate_matched_seq_per_s(
    *,
    prefill_seq_per_s_worker: float,
    decode_seq_per_s_worker: float,
    prefill_num_workers: int,
    decode_num_workers: int,
    prefill_degradation: float,
    decode_degradation: float,
) -> float:
    """
    The slower worker pool sets the steady-state request rate.

    ``seq/s = min(prefill_seq * Wp * α, decode_seq * Wd * β)``.
    """
    p = prefill_seq_per_s_worker * prefill_num_workers * prefill_degradation
    d = decode_seq_per_s_worker * decode_num_workers * decode_degradation
    return min(p, d)


@dataclass(frozen=True, slots=True)
class DisaggStaticRunSummary:
    """
    Static disagg result: per-role latencies plus rate-matched system throughput.

    ``tokens/s/user`` uses decode-side TPOT (``1000 / tpot`` when ``tpot > 0``).
    ``kv_transfer_ms`` is included in ``ttft_raw_ms`` and prefill worker ``seq/s`` when enabled.
    """

    runtime: DisaggRuntimeConfig
    mode: str
    prefill_compute_ms: float
    kv_transfer_ms: float
    kv_transfer_bytes: int
    ttft_raw_ms: float
    ttft_merged_ms: float
    tpot_ms: float
    decode_total_ms: float
    decode_tokens: int
    request_latency_ms: float
    prefill_seq_per_s_worker: float
    decode_seq_per_s_worker: float
    seq_per_s: float
    tokens_per_s: float
    tokens_per_s_per_gpu: float
    tokens_per_s_per_user: float
    num_total_gpus: int
    prefill_gpus_per_worker: int
    decode_gpus_per_worker: int
    ttft_fit: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize public metrics and runtime fields without compatibility state."""
        result = asdict(self)
        serialize_phase_exec_modes(self.runtime, result["runtime"])
        if self.ttft_fit is None:
            result.pop("ttft_fit")
        return result


def build_disagg_static_summary(
    *,
    runtime: DisaggRuntimeConfig,
    prefill_wall_ms: float,
    decode_total_ms: float,
    kv_transfer_ms: float = 0.0,
    kv_transfer_bytes: int = 0,
    prefill_marginal_ms: float = 0.0,
) -> DisaggStaticRunSummary:
    """
    Build a disagg summary from **already scaled** prefill and decode wall times (ms).

    ``prefill_wall_ms`` should include ``prefill_latency_factor`` (prefill compute only).
    ``kv_transfer_ms`` is added to TTFT and prefill worker cycle when PD KV is modeled.
    ``decode_total_ms`` should include ``decode_latency_factor``.
    """
    if prefill_wall_ms < 0 or decode_total_ms < 0 or kv_transfer_ms < 0:
        raise ValueError(
            "prefill_wall_ms, decode_total_ms, and kv_transfer_ms must be non-negative."
        )

    decode_tokens = max(runtime.osl - 1, 0)
    tpot_ms = 0.0 if decode_tokens <= 0 else decode_total_ms / decode_tokens

    prefill_compute_ms = float(prefill_wall_ms)
    kv_ms = float(kv_transfer_ms)
    prefill_cycle_ms = prefill_compute_ms + kv_ms
    ttft_raw = prefill_cycle_ms
    # Base TTFT (single-request prefill cycle scaled by the merge/overhead factor) plus a
    # concurrency-dependent prefill-queue term. Concurrency = decode_batch_size (steady
    # in-flight requests); request-level parallelism = prefill_num_workers (instances, not tp).
    # Slope: kappa * marginal_prefill_ms (framework kappa reused cross-model, marginal is a
    # model/config physical quantity) when kappa > 0; else the direct ms slope.
    ttft_merged = ttft_raw * runtime.disagg_ttft_merge_factor
    queue_slope_ms = runtime.disagg_ttft_prefill_queue_ms
    if runtime.disagg_ttft_prefill_queue_kappa > 0.0 and prefill_marginal_ms > 0.0:
        queue_slope_ms = runtime.disagg_ttft_prefill_queue_kappa * prefill_marginal_ms
    if queue_slope_ms > 0.0:
        per_instance_conc = runtime.decode_batch_size / max(
            1, runtime.prefill_num_workers
        )
        ttft_merged += queue_slope_ms * max(0.0, per_instance_conc - 1.0)
    request_latency_ms = ttft_merged + tpot_ms * decode_tokens

    p_seq = worker_seq_per_s_prefill(
        batch_size=runtime.prefill_batch_size,
        pp_size=runtime.prefill_pp_size,
        prefill_wall_ms=prefill_cycle_ms,
    )
    d_seq = worker_seq_per_s_decode(
        batch_size=runtime.decode_batch_size,
        pp_size=runtime.decode_pp_size,
        decode_total_ms=decode_total_ms,
    )

    seq_s = rate_matched_seq_per_s(
        prefill_seq_per_s_worker=p_seq,
        decode_seq_per_s_worker=d_seq,
        prefill_num_workers=runtime.prefill_num_workers,
        decode_num_workers=runtime.decode_num_workers,
        prefill_degradation=runtime.rate_matching_prefill_degradation,
        decode_degradation=runtime.rate_matching_decode_degradation,
    )

    g_prefill = runtime.resolved_prefill_layout().gpu_count
    g_decode = runtime.resolved_decode_layout().gpu_count
    num_total = (
        g_prefill * runtime.prefill_num_workers + g_decode * runtime.decode_num_workers
    )

    tokens_s = seq_s * runtime.osl
    tokens_s_gpu = 0.0 if num_total <= 0 else tokens_s / num_total
    tokens_s_user = 0.0 if tpot_ms <= 0 else 1000.0 / tpot_ms

    return DisaggStaticRunSummary(
        runtime=runtime,
        mode="static_disagg",
        prefill_compute_ms=round(prefill_compute_ms, 4),
        kv_transfer_ms=round(kv_ms, 4),
        kv_transfer_bytes=int(kv_transfer_bytes),
        ttft_raw_ms=round(ttft_raw, 4),
        ttft_merged_ms=round(ttft_merged, 4),
        tpot_ms=round(tpot_ms, 4),
        decode_total_ms=round(decode_total_ms, 4),
        decode_tokens=decode_tokens,
        request_latency_ms=round(request_latency_ms, 4),
        prefill_seq_per_s_worker=round(p_seq, 4),
        decode_seq_per_s_worker=round(d_seq, 4),
        seq_per_s=round(seq_s, 4),
        tokens_per_s=round(tokens_s, 4),
        tokens_per_s_per_gpu=round(tokens_s_gpu, 4),
        tokens_per_s_per_user=round(tokens_s_user, 4),
        num_total_gpus=num_total,
        prefill_gpus_per_worker=g_prefill,
        decode_gpus_per_worker=g_decode,
    )
