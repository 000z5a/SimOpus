"""SGLang-ROCm backend: static prefill / decode / end-to-end summaries."""

from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass, replace
from typing import Literal

from simopus.schema import RuntimeValidationError
from simopus.sdk.estimator.backend.base import BaseBackend
from simopus.sdk.estimator.backend.runtime_config import StaticRuntimeConfig
from simopus.sdk.estimator.backend.static_estimate import (
    SUPPORTED_STATIC_MODELS,
    arch_name,
    estimate_decode_sequence_ms,
    estimate_extend_forward_ms,
    estimate_prefill_ms,
)
from simopus.sdk.estimator.backend.summary import StaticRunSummary
from simopus.sdk.estimator.backend.memory_advisory import MemoryAdvisory
from simopus.sdk.estimator.disagg import (
    DisaggRuntimeConfig,
    DisaggStaticRunSummary,
    DisaggTransientRuntimeConfig,
    DisaggTransientTTFTSummary,
    build_disagg_static_summary,
    build_disagg_transient_ttft_summary,
)
from simopus.sdk.estimator.disagg.kv_transfer import estimate_disagg_kv_transfer
from simopus.sdk.estimator.disagg.ttft import estimate_fitted_pd_ttft
from simopus.sdk.estimator.models.umd.context_range import context_range_warning_scope
from simopus.sdk.estimator.operations.fallback_summary import summarize_query_fallbacks
from simopus.sdk.estimator.models.base import BaseModel
from simopus.sdk.estimator.models.estimator_calibration import (
    resolve_batch_decode_factor,
    resolve_decode_serving_factor,
    resolve_isl_batch_prefill_factor,
    resolve_isl_prefill_factor,
    resolve_serving_shape_latency_factors,
)

StaticMode = Literal["static_prefill", "static_decode", "static_e2e"]

logger = logging.getLogger(__name__)


def _runtime_calibration_key(
    runtime: StaticRuntimeConfig, *, phase: Literal["prefill", "decode"] = "decode"
) -> str:
    exec_mode = (
        runtime.resolved_prefill_exec_mode
        if phase == "prefill"
        else runtime.resolved_decode_exec_mode
    ) or "cuda_graph"
    return (
        f"tp={runtime.tp_size},ep={runtime.moe_ep_size},pp={runtime.pp_size},"
        f"exec_mode={exec_mode}"
    )


def _effective_latency_factors(
    model: BaseModel, runtime: StaticRuntimeConfig
) -> tuple[float, float]:
    geometry = getattr(getattr(model, "desc", None), "geometry", None)
    if not isinstance(geometry, dict):
        return runtime.prefill_latency_factor, runtime.decode_latency_factor
    prefill_key = _runtime_calibration_key(runtime, phase="prefill")
    decode_key = _runtime_calibration_key(runtime, phase="decode")
    shape_prefill, _ = resolve_serving_shape_latency_factors(
        geometry,
        runtime_calibration_key=prefill_key,
        isl=runtime.isl,
        osl=runtime.osl,
        batch_size=runtime.batch_size,
    )
    _, shape_decode = resolve_serving_shape_latency_factors(
        geometry,
        runtime_calibration_key=decode_key,
        isl=runtime.isl,
        osl=runtime.osl,
        batch_size=runtime.batch_size,
    )
    decode_serving = resolve_decode_serving_factor(
        geometry, runtime_calibration_key=decode_key
    )
    batch_decode = resolve_batch_decode_factor(
        geometry,
        runtime_calibration_key=decode_key,
        batch_size=runtime.batch_size,
    )
    isl_batch_prefill = resolve_isl_batch_prefill_factor(
        geometry,
        runtime_calibration_key=prefill_key,
        isl=runtime.isl,
        batch_size=runtime.batch_size,
    )
    isl_prefill = resolve_isl_prefill_factor(
        geometry, runtime_calibration_key=prefill_key, isl=runtime.isl
    )
    return (
        runtime.prefill_latency_factor
        * shape_prefill
        * isl_batch_prefill
        * isl_prefill,
        runtime.decode_latency_factor * shape_decode * decode_serving * batch_decode,
    )


def static_prefill_schedule(runtime: StaticRuntimeConfig) -> tuple[int, float]:
    """Return ``(chunk_batch, median_completion_waves)`` for static TTFT.

    The model is deterministic and coefficient-free: equal-length requests are
    admitted FIFO under SGLang's token budget, and Dashboard TTFT is the median
    request completion time. Legacy runtimes keep one monolithic wave.
    """
    chunk_size = runtime.chunked_prefill_size
    if chunk_size is None:
        return runtime.batch_size, 1.0
    token_budget = runtime.max_prefill_tokens or chunk_size
    extend_len = runtime.isl - runtime.prefix_len
    if chunk_size < extend_len:
        chunks_per_request = math.ceil(extend_len / chunk_size)
        chunk_batch = min(runtime.batch_size, max(1, token_budget // chunk_size))
        if runtime.prefill_max_requests is not None:
            chunk_batch = min(chunk_batch, runtime.prefill_max_requests)
        if runtime.batch_size % 2:
            median_ranks = ((runtime.batch_size + 1) // 2,)
        else:
            median_ranks = (
                runtime.batch_size // 2,
                runtime.batch_size // 2 + 1,
            )
        waves = tuple(
            chunks_per_request * math.ceil(rank / chunk_batch) for rank in median_ranks
        )
        return chunk_batch, sum(waves) / len(waves)
    chunk_batch = min(runtime.batch_size, max(1, token_budget // extend_len))
    if runtime.prefill_max_requests is not None:
        chunk_batch = min(chunk_batch, runtime.prefill_max_requests)
    if runtime.batch_size <= chunk_batch:
        return runtime.batch_size, 1.0
    if runtime.batch_size % 2:
        median_ranks = ((runtime.batch_size + 1) // 2,)
    else:
        median_ranks = (
            runtime.batch_size // 2,
            runtime.batch_size // 2 + 1,
        )
    waves = tuple(math.ceil(rank / chunk_batch) for rank in median_ranks)
    return chunk_batch, sum(waves) / len(waves)


@dataclass(frozen=True, slots=True)
class StaticPrefillTiming:
    """Request-level timing derived from one FCFS chunked-prefill drain."""

    median_ttft_ms: float
    drain_ms: float

    @property
    def median_decode_stall_ms(self) -> float:
        return max(0.0, self.drain_ms - self.median_ttft_ms)


def _estimate_prefill_batch_ms(
    model: BaseModel,
    runtime: StaticRuntimeConfig,
    *,
    batch_size: int,
    extend_len: int | None = None,
    prefix_len: int | None = None,
) -> float:
    batch_runtime = replace(runtime, batch_size=batch_size)
    prefill_factor, _ = _effective_latency_factors(model, batch_runtime)
    extend = runtime.isl - runtime.prefix_len if extend_len is None else extend_len
    prefix = runtime.prefix_len if prefix_len is None else prefix_len
    common = {
        "model": model,
        "batch_size": batch_size,
        "tp_size": runtime.tp_size,
        "pp_size": runtime.pp_size,
        "moe_tp_size": runtime.moe_tp_size,
        "moe_ep_size": runtime.moe_ep_size,
        "attention_dp_size": runtime.attention_dp_size,
        "exec_mode": runtime.resolved_prefill_exec_mode,
        "strict_exec_mode": not runtime._legacy_execution and runtime.exec_mode is None,
        "attn_dtype": runtime.attn_dtype,
        "kv_cache_dtype": runtime.kv_cache_dtype,
        "moe_distribution": runtime.moe_distribution,
    }
    if prefix == 0 and extend == runtime.isl:
        wall_ms = estimate_prefill_ms(isl=extend, **common)
    else:
        wall_ms = estimate_extend_forward_ms(
            extend_len=extend,
            prefix_len=prefix,
            **common,
        )
    return wall_ms * prefill_factor


def estimate_static_prefill_timing_ms(
    model: BaseModel, runtime: StaticRuntimeConfig
) -> StaticPrefillTiming:
    """Predict median completion and full FCFS prefill-drain wall time."""
    chunk_batch, median_waves = static_prefill_schedule(runtime)
    extend_len = runtime.isl - runtime.prefix_len
    chunk_size = runtime.chunked_prefill_size
    if chunk_size is not None and chunk_size < extend_len:
        if chunk_batch == 1:
            request_wall = 0.0
            processed = 0
            while processed < extend_len:
                chunk_extend = min(chunk_size, extend_len - processed)
                request_wall += _estimate_prefill_batch_ms(
                    model,
                    runtime,
                    batch_size=1,
                    extend_len=chunk_extend,
                    prefix_len=runtime.prefix_len + processed,
                )
                processed += chunk_extend
            median_rank = (runtime.batch_size + 1) / 2
            return StaticPrefillTiming(
                median_ttft_ms=request_wall * median_rank,
                drain_ms=request_wall * runtime.batch_size,
            )
        completed: list[float] = []
        drain_ms = 0.0
        remaining_requests = runtime.batch_size
        while remaining_requests > 0:
            group_size = min(chunk_batch, remaining_requests)
            processed = 0
            while processed < extend_len:
                chunk_extend = min(chunk_size, extend_len - processed)
                drain_ms += _estimate_prefill_batch_ms(
                    model,
                    runtime,
                    batch_size=group_size,
                    extend_len=chunk_extend,
                    prefix_len=runtime.prefix_len + processed,
                )
                processed += chunk_extend
            completed.extend([drain_ms] * group_size)
            remaining_requests -= group_size
        return StaticPrefillTiming(
            median_ttft_ms=statistics.median(completed),
            drain_ms=drain_ms,
        )
    chunk_wall = _estimate_prefill_batch_ms(model, runtime, batch_size=chunk_batch)
    median_ttft = chunk_wall * median_waves
    if runtime.chunked_prefill_size is None or runtime.batch_size <= chunk_batch:
        return StaticPrefillTiming(
            median_ttft_ms=median_ttft,
            drain_ms=median_ttft,
        )

    full_waves, remainder = divmod(runtime.batch_size, chunk_batch)
    drain_ms = full_waves * chunk_wall
    if remainder:
        drain_ms += _estimate_prefill_batch_ms(model, runtime, batch_size=remainder)
    return StaticPrefillTiming(
        median_ttft_ms=median_ttft,
        drain_ms=drain_ms,
    )


def _log_static_run(
    arch_name: str,
    mode: StaticMode,
    runtime: StaticRuntimeConfig,
    summary: StaticRunSummary,
    *,
    prefill_ms: float,
    decode_forward_ms: float,
) -> None:
    """One INFO line per static predict (end-to-end metrics for dashboards / debug)."""
    logger.info(
        "predict static_run: arch=%s mode=%s batch=%s isl=%s osl=%s tp=%s pp=%s "
        "prefill_exec_mode=%s decode_exec_mode=%s attn_dtype=%s kv_cache_dtype=%s "
        "prefill_latency_factor=%.4f decode_latency_factor=%.4f "
        "prefill_ms=%.4f decode_forward_ms=%.4f -> ttft_ms=%s tpot_ms=%s decode_tokens=%s "
        "tokens_per_s=%s tokens_per_s_per_gpu=%s tokens_per_s_per_user=%s",
        arch_name,
        mode,
        runtime.batch_size,
        runtime.isl,
        runtime.osl,
        runtime.tp_size,
        runtime.pp_size,
        runtime.resolved_prefill_exec_mode,
        runtime.resolved_decode_exec_mode,
        runtime.attn_dtype,
        runtime.kv_cache_dtype,
        runtime.prefill_latency_factor,
        runtime.decode_latency_factor,
        prefill_ms,
        decode_forward_ms,
        summary.ttft_ms,
        summary.tpot_ms,
        summary.decode_tokens,
        summary.tokens_per_s,
        summary.tokens_per_s_per_gpu,
        summary.tokens_per_s_per_user,
    )

    if runtime.osl == 1:
        logger.info(
            "OSL=1: there is no decode interval after the first token. "
            "TPOT=0 and per-user decode interactivity=0 are compatibility values, "
            "not zero request latency. Static e2e/gen throughput counts OSL-1 "
            "decode tokens; static_prefill retains its request-throughput convention."
        )


class SglangRocmBackend(BaseBackend):
    """Maps static models + runtime configs to latency metrics."""

    name = "sglang_rocm"

    def __init__(self, database):
        super().__init__(database)
        self._memory_advisory = MemoryAdvisory()

    def run_static(
        self,
        model: BaseModel,
        *,
        mode: StaticMode,
        runtime: StaticRuntimeConfig,
    ) -> StaticRunSummary:
        self._memory_advisory.check(
            model,
            runtime,
            tokens_per_request=runtime.isl
            + (max(runtime.osl - 1, 0) if mode != "static_prefill" else 0),
            batch_size=static_prefill_schedule(runtime)[0]
            if mode == "static_prefill"
            else None,
        )
        with (
            summarize_query_fallbacks(),
            context_range_warning_scope(
                (getattr(model, "desc", None), runtime.isl + runtime.osl)
            ),
        ):
            return self._run_static(model, mode=mode, runtime=runtime)

    def _run_static(
        self,
        model: BaseModel,
        *,
        mode: StaticMode,
        runtime: StaticRuntimeConfig,
    ) -> StaticRunSummary:
        if not isinstance(model, SUPPORTED_STATIC_MODELS):
            raise TypeError(
                f"SglangRocmBackend expects a UMDStaticModel, got {type(model).__name__}"
            )
        if (runtime.mean_acceptance is None) != (model.native_segment_assets is None):
            raise RuntimeValidationError(
                "mean_acceptance is the accepted length of a model built with "
                "native_segment_assets (DeepSeek V4.1): required for it, refused for "
                "every other model"
            )
        moe_tp_size = runtime.moe_tp_size
        _, decode_factor = _effective_latency_factors(model, runtime)
        if mode == "static_prefill":
            prefill = estimate_static_prefill_timing_ms(model, runtime).median_ttft_ms
            summary = StaticRunSummary.from_latencies(
                runtime=runtime,
                prefill_ms=prefill,
                decode_forward_ms=0.0,
                mode=mode,
                throughput_decode_tokens=1,
            )
            _log_static_run(
                arch_name(model),
                mode,
                runtime,
                summary,
                prefill_ms=prefill,
                decode_forward_ms=0.0,
            )
            return summary
        if mode == "static_decode":
            decode_total = (
                estimate_decode_sequence_ms(
                    model,
                    batch_size=runtime.batch_size,
                    isl=runtime.isl,
                    osl=runtime.osl,
                    tp_size=runtime.tp_size,
                    pp_size=runtime.pp_size,
                    moe_tp_size=moe_tp_size,
                    moe_ep_size=runtime.moe_ep_size,
                    attention_dp_size=runtime.attention_dp_size,
                    exec_mode=runtime.resolved_decode_exec_mode,
                    strict_exec_mode=not runtime._legacy_execution
                    and runtime.exec_mode is None,
                    attn_dtype=runtime.attn_dtype,
                    kv_cache_dtype=runtime.kv_cache_dtype,
                    moe_distribution=runtime.moe_distribution,
                    mean_acceptance=runtime.mean_acceptance,
                )
                * decode_factor
            )
            dt = max(runtime.osl - 1, 0)
            mean_decode_forward_ms = 0.0 if dt == 0 else decode_total / dt
            summary = StaticRunSummary.from_latencies(
                runtime=runtime,
                prefill_ms=0.0,
                decode_forward_ms=mean_decode_forward_ms,
                mode=mode,
                decode_total_ms=decode_total if dt > 0 else None,
            )
            _log_static_run(
                arch_name(model),
                mode,
                runtime,
                summary,
                prefill_ms=0.0,
                decode_forward_ms=mean_decode_forward_ms,
            )
            return summary
        if mode == "static_e2e":
            prefill_timing = estimate_static_prefill_timing_ms(model, runtime)
            prefill = prefill_timing.median_ttft_ms
            decode_total = (
                estimate_decode_sequence_ms(
                    model,
                    batch_size=runtime.batch_size,
                    isl=runtime.isl,
                    osl=runtime.osl,
                    tp_size=runtime.tp_size,
                    pp_size=runtime.pp_size,
                    moe_tp_size=moe_tp_size,
                    moe_ep_size=runtime.moe_ep_size,
                    attention_dp_size=runtime.attention_dp_size,
                    exec_mode=runtime.resolved_decode_exec_mode,
                    strict_exec_mode=not runtime._legacy_execution
                    and runtime.exec_mode is None,
                    attn_dtype=runtime.attn_dtype,
                    kv_cache_dtype=runtime.kv_cache_dtype,
                    moe_distribution=runtime.moe_distribution,
                    mean_acceptance=runtime.mean_acceptance,
                )
                * decode_factor
            )
            decode_total += prefill_timing.median_decode_stall_ms
            dt = max(runtime.osl - 1, 0)
            mean_decode_forward_ms = 0.0 if dt == 0 else decode_total / dt
            summary = StaticRunSummary.from_latencies(
                runtime=runtime,
                prefill_ms=prefill,
                decode_forward_ms=mean_decode_forward_ms,
                mode=mode,
                decode_total_ms=decode_total if dt > 0 else None,
            )
            _log_static_run(
                arch_name(model),
                mode,
                runtime,
                summary,
                prefill_ms=prefill,
                decode_forward_ms=mean_decode_forward_ms,
            )
            return summary
        raise ValueError(f"Unknown static mode: {mode!r}")

    def run_static_disagg(
        self,
        prefill_model: BaseModel,
        decode_model: BaseModel,
        *,
        runtime: DisaggRuntimeConfig,
    ) -> DisaggStaticRunSummary:
        """Estimate both PD pools, warning once per selected model configuration."""
        return self._run_disagg(
            prefill_model, decode_model, runtime=runtime, fit_ttft=True
        )

    def _run_disagg(
        self,
        prefill_model: BaseModel,
        decode_model: BaseModel,
        *,
        runtime: DisaggRuntimeConfig,
        fit_ttft: bool,
    ) -> DisaggStaticRunSummary:
        for pool, model, tokens in (
            ("prefill", prefill_model, runtime.isl),
            ("decode", decode_model, runtime.isl + max(runtime.osl - 1, 0)),
        ):
            self._memory_advisory.check(
                model, runtime, tokens_per_request=tokens, pool=pool
            )
        tokens = runtime.isl + runtime.osl
        with (
            summarize_query_fallbacks(),
            context_range_warning_scope(
                (getattr(prefill_model, "desc", None), tokens),
                (getattr(decode_model, "desc", None), tokens),
            ),
        ):
            return self._run_static_disagg(
                prefill_model, decode_model, runtime=runtime, fit_ttft=fit_ttft
            )

    def _run_static_disagg(
        self,
        prefill_model: BaseModel,
        decode_model: BaseModel,
        *,
        runtime: DisaggRuntimeConfig,
        fit_ttft: bool = True,
    ) -> DisaggStaticRunSummary:
        """
        Static disaggregated prediction: prefill and decode on separate worker shapes, then rate match.

        Supports UMD-driven models (:class:`UMDStaticModel`) of any registered family.
        """
        if not isinstance(prefill_model, SUPPORTED_STATIC_MODELS):
            raise TypeError(
                f"prefill_model unsupported: {type(prefill_model).__name__}"
            )
        if not isinstance(decode_model, SUPPORTED_STATIC_MODELS):
            raise TypeError(f"decode_model unsupported: {type(decode_model).__name__}")

        prefill_wall = (
            estimate_prefill_ms(
                prefill_model,
                batch_size=runtime.prefill_batch_size,
                isl=runtime.isl,
                tp_size=runtime.prefill_tp_size,
                pp_size=runtime.prefill_pp_size,
                moe_tp_size=runtime.resolved_prefill_moe_tp_size(),
                moe_ep_size=runtime.prefill_moe_ep_size,
                attention_dp_size=runtime.prefill_attention_dp_size,
                exec_mode=runtime.resolved_prefill_exec_mode,
                strict_exec_mode=not runtime._legacy_execution
                and runtime.exec_mode is None,
                attn_dtype=runtime.attn_dtype,
                kv_cache_dtype=runtime.kv_cache_dtype,
                moe_distribution=runtime.moe_distribution,
            )
            * runtime.prefill_latency_factor
        )
        decode_total = (
            estimate_decode_sequence_ms(
                decode_model,
                batch_size=runtime.decode_batch_size,
                isl=runtime.isl,
                osl=runtime.osl,
                tp_size=runtime.decode_tp_size,
                pp_size=runtime.decode_pp_size,
                moe_tp_size=runtime.resolved_decode_moe_tp_size(),
                moe_ep_size=runtime.decode_moe_ep_size,
                attention_dp_size=runtime.decode_attention_dp_size,
                exec_mode=runtime.resolved_decode_exec_mode,
                strict_exec_mode=not runtime._legacy_execution
                and runtime.exec_mode is None,
                attn_dtype=runtime.attn_dtype,
                kv_cache_dtype=runtime.kv_cache_dtype,
                moe_distribution=runtime.moe_distribution,
            )
            * runtime.decode_latency_factor
        )

        kv_transfer_ms, kv_transfer_bytes = estimate_disagg_kv_transfer(
            prefill_model,
            runtime=runtime,
            database=self.database,
        )

        # Marginal prefill service (ms/request) at the chunked-prefill saturated throughput,
        # used by the framework-kappa TTFT queue slope (kappa * marginal). Only computed when
        # kappa is active; a model/config physical quantity so the slope auto-recomputes.
        prefill_marginal_ms = 0.0
        # Serving parameters belong to the exact model/platform/framework release.
        # Different models in the two pools do not describe one fitted serving model.
        fit = (
            self.database.pd_ttft_fit(prefill_model.desc.model)
            if fit_ttft and prefill_model.desc.model == decode_model.desc.model
            else None
        )
        if fit is None and runtime.disagg_ttft_prefill_queue_kappa > 0.0:
            chunk_seqs = max(1, runtime.chunked_prefill_size // max(1, runtime.isl))
            chunk_wall = (
                estimate_prefill_ms(
                    prefill_model,
                    batch_size=chunk_seqs,
                    isl=runtime.isl,
                    tp_size=runtime.prefill_tp_size,
                    pp_size=runtime.prefill_pp_size,
                    moe_tp_size=runtime.resolved_prefill_moe_tp_size(),
                    moe_ep_size=runtime.prefill_moe_ep_size,
                    attention_dp_size=runtime.prefill_attention_dp_size,
                    exec_mode=runtime.resolved_prefill_exec_mode,
                    strict_exec_mode=not runtime._legacy_execution
                    and runtime.exec_mode is None,
                    attn_dtype=runtime.attn_dtype,
                    kv_cache_dtype=runtime.kv_cache_dtype,
                    moe_distribution=runtime.moe_distribution,
                )
                * runtime.prefill_latency_factor
            )
            prefill_marginal_ms = chunk_wall / chunk_seqs  # = ISL / T_pref

        summary = build_disagg_static_summary(
            runtime=runtime,
            prefill_wall_ms=prefill_wall,
            decode_total_ms=decode_total,
            kv_transfer_ms=kv_transfer_ms,
            kv_transfer_bytes=kv_transfer_bytes,
            prefill_marginal_ms=prefill_marginal_ms,
        )
        if fit is not None:
            ttft, details = estimate_fitted_pd_ttft(
                prefill_model, self.database, runtime, fit
            )
            summary = replace(
                summary,
                ttft_merged_ms=round(ttft, 4),
                request_latency_ms=round(ttft + decode_total, 4),
                ttft_fit=details,
            )
        logger.info(
            "predict static_disagg: arch_prefill=%s arch_decode=%s isl=%s osl=%s "
            "prefill(tp=%s ep=%s pp=%s bs=%s workers=%s) "
            "decode(tp=%s ep=%s pp=%s bs=%s workers=%s) "
            "prefill_compute_ms=%.4f kv_transfer_ms=%.4f kv_bytes=%s "
            "ttft_raw_ms=%.4f ttft_merged_ms=%.4f tpot_ms=%.4f decode_total_ms=%.4f "
            "seq_per_s=%.4f tokens_per_s_per_gpu=%.4f num_total_gpus=%s",
            arch_name(prefill_model),
            arch_name(decode_model),
            runtime.isl,
            runtime.osl,
            runtime.prefill_tp_size,
            runtime.prefill_moe_ep_size,
            runtime.prefill_pp_size,
            runtime.prefill_batch_size,
            runtime.prefill_num_workers,
            runtime.decode_tp_size,
            runtime.decode_moe_ep_size,
            runtime.decode_pp_size,
            runtime.decode_batch_size,
            runtime.decode_num_workers,
            summary.prefill_compute_ms,
            summary.kv_transfer_ms,
            summary.kv_transfer_bytes,
            summary.ttft_raw_ms,
            summary.ttft_merged_ms,
            summary.tpot_ms,
            summary.decode_total_ms,
            summary.seq_per_s,
            summary.tokens_per_s_per_gpu,
            summary.num_total_gpus,
        )
        if runtime.osl == 1:
            logger.info(
                "OSL=1: there is no decode interval after the first token; "
                "TPOT=0 and per-user decode interactivity=0 are compatibility "
                "values. PD throughput counts all OSL output tokens, but rate-matched "
                "capacity with zero decode duration is not applicable."
            )
        return summary

    def run_transient_disagg_ttft(
        self,
        prefill_model: BaseModel,
        decode_model: BaseModel,
        *,
        runtime: DisaggRuntimeConfig,
        transient: DisaggTransientRuntimeConfig,
    ) -> DisaggTransientTTFTSummary:
        """Predict an explicit median-request TTFT timeline without changing static throughput."""
        static = self._run_disagg(
            prefill_model,
            decode_model,
            runtime=runtime,
            fit_ttft=False,
        )
        return build_disagg_transient_ttft_summary(
            concurrency=runtime.decode_batch_size,
            isl=runtime.isl,
            prefill_num_workers=runtime.prefill_num_workers,
            prefill_compute_ms=static.prefill_compute_ms,
            kv_transfer_ms=static.kv_transfer_ms,
            config=transient,
        )
