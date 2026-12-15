"""Transient TTFT composition for disaggregated serving."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DisaggTransientRuntimeConfig:
    """Framework-level transient timing parameters, separate from model-forward latency."""

    admission_threshold_tokens: int = 0
    admission_base_ms: float = 0.0
    admission_log2_slope_ms: float = 0.0
    router_ms: float = 0.0
    first_token_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.admission_threshold_tokens < 0:
            raise ValueError("admission_threshold_tokens must be non-negative")
        for name, value in (
            ("admission_base_ms", self.admission_base_ms),
            ("admission_log2_slope_ms", self.admission_log2_slope_ms),
            ("router_ms", self.router_ms),
            ("first_token_ms", self.first_token_ms),
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class DisaggTransientEvent:
    name: str
    timestamp_ms: float


@dataclass(frozen=True, slots=True)
class DisaggTransientTTFTSummary:
    """Median-request TTFT decomposition for one closed-concurrency workload."""

    concurrency: int
    prompt_tokens_per_worker: int
    router_ms: float
    prefill_compute_ms: float
    kv_transfer_ms: float
    service_ms: float
    admission_floor_ms: float
    queue_ms: float
    first_token_ms: float
    ttft_ms: float
    events: tuple[DisaggTransientEvent, ...]


def _admission_floor_ms(
    *,
    prompt_tokens_per_worker: int,
    config: DisaggTransientRuntimeConfig,
) -> float:
    threshold = config.admission_threshold_tokens
    if threshold <= 0 or prompt_tokens_per_worker < threshold:
        return 0.0
    waves = prompt_tokens_per_worker / threshold
    return config.admission_base_ms + config.admission_log2_slope_ms * math.log2(waves)


def build_disagg_transient_ttft_summary(
    *,
    concurrency: int,
    isl: int,
    prefill_num_workers: int,
    prefill_compute_ms: float,
    kv_transfer_ms: float,
    config: DisaggTransientRuntimeConfig,
) -> DisaggTransientTTFTSummary:
    """Compose an explicit arrival→prefill→KV→admission→first-token timeline."""
    if concurrency <= 0 or isl <= 0 or prefill_num_workers <= 0:
        raise ValueError("concurrency, isl, and prefill_num_workers must be positive")
    if prefill_compute_ms < 0 or kv_transfer_ms < 0:
        raise ValueError("prefill_compute_ms and kv_transfer_ms must be non-negative")

    requests_per_worker = math.ceil(concurrency / prefill_num_workers)
    prompt_tokens_per_worker = requests_per_worker * isl
    service_ms = prefill_compute_ms + kv_transfer_ms
    admission_floor_ms = _admission_floor_ms(
        prompt_tokens_per_worker=prompt_tokens_per_worker,
        config=config,
    )
    queue_ms = max(0.0, admission_floor_ms - service_ms)

    router_done_ms = config.router_ms
    prefill_done_ms = router_done_ms + prefill_compute_ms
    kv_done_ms = router_done_ms + service_ms
    admitted_ms = kv_done_ms + queue_ms
    ttft_ms = admitted_ms + config.first_token_ms
    events = (
        DisaggTransientEvent("arrival", 0.0),
        DisaggTransientEvent("router_done", router_done_ms),
        DisaggTransientEvent("prefill_done", prefill_done_ms),
        DisaggTransientEvent("kv_transfer_done", kv_done_ms),
        DisaggTransientEvent("decode_admitted", admitted_ms),
        DisaggTransientEvent("first_token", ttft_ms),
    )
    return DisaggTransientTTFTSummary(
        concurrency=concurrency,
        prompt_tokens_per_worker=prompt_tokens_per_worker,
        router_ms=round(config.router_ms, 4),
        prefill_compute_ms=round(prefill_compute_ms, 4),
        kv_transfer_ms=round(kv_transfer_ms, 4),
        service_ms=round(service_ms, 4),
        admission_floor_ms=round(admission_floor_ms, 4),
        queue_ms=round(queue_ms, 4),
        first_token_ms=round(config.first_token_ms, 4),
        ttft_ms=round(ttft_ms, 4),
        events=tuple(
            DisaggTransientEvent(event.name, round(event.timestamp_ms, 4))
            for event in events
        ),
    )
