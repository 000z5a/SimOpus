"""Inference framework backends (SGLang-ROCm static; disagg static; agg later)."""

from importlib import import_module

from simopus.sdk.estimator.backend.base import BaseBackend
from simopus.sdk.estimator.backend.runtime_config import StaticRuntimeConfig
from simopus.sdk.estimator.backend.summary import StaticRunSummary
from simopus.sdk.estimator.disagg.runtime_config import DisaggRuntimeConfig
from simopus.sdk.estimator.disagg.summary import (
    DisaggStaticRunSummary,
    build_disagg_static_summary,
    rate_matched_seq_per_s,
)
from simopus.sdk.estimator.disagg.transient import (
    DisaggTransientRuntimeConfig,
    DisaggTransientTTFTSummary,
    build_disagg_transient_ttft_summary,
)

_EXPORTS = {"SglangRocmBackend": "simopus.sdk.estimator.backend.sglang_rocm"}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "BaseBackend",
    "DisaggRuntimeConfig",
    "DisaggStaticRunSummary",
    "DisaggTransientRuntimeConfig",
    "DisaggTransientTTFTSummary",
    "SglangRocmBackend",
    "StaticRunSummary",
    "StaticRuntimeConfig",
    "build_disagg_static_summary",
    "build_disagg_transient_ttft_summary",
    "rate_matched_seq_per_s",
]
