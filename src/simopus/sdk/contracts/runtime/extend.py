"""Shared validation and derived runtime values for prefill/extend forwards."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from simopus.schema import SimOpusError


class PrefixPredictionNotSupportedError(SimOpusError, NotImplementedError):
    """Raised when a UMD family has no validated prefix-aware forward path."""

    code = "prefix_prediction_not_supported"


class InvalidExecutionProfileError(SimOpusError, ValueError):
    """Raised when an execution profile is malformed or mode-incompatible."""

    code = "invalid_execution_profile"


class UnsupportedExecutionProfileError(SimOpusError, LookupError):
    """Raised when no exact calibration exists for a valid profile."""

    code = "unsupported_execution_profile"


class PrefixPredictionOutsideDomainError(SimOpusError, ValueError):
    """Raised instead of extrapolating a positive-prefix calibration."""

    code = "outside_calibrated_domain"


PREFILL_FORWARD_MODES = frozenset({"EXTEND", "MIXED"})
_EXECUTION_PROFILE_SCHEMA_V1_FIELDS = {
    "schema_version",
    "prefill_graph_backend",
    "decode_graph_backend",
    "graph_capture_policy",
    "kv_page_size",
    "runtime_compatibility_id",
}
_EXECUTION_PROFILE_SCHEMA_V2_EXTRA_FIELDS = {
    "prefill_graph_compiler",
    "prefill_graph_capture_tokens",
    "full_forward_realization",
    "component_realization",
}


def _require_exact_fields(
    data: Mapping[str, Any], *, contract: str, fields: set[str]
) -> None:
    actual = set(data)
    if actual != fields:
        raise ValueError(
            f"{contract} fields mismatch: missing={sorted(fields - actual)!r}, "
            f"unknown={sorted(actual - fields)!r}"
        )


def _canonical_json_value(value: Any, *, field: str) -> Any:
    """Copy one JSON value while rejecting non-portable/non-finite values."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if type(value) is int:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field} must not contain NaN or Infinity")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) or not key for key in value):
            raise ValueError(f"{field} mapping keys must be non-empty strings")
        return {
            key: _canonical_json_value(item, field=f"{field}.{key}")
            for key, item in sorted(value.items())
        }
    if isinstance(value, (list, tuple)):
        return [
            _canonical_json_value(item, field=f"{field}[{index}]")
            for index, item in enumerate(value)
        ]
    raise ValueError(f"{field} must contain only JSON values")


@dataclass(frozen=True, slots=True)
class ExtendRequestShape:
    """Exact token lengths for one request in a prefill forward."""

    extend_len: int
    prefix_len: int

    def __post_init__(self) -> None:
        _require_int("extend_len", self.extend_len, minimum=1)
        _require_int("prefix_len", self.prefix_len, minimum=0)

    def to_dict(self) -> dict[str, int]:
        return {"extend_len": self.extend_len, "prefix_len": self.prefix_len}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExtendRequestShape:
        if not isinstance(data, Mapping):
            raise ValueError("extend request must be a mapping")
        _require_exact_fields(
            data,
            contract="extend request",
            fields={"extend_len", "prefix_len"},
        )
        return cls(extend_len=data["extend_len"], prefix_len=data["prefix_len"])


@dataclass(frozen=True, slots=True)
class ExtendExecutionProfile:
    """Exact full-forward realization, separate from request workload identity."""

    prefill_graph_backend: str
    decode_graph_backend: str
    graph_capture_policy: str
    kv_page_size: int
    runtime_compatibility_id: str
    schema_version: int = 1
    prefill_graph_compiler: str | None = None
    prefill_graph_capture_tokens: tuple[int, ...] = ()
    full_forward_realization: str | None = None
    component_realization: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "prefill_graph_backend",
            "decode_graph_backend",
            "graph_capture_policy",
            "runtime_compatibility_id",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
            ):
                raise ValueError(f"{name} must be a non-empty trimmed string")
        _require_int("kv_page_size", self.kv_page_size, minimum=1)
        if self.schema_version not in {1, 2}:
            raise ValueError("execution profile schema_version must be 1 or 2")
        capture_tokens = tuple(self.prefill_graph_capture_tokens)
        if any(type(value) is not int or value < 1 for value in capture_tokens):
            raise ValueError("prefill_graph_capture_tokens must be positive integers")
        if tuple(sorted(set(capture_tokens))) != capture_tokens:
            raise ValueError(
                "prefill_graph_capture_tokens must be unique and strictly increasing"
            )
        object.__setattr__(self, "prefill_graph_capture_tokens", capture_tokens)
        v2_values = (
            self.prefill_graph_compiler,
            self.full_forward_realization,
            self.component_realization,
        )
        if self.schema_version == 1:
            if capture_tokens or any(value is not None for value in v2_values):
                raise ValueError("execution profile schema_version 1 rejects v2 fields")
            return
        for name in (
            "prefill_graph_compiler",
            "full_forward_realization",
            "component_realization",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
            ):
                raise ValueError(f"{name} must be a non-empty trimmed string")
        if self.prefill_graph_backend == "disabled":
            if self.prefill_graph_compiler != "disabled" or capture_tokens:
                raise ValueError(
                    "disabled prefill graph requires disabled compiler and no capture tokens"
                )
        elif not capture_tokens:
            raise ValueError("enabled prefill graph requires capture tokens")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": self.schema_version,
            "prefill_graph_backend": self.prefill_graph_backend,
            "decode_graph_backend": self.decode_graph_backend,
            "graph_capture_policy": self.graph_capture_policy,
            "kv_page_size": self.kv_page_size,
            "runtime_compatibility_id": self.runtime_compatibility_id,
        }
        if self.schema_version == 2:
            data.update(
                {
                    "prefill_graph_compiler": self.prefill_graph_compiler,
                    "prefill_graph_capture_tokens": list(
                        self.prefill_graph_capture_tokens
                    ),
                    "full_forward_realization": self.full_forward_realization,
                    "component_realization": self.component_realization,
                }
            )
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExtendExecutionProfile:
        if not isinstance(data, Mapping):
            raise ValueError("extend execution profile must be a mapping")
        schema_version = data.get("schema_version")
        if schema_version not in {1, 2}:
            raise ValueError("extend execution profile schema_version must be 1 or 2")
        fields = set(_EXECUTION_PROFILE_SCHEMA_V1_FIELDS)
        if schema_version == 2:
            fields.update(_EXECUTION_PROFILE_SCHEMA_V2_EXTRA_FIELDS)
        _require_exact_fields(data, contract="extend execution profile", fields=fields)
        return cls(
            prefill_graph_backend=data["prefill_graph_backend"],
            decode_graph_backend=data["decode_graph_backend"],
            graph_capture_policy=data["graph_capture_policy"],
            kv_page_size=data["kv_page_size"],
            runtime_compatibility_id=data["runtime_compatibility_id"],
            schema_version=schema_version,
            prefill_graph_compiler=data.get("prefill_graph_compiler"),
            prefill_graph_capture_tokens=tuple(
                data.get("prefill_graph_capture_tokens", ())
            ),
            full_forward_realization=data.get("full_forward_realization"),
            component_realization=data.get("component_realization"),
        )

    def validate_for_exec_mode(self, exec_mode: str) -> None:
        if exec_mode == "eager":
            if (
                self.prefill_graph_backend != "disabled"
                or self.graph_capture_policy != "disabled"
            ):
                raise ValueError(
                    "eager execution requires disabled prefill graph backend and "
                    "capture policy"
                )
            return
        if exec_mode == "cuda_graph":
            if (
                self.prefill_graph_backend == "disabled"
                or self.graph_capture_policy == "disabled"
            ):
                raise ValueError(
                    "cuda_graph execution requires an enabled prefill graph backend "
                    "and capture policy"
                )
            return
        raise ValueError("exec_mode must be exactly 'eager' or 'cuda_graph'")


def calibration_for_profile(
    calibrations: Any, key: str, profile: ExtendExecutionProfile
) -> Mapping[str, Any] | None:
    """Return the calibration stored under ``key`` when it was fit under ``profile``.

    A profile-bound calibration records the execution profile of its fit data in
    ``execution_profile``. ``None`` is returned when ``calibrations`` holds nothing under
    ``key`` or the calibration there was fit under another profile.

    Example:
        ``calibration_for_profile(geometry["prefix_extend_runtime_calibrations"],
        "tp=8,ep=2,pp=1,exec_mode=cuda_graph", profile)``
    """
    calibration = calibrations.get(key) if isinstance(calibrations, Mapping) else None
    if not isinstance(calibration, Mapping):
        return None
    measured = calibration.get("execution_profile")
    if not isinstance(measured, Mapping):
        raise ValueError(f"calibration {key!r} records no execution_profile")
    if ExtendExecutionProfile.from_dict(measured) != profile:
        return None
    return calibration


@dataclass(frozen=True, slots=True)
class ExtendForwardExecutionTrace:
    """Observed per-forward realization; never inferred from a mode label alone."""

    total_extend_tokens: int
    selected_graph_token_count: int | None
    selected_graph_variant: str | None
    graph_replay: bool
    full_forward_realization: str
    component_realization: str
    fallback_reason: str | None = None
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("execution trace schema_version must be 1")
        _require_int("total_extend_tokens", self.total_extend_tokens, minimum=1)
        for name in ("full_forward_realization", "component_realization"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
            ):
                raise ValueError(f"{name} must be a non-empty trimmed string")
        if type(self.graph_replay) is not bool:
            raise ValueError("graph_replay must be boolean")
        if self.graph_replay:
            if self.selected_graph_token_count is None:
                raise ValueError("graph replay requires selected_graph_token_count")
            _require_int(
                "selected_graph_token_count",
                self.selected_graph_token_count,
                minimum=self.total_extend_tokens,
            )
            if self.fallback_reason is not None:
                raise ValueError("graph replay cannot have a fallback_reason")
        elif (
            self.selected_graph_token_count is not None
            or self.selected_graph_variant is not None
        ):
            raise ValueError("non-graph execution cannot select a graph key")
        if self.selected_graph_variant is not None and (
            not isinstance(self.selected_graph_variant, str)
            or not self.selected_graph_variant.strip()
            or self.selected_graph_variant != self.selected_graph_variant.strip()
        ):
            raise ValueError(
                "selected_graph_variant must be null or a non-empty trimmed string"
            )
        if self.fallback_reason is not None and (
            not isinstance(self.fallback_reason, str)
            or not self.fallback_reason.strip()
            or self.fallback_reason != self.fallback_reason.strip()
        ):
            raise ValueError(
                "fallback_reason must be null or a non-empty trimmed string"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "total_extend_tokens": self.total_extend_tokens,
            "selected_graph_token_count": self.selected_graph_token_count,
            "selected_graph_variant": self.selected_graph_variant,
            "graph_replay": self.graph_replay,
            "full_forward_realization": self.full_forward_realization,
            "component_realization": self.component_realization,
            "fallback_reason": self.fallback_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExtendForwardExecutionTrace:
        if not isinstance(data, Mapping):
            raise ValueError("extend forward execution trace must be a mapping")
        fields = {
            "schema_version",
            "total_extend_tokens",
            "selected_graph_token_count",
            "selected_graph_variant",
            "graph_replay",
            "full_forward_realization",
            "component_realization",
            "fallback_reason",
        }
        _require_exact_fields(
            data, contract="extend forward execution trace", fields=fields
        )
        return cls(**{field: data[field] for field in fields})


@dataclass(frozen=True, slots=True)
class ExtendBatchShape:
    """Ordered request facts for one SGLang EXTEND or MIXED forward."""

    forward_mode: str
    requests: tuple[ExtendRequestShape, ...]
    execution_metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.forward_mode not in PREFILL_FORWARD_MODES:
            raise ValueError("forward_mode must be exactly 'EXTEND' or 'MIXED'")
        requests = tuple(self.requests)
        if not requests:
            raise ValueError("ragged extend batch must contain at least one request")
        if any(not isinstance(request, ExtendRequestShape) for request in requests):
            raise ValueError("requests must contain only ExtendRequestShape values")
        metadata = (
            {}
            if self.execution_metadata is None
            else _canonical_json_value(
                self.execution_metadata, field="execution_metadata"
            )
        )
        if not isinstance(metadata, dict):
            raise ValueError("execution_metadata must be a mapping or null")
        object.__setattr__(self, "requests", requests)
        object.__setattr__(self, "execution_metadata", MappingProxyType(metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "forward_mode": self.forward_mode,
            "requests": [request.to_dict() for request in self.requests],
            "execution_metadata": dict(self.execution_metadata or {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExtendBatchShape:
        if not isinstance(data, Mapping):
            raise ValueError("extend batch must be a mapping")
        _require_exact_fields(
            data,
            contract="extend batch",
            fields={"forward_mode", "requests", "execution_metadata"},
        )
        requests = data["requests"]
        if not isinstance(requests, list):
            raise ValueError("extend batch requests must be a list")
        return cls(
            forward_mode=data["forward_mode"],
            requests=tuple(ExtendRequestShape.from_dict(item) for item in requests),
            execution_metadata=data["execution_metadata"],
        )

    def workload_dict(self) -> dict[str, Any]:
        """Return only facts that define model work."""
        return {
            "forward_mode": self.forward_mode,
            "requests": [request.to_dict() for request in self.requests],
        }


def canonical_extend_workload_json(batch: ExtendBatchShape) -> str:
    """Canonical workload text; execution identity is deliberately excluded."""
    return json.dumps(
        batch.workload_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


@dataclass(frozen=True, slots=True)
class ExtendBatchSummary:
    """Derived request-level facts; none are reconstructed from mean lengths."""

    batch_size: int
    total_extend_tokens: int
    total_prefix_tokens: int
    exact_attention_pairs: int
    attention_work: float
    representative_extend_len: int
    representative_prefix_len: int
    representative_seq_len: int
    max_extend_len: int
    max_prefix_len: int
    max_seq_len: int
    decode_like_requests: int
    token_delta: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "total_extend_tokens": self.total_extend_tokens,
            "total_prefix_tokens": self.total_prefix_tokens,
            "exact_attention_pairs": self.exact_attention_pairs,
            "attention_work": self.attention_work,
            "representative_extend_len": self.representative_extend_len,
            "representative_prefix_len": self.representative_prefix_len,
            "representative_seq_len": self.representative_seq_len,
            "max_extend_len": self.max_extend_len,
            "max_prefix_len": self.max_prefix_len,
            "max_seq_len": self.max_seq_len,
            "decode_like_requests": self.decode_like_requests,
            "token_delta": self.token_delta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExtendBatchSummary:
        if not isinstance(data, Mapping):
            raise ValueError("extend batch summary must be a mapping")
        fields = {
            "batch_size",
            "total_extend_tokens",
            "total_prefix_tokens",
            "exact_attention_pairs",
            "attention_work",
            "representative_extend_len",
            "representative_prefix_len",
            "representative_seq_len",
            "max_extend_len",
            "max_prefix_len",
            "max_seq_len",
            "decode_like_requests",
            "token_delta",
        }
        _require_exact_fields(data, contract="extend batch summary", fields=fields)
        summary = cls(**{field: data[field] for field in fields})
        summary._validate()
        return summary

    def _validate(self) -> None:
        for name in (
            "batch_size",
            "total_extend_tokens",
            "representative_extend_len",
            "representative_seq_len",
            "max_extend_len",
            "max_seq_len",
        ):
            _require_int(name, getattr(self, name), minimum=1)
        for name in (
            "total_prefix_tokens",
            "exact_attention_pairs",
            "representative_prefix_len",
            "max_prefix_len",
            "decode_like_requests",
        ):
            _require_int(name, getattr(self, name), minimum=0)
        if type(self.token_delta) is not int:
            raise ValueError("token_delta must be an integer")
        if (
            isinstance(self.attention_work, bool)
            or not isinstance(self.attention_work, (int, float))
            or not math.isfinite(float(self.attention_work))
            or self.attention_work <= 0
        ):
            raise ValueError("attention_work must be finite and positive")


@dataclass(frozen=True, slots=True)
class RaggedExtendReduction:
    """Canonical reduction from request facts to a representative point."""

    batch: ExtendBatchShape
    summary: ExtendBatchSummary
    token_count: int
    mla_correction_raw_scale: float
    mla_correction_scale: float
    homogeneous: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch": self.batch.to_dict(),
            "summary": self.summary.to_dict(),
            "token_count": self.token_count,
            "mla_correction_raw_scale": self.mla_correction_raw_scale,
            "mla_correction_scale": self.mla_correction_scale,
            "homogeneous": self.homogeneous,
        }


def summarize_extend_batch(batch: ExtendBatchShape) -> ExtendBatchSummary:
    """Compute exact facts from ordered request lengths."""
    batch_size = len(batch.requests)
    total_extend = sum(request.extend_len for request in batch.requests)
    total_prefix = sum(request.prefix_len for request in batch.requests)
    representative_prefix = total_prefix // batch_size
    representative_seq = (total_prefix + total_extend) // batch_size
    representative_extend = representative_seq - representative_prefix
    summary = ExtendBatchSummary(
        batch_size=batch_size,
        total_extend_tokens=total_extend,
        total_prefix_tokens=total_prefix,
        exact_attention_pairs=sum(
            request.prefix_len * request.extend_len
            + request.extend_len * (request.extend_len + 1) // 2
            for request in batch.requests
        ),
        attention_work=sum(
            (2 * request.prefix_len + request.extend_len) * request.extend_len / 2.0
            for request in batch.requests
        ),
        representative_extend_len=representative_extend,
        representative_prefix_len=representative_prefix,
        representative_seq_len=representative_seq,
        max_extend_len=max(request.extend_len for request in batch.requests),
        max_prefix_len=max(request.prefix_len for request in batch.requests),
        max_seq_len=max(
            request.prefix_len + request.extend_len for request in batch.requests
        ),
        decode_like_requests=sum(request.extend_len == 1 for request in batch.requests),
        token_delta=total_extend - batch_size * representative_extend,
    )
    summary._validate()
    return summary


def reduce_extend_batch(batch: ExtendBatchShape) -> RaggedExtendReduction:
    """Reduce one ordered request vector using the canonical runtime semantics."""
    if batch.execution_metadata:
        raise ValueError(
            "canonical reduction rejects execution_metadata; pass an "
            "ExtendExecutionProfile separately"
        )
    summary = summarize_extend_batch(batch)
    first = batch.requests[0]
    homogeneous = all(request == first for request in batch.requests)
    if homogeneous:
        raw_scale = 1.0
    else:
        representative_pairs = summary.batch_size * (
            summary.representative_prefix_len * summary.representative_extend_len
            + summary.representative_extend_len
            * (summary.representative_extend_len + 1)
            // 2
        )
        raw_scale = summary.exact_attention_pairs / representative_pairs
    raw_scale = require_positive_scale("mla_correction_raw_scale", raw_scale)
    return RaggedExtendReduction(
        batch=batch,
        summary=summary,
        token_count=summary.total_extend_tokens,
        mla_correction_raw_scale=raw_scale,
        mla_correction_scale=require_positive_scale("mla_correction_scale", raw_scale),
        homogeneous=homogeneous,
    )


def _require_int(name: str, value: Any, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def require_positive_scale(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and greater than zero")
    try:
        scale = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite and greater than zero") from error
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return scale


def require_prefix_prediction_supported(
    prefix_len: int,
    *,
    supported: bool = False,
    family: str | None = None,
) -> None:
    """Reject a positive prefix unless the selected UMD family owns that contract."""
    if prefix_len != 0 and not supported:
        suffix = f" for family {family}" if family else ""
        raise PrefixPredictionNotSupportedError(
            "prefix-aware forward prediction is not implemented; prefix_len must be 0"
            + suffix,
            details={"prefix_len": prefix_len, "family": family},
        )


def bind_extend_runtime(point: Mapping[str, Any]) -> dict[str, Any]:
    """Bind ``E/P/S`` and attention scales without changing decode-only points.

    Collection and legacy prefill points provide only ``S``; they resolve to
    ``E=S, P=0`` so existing collect plans and predictions retain their shapes.
    """
    env = dict(point)
    if not any(key in point for key in ("S", "E", "P")):
        return env

    prefix = _require_int("prefix_len", point.get("P", 0), minimum=0)
    if point.get("E") is None:
        visible = _require_int("S", point.get("S"), minimum=1)
        if visible <= prefix:
            from simopus.schema import UnsupportedWorkPointError

            raise UnsupportedWorkPointError("extend_len must be an integer >= 1")
        extend = _require_int("extend_len", visible - prefix, minimum=1)
    else:
        extend = _require_int("extend_len", point["E"], minimum=1)
        visible = prefix + extend
        if point.get("S") is not None and point["S"] != visible:
            raise ValueError("S must equal prefix_len + extend_len")

    imbalance = require_positive_scale(
        "seq_imbalance_correction_scale",
        point.get("seq_imbalance_correction_scale", 1.0),
    )
    env.update(
        {
            "E": extend,
            "P": prefix,
            "S": visible,
            "T": _require_int(
                "total_extend_tokens",
                point.get(
                    "T",
                    _require_int("batch_size", point.get("B", 1), minimum=1) * extend,
                ),
                minimum=1,
            ),
            "prefix_attention_correction_scale": 1.0,
            "seq_imbalance_correction_scale": imbalance,
            "prefill_attention_scale": imbalance,
        }
    )
    return env
