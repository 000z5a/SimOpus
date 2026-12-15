"""Phase-specific decode execution and workload contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from simopus.schema import SimOpusError

WHOLE_FORWARD_ANCHOR_PLUS_MLA_CONTRAST = "whole_forward_anchor_plus_mla_contrast_v2"
_LEGACY_WHOLE_FORWARD_ANCHOR = "whole_forward_anchor_plus_mla_contrast_v1"
_MEAN_VISIBLE_HISTORY = "mean_visible_history_v1"


class InvalidDecodeExecutionProfileError(SimOpusError, ValueError):
    """Raised when a decode realization profile is malformed or contradictory."""

    code = "invalid_decode_execution_profile"


class UnsupportedDecodeExecutionProfileError(SimOpusError, LookupError):
    """Raised when an exact measured calibration is unavailable."""

    code = "unsupported_decode_execution_profile"


class DecodeComponentRealizationError(SimOpusError, RuntimeError):
    """Raised when a component row would cross execution-mode identity."""

    code = "decode_component_realization_mismatch"


class DecodePredictionOutsideDomainError(SimOpusError, ValueError):
    """Raised instead of extrapolating a realization-aware decode calibration."""

    code = "decode_prediction_outside_domain"


def _require_exact_fields(
    data: Mapping[str, Any], *, contract: str, fields: set[str]
) -> None:
    actual = set(data)
    if actual != fields:
        raise ValueError(
            f"{contract} fields mismatch: missing={sorted(fields - actual)!r}, "
            f"unknown={sorted(actual - fields)!r}"
        )


def _require_trimmed_string(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string")
    return value


def _require_positive_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class DecodeExecutionProfile:
    """Exact decode whole-forward realization, independent of prefill mode."""

    decode_graph_backend: str
    graph_capture_batches: tuple[int, ...]
    graph_batch_policy: str
    fallback_policy: str
    kv_page_size: int
    runtime_compatibility_id: str
    full_forward_realization: str
    component_realization: str
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("decode execution profile schema_version must be 1")
        if self.decode_graph_backend not in {"disabled", "full"}:
            raise ValueError(
                "decode_graph_backend must be exactly 'disabled' or 'full'"
            )
        captures = tuple(self.graph_capture_batches)
        if any(type(value) is not int or value < 1 for value in captures):
            raise ValueError("graph_capture_batches must contain positive integers")
        if tuple(sorted(set(captures))) != captures:
            raise ValueError(
                "graph_capture_batches must be unique and strictly increasing"
            )
        object.__setattr__(self, "graph_capture_batches", captures)
        for name in (
            "graph_batch_policy",
            "fallback_policy",
            "runtime_compatibility_id",
            "full_forward_realization",
            "component_realization",
        ):
            _require_trimmed_string(name, getattr(self, name))
        _require_positive_int("kv_page_size", self.kv_page_size)
        if self.fallback_policy != "reject":
            raise ValueError("decode fallback_policy must be 'reject'")
        if self.decode_graph_backend == "disabled":
            if captures or self.graph_batch_policy != "disabled":
                raise ValueError(
                    "disabled decode graph requires no capture batches and a "
                    "disabled graph_batch_policy"
                )
        elif not captures or self.graph_batch_policy not in {
            "exact_capture_only",
            "pad_to_capture",
        }:
            raise ValueError(
                "full decode graph requires capture batches and an explicit graph policy"
            )

    @property
    def exec_mode(self) -> str:
        return "eager" if self.decode_graph_backend == "disabled" else "cuda_graph"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decode_graph_backend": self.decode_graph_backend,
            "graph_capture_batches": list(self.graph_capture_batches),
            "graph_batch_policy": self.graph_batch_policy,
            "fallback_policy": self.fallback_policy,
            "kv_page_size": self.kv_page_size,
            "runtime_compatibility_id": self.runtime_compatibility_id,
            "full_forward_realization": self.full_forward_realization,
            "component_realization": self.component_realization,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DecodeExecutionProfile:
        if not isinstance(data, Mapping):
            raise TypeError("decode execution profile must be a mapping")
        _require_exact_fields(
            data,
            contract="decode execution profile",
            fields={
                "schema_version",
                "decode_graph_backend",
                "graph_capture_batches",
                "graph_batch_policy",
                "fallback_policy",
                "kv_page_size",
                "runtime_compatibility_id",
                "full_forward_realization",
                "component_realization",
            },
        )
        captures = data["graph_capture_batches"]
        if not isinstance(captures, (list, tuple)):
            raise TypeError("graph_capture_batches must be a list")
        return cls(
            schema_version=data["schema_version"],
            decode_graph_backend=data["decode_graph_backend"],
            graph_capture_batches=tuple(captures),
            graph_batch_policy=data["graph_batch_policy"],
            fallback_policy=data["fallback_policy"],
            kv_page_size=data["kv_page_size"],
            runtime_compatibility_id=data["runtime_compatibility_id"],
            full_forward_realization=data["full_forward_realization"],
            component_realization=data["component_realization"],
        )

    def validate_batch(self, batch_size: int) -> None:
        _require_positive_int("batch_size", batch_size)
        if (
            self.decode_graph_backend == "full"
            and self.graph_batch_policy == "exact_capture_only"
            and batch_size not in self.graph_capture_batches
        ):
            raise DecodePredictionOutsideDomainError(
                f"batch_size={batch_size} is not an exact decode graph capture",
                details={
                    "batch_size": batch_size,
                    "execution_profile": self.to_dict(),
                },
            )
        if (
            self.decode_graph_backend == "full"
            and self.graph_batch_policy == "pad_to_capture"
            and not any(capture >= batch_size for capture in self.graph_capture_batches)
        ):
            raise DecodePredictionOutsideDomainError(
                f"batch_size={batch_size} exceeds the largest decode graph capture",
                details={
                    "batch_size": batch_size,
                    "execution_profile": self.to_dict(),
                },
            )


@dataclass(frozen=True, slots=True)
class DecodeBatchShape:
    """Ordered sequence lengths of the requests of one already-scheduled decode forward.

    ``seq_lens`` holds, for every request, its tokens after the forward: the KV prefix
    before the forward plus the token the forward adds.
    """

    seq_lens: tuple[int, ...]
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("decode batch schema_version must be 1")
        seq_lens = tuple(self.seq_lens)
        if not seq_lens:
            raise ValueError("decode batch must contain at least one request")
        for index, seq_len in enumerate(seq_lens):
            _require_positive_int(f"seq_lens[{index}]", seq_len)
        object.__setattr__(self, "seq_lens", seq_lens)

    @property
    def batch_size(self) -> int:
        return len(self.seq_lens)

    @property
    def representative_seq_len(self) -> int:
        # Half-up, unlike Python's banker rounding.  The ordered vector remains
        # authoritative and is always retained in workload identity/provenance.
        return int(sum(self.seq_lens) / self.batch_size + 0.5)

    @property
    def seq_span(self) -> int:
        return max(self.seq_lens) - min(self.seq_lens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "seq_lens": list(self.seq_lens),
        }

    @classmethod
    def from_seq_lens(cls, seq_lens: Sequence[int]) -> DecodeBatchShape:
        return cls(seq_lens=tuple(seq_lens))


@dataclass(frozen=True, slots=True)
class DecodeForwardResolution:
    calibration_key: str
    reference_seq_len: int
    representative_seq_len: int
    anchor_latency_ms: float
    reference_component_ms: float
    requested_component_ms: float
    latency_ms: float
    component_prefix_offset: int = 0

    @property
    def representative_component_prefix_len(self) -> int:
        return self.representative_seq_len - self.component_prefix_offset

    @property
    def component_delta_ms(self) -> float:
        return self.requested_component_ms - self.reference_component_ms


def decode_calibration_key(
    *, tp: int, ep: int, pp: int, attention_dp: int, exec_mode: str
) -> str:
    """Return the key of one decode calibration inside its ``decode_forward`` entry.

    Example:
        ``decode_calibration_key(tp=8, ep=2, pp=1, attention_dp=1,
        exec_mode="cuda_graph")`` ->
        ``"tp=8,ep=2,pp=1,attention_dp=1,exec_mode=cuda_graph"``
    """
    return f"tp={tp},ep={ep},pp={pp},attention_dp={attention_dp},exec_mode={exec_mode}"


def resolve_decode_forward_anchor(
    calibrations: Any,
    *,
    profile: DecodeExecutionProfile,
    batch: DecodeBatchShape,
    tp: int,
    ep: int,
    pp: int,
    attention_dp: int,
) -> tuple[str, Mapping[str, Any], Mapping[str, Any]]:
    """Resolve one exact profile/topology/batch anchor and enforce its domain."""
    if not isinstance(calibrations, Mapping):
        raise UnsupportedDecodeExecutionProfileError(
            "no realization-aware decode calibrations are installed"
        )
    profile.validate_batch(batch.batch_size)
    key = decode_calibration_key(
        tp=tp,
        ep=ep,
        pp=pp,
        attention_dp=attention_dp,
        exec_mode=profile.exec_mode,
    )
    calibration = calibrations.get(key)
    if not isinstance(calibration, Mapping):
        raise UnsupportedDecodeExecutionProfileError(
            "no exact decode calibration matches the execution profile and topology",
            details={"calibration_key": key, "execution_profile": profile.to_dict()},
        )
    if calibration.get("schema_version") != 1:
        raise InvalidDecodeExecutionProfileError(
            "decode calibration schema_version must be 1"
        )
    component_model = calibration.get("component_model")
    if component_model not in (
        WHOLE_FORWARD_ANCHOR_PLUS_MLA_CONTRAST,
        _LEGACY_WHOLE_FORWARD_ANCHOR,
    ):
        raise InvalidDecodeExecutionProfileError(
            "decode calibration requires whole_forward_anchor_plus_mla_contrast_v2 "
            "(sequence length minus one for canonical past-KV component queries); "
            "regenerate from verified fit evidence and revalidate instead of relabeling old entries"
        )
    try:
        measured_profile = DecodeExecutionProfile.from_dict(
            calibration["execution_profile"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidDecodeExecutionProfileError(
            f"decode calibration execution_profile is invalid: {exc}"
        ) from exc
    if measured_profile != profile:
        raise UnsupportedDecodeExecutionProfileError(
            "no exact decode calibration matches the execution profile and topology",
            details={
                "calibration_key": key,
                "execution_profile": profile.to_dict(),
                "measured_execution_profile": measured_profile.to_dict(),
            },
        )
    if calibration.get("seq_len_reduction") != _MEAN_VISIBLE_HISTORY:
        raise InvalidDecodeExecutionProfileError(
            "decode calibration seq_len reduction differs from the runtime"
        )
    domain = calibration.get("domain")
    if not isinstance(domain, Mapping):
        raise InvalidDecodeExecutionProfileError("decode calibration domain is missing")
    try:
        minimum = _require_positive_int("domain.min_seq_len", domain["min_seq_len"])
        maximum = _require_positive_int("domain.max_seq_len", domain["max_seq_len"])
        max_span = int(domain["max_seq_span"])
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidDecodeExecutionProfileError(
            f"decode calibration domain is malformed: {exc}"
        ) from exc
    if maximum < minimum or max_span < 0:
        raise InvalidDecodeExecutionProfileError(
            "decode calibration seq_len domain is contradictory"
        )
    if (
        min(batch.seq_lens) < minimum
        or max(batch.seq_lens) > maximum
        or batch.seq_span > max_span
    ):
        raise DecodePredictionOutsideDomainError(
            "decode workload is outside the calibrated seq_len domain",
            details={
                "minimum_seq_len": min(batch.seq_lens),
                "maximum_seq_len": max(batch.seq_lens),
                "seq_span": batch.seq_span,
                "calibration_key": key,
            },
        )
    anchors = calibration.get("anchors")
    anchor = (
        anchors.get(str(batch.batch_size)) if isinstance(anchors, Mapping) else None
    )
    if not isinstance(anchor, Mapping):
        raise UnsupportedDecodeExecutionProfileError(
            "decode calibration has no exact anchor for this batch size",
            details={"batch_size": batch.batch_size, "calibration_key": key},
        )
    try:
        reference = _require_positive_int(
            "anchor.reference_seq_len", anchor["reference_seq_len"]
        )
        latency = float(anchor["latency_ms"])
        samples = _require_positive_int("anchor.sample_count", anchor["sample_count"])
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidDecodeExecutionProfileError(
            f"decode anchor is malformed: {exc}"
        ) from exc
    if not math.isfinite(latency) or latency <= 0.0:
        raise InvalidDecodeExecutionProfileError(
            "decode anchor latency_ms must be finite and positive"
        )
    if samples < 3:
        raise InvalidDecodeExecutionProfileError(
            "decode anchor requires at least three fit samples"
        )
    if not minimum <= reference <= maximum:
        raise InvalidDecodeExecutionProfileError(
            "decode anchor reference seq_len is outside its declared domain"
        )
    return key, calibration, anchor


__all__ = [
    "DecodeBatchShape",
    "DecodeComponentRealizationError",
    "DecodeExecutionProfile",
    "DecodeForwardResolution",
    "DecodePredictionOutsideDomainError",
    "InvalidDecodeExecutionProfileError",
    "UnsupportedDecodeExecutionProfileError",
    "decode_calibration_key",
    "resolve_decode_forward_anchor",
]
