"""Prospective native worker work; current-forward outcomes are not inputs.

The reduced descriptor is a candidate cost anchor, not evidence that a ragged
reduction or interpolation is accurate. Original ordered requests remain in the
prepared CollectPlan provenance and must be retained with measured observations.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from simopus.utils.serialization import canonical_ascii_json
from simopus.sdk.contracts.runtime.decode import DecodeExecutionProfile
from simopus.sdk.contracts.runtime.extend import (
    ExtendBatchShape,
    ExtendExecutionProfile,
    ExtendRequestShape,
    summarize_extend_batch,
)

EXPECTED_FORWARD_REALIZATION = "dsv41_input_conditioned_worker_mean_v1"
# The layouts a native input names: tensor-parallel size and attention-DP size.
NATIVE_LAYOUTS = frozenset({(1, 1), (2, 1), (4, 1), (8, 1)})
_LAYOUT_TEXT = ", ".join(f"TP{tp}/ADP{dp}" for tp, dp in sorted(NATIVE_LAYOUTS))


def _canonical(value: Any) -> str:
    return canonical_ascii_json(value)


def _fields(value, expected, label):
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{label} requires its exact field set")


def _int(value, minimum, label):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate native input field")
        result[key] = value
    return result


def _validate_native_forward_input(canonical_json):
    """Validate the complete public input without allocating or retaining a view."""
    data = json.loads(canonical_json, object_pairs_hook=_unique)
    version = data.get("schema_version") if isinstance(data, Mapping) else None
    if type(version) is not int or version not in {1, 2}:
        raise ValueError("native input schema_version must be 1 or 2")
    _fields(
        data,
        {"schema_version", "sampling_recipe", "groups"}
        | ({"tp_size", "attention_dp_size"} if version == 2 else set()),
        "native input",
    )
    dp = 2
    if version == 2:
        tp, dp = data["tp_size"], data["attention_dp_size"]
        if type(tp) is not int or type(dp) is not int or (tp, dp) not in NATIVE_LAYOUTS:
            raise ValueError(
                f"native input schema2 requires an explicit layout of {_LAYOUT_TEXT}"
            )
    recipe = data["sampling_recipe"]
    if not isinstance(recipe, dict) or not recipe:
        raise ValueError("native input requires a complete resolved sampling recipe")
    # Canonical JSON validates finite persisted values. Sampling source
    # attribution and effective defaults are checked at evidence admission.
    _canonical(recipe)
    groups = data["groups"]
    if not isinstance(groups, list) or len(groups) != dp:
        raise ValueError("native input requires its complete attention-DP participants")
    phases = set()
    for rank, group in enumerate(groups):
        _fields(
            group,
            {
                "attention_dp_rank",
                "phase",
                "requests",
                "target_seq_len_upper_bound",
            },
            "native input DP group",
        )
        if (
            type(group["attention_dp_rank"]) is not int
            or group["attention_dp_rank"] != rank
        ):
            raise ValueError("native input DP groups require complete rank order")
        phase, requests = group["phase"], group["requests"]
        if (
            type(phase) is not str
            or phase not in {"prefill", "decode", "idle"}
            or not isinstance(requests, list)
        ):
            raise ValueError("native input requires an explicit phase and request list")
        if (phase == "idle") != (not requests):
            raise ValueError("idle DP participant cannot invent a request")
        if requests:
            phases.add(phase)
        for value in requests:
            request = ExtendRequestShape.from_dict(value)
            if phase == "decode" and (
                request.extend_len != 6 or request.prefix_len < 1
            ):
                raise ValueError("static DSpark decode requires positive P and Q=6")
        bound = group["target_seq_len_upper_bound"]
        if phase in {"prefill", "idle"}:
            if bound is not None:
                raise ValueError(
                    "prefill/idle cannot invent a target decode graph bound"
                )
        elif bound is not None:
            _int(bound, 0, "target sequence upper bound")
    if len(phases) != 1:
        raise ValueError("native input requires nonempty serialized DP phases")
    if _canonical(data) != canonical_json:
        raise ValueError("native input JSON must be canonical")


@dataclass(frozen=True, slots=True)
class NativeForwardInput:
    """Exact pre-work inputs for source-bound native forward planning.

    Schema1 retains implicit TP2/attention-DP2. Schema2 explicitly declares one of
    the layouts of ``NATIVE_LAYOUTS`` (TP1, TP2, TP4 or TP8 with attention-DP1);
    recognizing inputs does not admit live timings.

    ``sampling_recipe`` is the complete resolved source sampling configuration,
    bound by the caller to source/request evidence. It is never inferred from an
    observed folded-path flag. ``target_seq_len_upper_bound`` is the host mirror
    or causal bound actually used by graph selection, before adding verify Q=6;
    it must not be reconstructed from a completed forward's device P vector.
    """

    canonical_json: str

    def __post_init__(self):
        if type(self.canonical_json) is not str:
            raise ValueError("native input requires canonical JSON")
        if _native_input_validation_is_standard(self):
            _cached_native_input_validation(self.canonical_json)
        else:
            _validate_native_forward_input(self.canonical_json)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> NativeForwardInput:
        return cls(_canonical(value))

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self.canonical_json)

    @property
    def phase(self) -> str:
        summary = _native_input_accessor_summary(self)
        if summary is not None:
            return summary[0]
        return next(g["phase"] for g in self.to_dict()["groups"] if g["requests"])

    @property
    def requests(self) -> tuple[ExtendRequestShape, ...]:
        summary = _native_input_accessor_summary(self)
        if summary is not None:
            return summary[1]
        return tuple(
            ExtendRequestShape.from_dict(r)
            for g in self.to_dict()["groups"]
            for r in g["requests"]
        )

    def query_descriptor(
        self,
        profile: ExtendExecutionProfile | DecodeExecutionProfile,
        *,
        candidate_span: int,
    ) -> dict[str, Any]:
        """Project finite anchor coordinates without current acceptance or timing.

        Full/expected profile pairing is explicit. The target variant follows
        the pinned graph selector, including its conservative missing-bound
        fallback. Idle peers retain real padded decode participation.
        """
        if profile.full_forward_realization != EXPECTED_FORWARD_REALIZATION:
            raise ValueError(
                "native input requires the explicit expected-worker profile"
            )
        if profile.decode_graph_backend != "full" or profile.kv_page_size != 256:
            raise ValueError("native input requires full decode graphs and page256")
        if isinstance(profile, ExtendExecutionProfile) and (
            profile.schema_version != 2
            or profile.prefill_graph_backend != "disabled"
            or profile.graph_capture_policy != "disabled"
        ):
            raise ValueError("native input requires the graph-disabled prefill phase")
        _int(candidate_span, 1, "candidate span")
        decode = self.phase == "decode"
        if decode != isinstance(profile, DecodeExecutionProfile):
            raise ValueError("native input phase differs from execution profile")
        data = self.to_dict()
        padded = None
        if decode:
            batch = max(len(g["requests"]) for g in data["groups"])
            profile.validate_batch(batch)
            padded = (
                batch
                if profile.graph_batch_policy == "exact_capture_only"
                else next(n for n in profile.graph_capture_batches if n >= batch)
            )
        groups = []
        for group in data["groups"]:
            requests = tuple(ExtendRequestShape.from_dict(r) for r in group["requests"])
            summary = (
                summarize_extend_batch(ExtendBatchShape("EXTEND", requests))
                if requests
                else None
            )
            bound = group["target_seq_len_upper_bound"]
            variant = (
                (
                    "candidate_unfiltered"
                    if bound is not None and bound + 6 <= candidate_span
                    else "candidate_filtered"
                )
                if decode
                else None
            )
            groups.append(
                dict(
                    attention_dp_rank=group["attention_dp_rank"],
                    phase=group["phase"],
                    batch_size=len(requests),
                    total_extend_tokens=summary.total_extend_tokens if summary else 0,
                    representative_prefix_len=summary.representative_prefix_len
                    if summary
                    else 0,
                    padded_batch_size=padded,
                    target_attention_variant=variant,
                )
            )
        return dict(
            schema_version=2 if data["schema_version"] == 1 else 3,
            realization=EXPECTED_FORWARD_REALIZATION,
            sampling_recipe=data["sampling_recipe"],
            tp_size=data.get("tp_size", 2),
            attention_dp_size=data.get("attention_dp_size", 2),
            verify_width=6,
            phase_policy="serialized",
            groups=groups,
        )

    def source_summaries(self) -> list[dict[str, Any] | None]:
        """Full ragged statistics are provenance/validation, not an MLA formula."""
        return [
            summarize_extend_batch(
                ExtendBatchShape(
                    "EXTEND",
                    tuple(ExtendRequestShape.from_dict(r) for r in g["requests"]),
                )
            ).to_dict()
            if g["requests"]
            else None
            for g in self.to_dict()["groups"]
        ]

    def validate_requests(self, requests: tuple[ExtendRequestShape, ...]) -> None:
        if requests != self.requests:
            raise ValueError("prepared requests differ from ordered native input")


_MAX_CACHED_INPUT_BYTES = 256 * 1024


def _native_input_validation_interfaces():
    methods = (
        canonical_ascii_json,
        _canonical,
        _fields,
        _int,
        _unique,
        _validate_native_forward_input,
        getattr(NativeForwardInput, "__init__", None),
        getattr(NativeForwardInput, "__post_init__", None),
        getattr(getattr(NativeForwardInput, "from_dict", None), "__func__", None),
        getattr(getattr(ExtendRequestShape, "from_dict", None), "__func__", None),
        getattr(ExtendRequestShape, "__init__", None),
        getattr(ExtendRequestShape, "__post_init__", None),
        json.loads,
        json.dumps,
    )
    return (
        NativeForwardInput,
        ExtendRequestShape,
        NATIVE_LAYOUTS,
        *methods,
        *(getattr(method, "__code__", None) for method in methods),
    )


_NATIVE_INPUT_VALIDATION_INTERFACES = _native_input_validation_interfaces()


@lru_cache(maxsize=64)
def _cached_native_input_validation(canonical_json):
    # Only a successful pure validation is retained. Public construction still
    # allocates a fresh frozen NativeForwardInput, including on every cache hit.
    _validate_native_forward_input(canonical_json)


def _native_input_validation_is_standard(native):
    return (
        type(native) is NativeForwardInput
        and len(native.canonical_json) <= _MAX_CACHED_INPUT_BYTES
        and native.canonical_json.isascii()
        and all(
            current is expected
            for current, expected in zip(
                _native_input_validation_interfaces(),
                _NATIVE_INPUT_VALIDATION_INTERFACES,
                strict=True,
            )
        )
    )


_NATIVE_TO_DICT = NativeForwardInput.to_dict
_NATIVE_TO_DICT_CODE = NativeForwardInput.to_dict.__code__
_REQUEST_SHAPE_CLASS = ExtendRequestShape
_REQUEST_SHAPE_FROM_DICT = ExtendRequestShape.from_dict.__func__
_REQUEST_SHAPE_FROM_DICT_CODE = ExtendRequestShape.from_dict.__func__.__code__


@lru_cache(maxsize=64)
def _cached_native_input_accessor_summary(canonical_json):
    # Successful construction still satisfies all validation. These views retain only
    # immutable strings and frozen request shapes, never a shared public dict.
    data = json.loads(canonical_json)
    phase = next(g["phase"] for g in data["groups"] if g["requests"])
    requests = tuple(
        ExtendRequestShape.from_dict(r)
        for group in data["groups"]
        for r in group["requests"]
    )
    return phase, requests


def _native_input_accessor_summary(native):
    if (
        type(native) is not NativeForwardInput
        or type(native.canonical_json) is not str
        or len(native.canonical_json) > _MAX_CACHED_INPUT_BYTES
        or not native.canonical_json.isascii()
        or NativeForwardInput.to_dict is not _NATIVE_TO_DICT
        or NativeForwardInput.to_dict.__code__ is not _NATIVE_TO_DICT_CODE
        or ExtendRequestShape is not _REQUEST_SHAPE_CLASS
        or getattr(ExtendRequestShape.from_dict, "__func__", None)
        is not _REQUEST_SHAPE_FROM_DICT
        or ExtendRequestShape.from_dict.__func__.__code__
        is not _REQUEST_SHAPE_FROM_DICT_CODE
    ):
        return None
    return _cached_native_input_accessor_summary(native.canonical_json)


def validate_query_descriptor(value: Mapping[str, Any]) -> None:
    """Validate the separate query payload; never reinterpret a v1 state."""
    _fields(
        value,
        {
            "schema_version",
            "realization",
            "sampling_recipe",
            "tp_size",
            "attention_dp_size",
            "verify_width",
            "phase_policy",
            "groups",
        },
        "native query",
    )
    version = value["schema_version"]
    if type(version) is not int or version not in {2, 3}:
        raise ValueError(
            "native query requires the explicit expected-worker source sample group"
        )
    fixed = dict(
        schema_version=version,
        realization=EXPECTED_FORWARD_REALIZATION,
        verify_width=6,
        phase_policy="serialized",
    )
    if version == 2:
        fixed.update(tp_size=2, attention_dp_size=2)
    elif (
        type(value["tp_size"]) is not int
        or type(value["attention_dp_size"]) is not int
        or (value["tp_size"], value["attention_dp_size"]) not in NATIVE_LAYOUTS
    ):
        raise ValueError(
            f"native query schema3 requires an explicit layout of {_LAYOUT_TEXT}"
        )
    if any(type(value[k]) is not type(v) or value[k] != v for k, v in fixed.items()):
        raise ValueError(
            "native query requires the explicit expected-worker source sample group"
        )
    if not isinstance(value["sampling_recipe"], dict) or not value["sampling_recipe"]:
        raise ValueError("native query omits its sampling recipe")
    groups = value["groups"]
    if not isinstance(groups, list) or len(groups) != value["attention_dp_size"]:
        raise ValueError("native query requires its complete DP participants")
    phases = set()
    for rank, group in enumerate(groups):
        _fields(
            group,
            {
                "attention_dp_rank",
                "phase",
                "batch_size",
                "total_extend_tokens",
                "representative_prefix_len",
                "padded_batch_size",
                "target_attention_variant",
            },
            "native query group",
        )
        if (
            type(group["attention_dp_rank"]) is not int
            or group["attention_dp_rank"] != rank
        ):
            raise ValueError("native query DP ranks differ")
        phase = group["phase"]
        if type(phase) is not str or phase not in {"prefill", "decode", "idle"}:
            raise ValueError("native query phase is unknown")
        for key in ("batch_size", "total_extend_tokens", "representative_prefix_len"):
            _int(group[key], 0, key)
        batch, tokens = group["batch_size"], group["total_extend_tokens"]
        if (
            (phase == "idle") != (batch == 0)
            or (batch == 0) != (tokens == 0)
            or tokens < batch
        ):
            raise ValueError("native query idle/work coordinates differ")
        if batch:
            phases.add(phase)
        elif group["representative_prefix_len"] != 0:
            raise ValueError("idle query cannot invent a prefix")
        if phase == "decode" and (
            tokens != 6 * batch or group["representative_prefix_len"] < 1
        ):
            raise ValueError("native decode query requires Q=6 and positive P")
    if len(phases) != 1:
        raise ValueError("native query requires nonempty serialized DP phases")
    decode = phases == {"decode"}
    pads = []
    for group in groups:
        pad, variant = group["padded_batch_size"], group["target_attention_variant"]
        if decode:
            _int(pad, 1, "padded batch")
            if pad < group["batch_size"] or variant not in (
                "candidate_filtered",
                "candidate_unfiltered",
            ):
                raise ValueError("native query graph tier/variant differs")
            pads.append(pad)
        elif pad is not None or variant is not None:
            raise ValueError("prefill query cannot invent a decode graph")
    if pads and len(set(pads)) != 1:
        raise ValueError("native query DP peers require the same physical graph tier")


def query_phase(value: Mapping[str, Any]) -> str:
    validate_query_descriptor(value)
    return next(g["phase"] for g in value["groups"] if g["batch_size"])
