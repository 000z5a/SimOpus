"""The segments of a DSpark worker call and the causal work identity of each.

The segments are a source-owned protocol of disjoint parts of the worker; raw
observations are not costs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
import json
from types import MappingProxyType

from simopus.utils.serialization import canonical_json_bytes
from simopus.sdk.contracts.runtime.extend import (
    ExtendBatchShape,
    summarize_extend_batch,
)
from simopus.sdk.contracts.runtime.forward_input import NativeForwardInput
from simopus.sdk.contracts.runtime.sampling import SAMPLING_FIELDS
from simopus.sdk.perfdb.op_registry import spec_by_plan_op

# The operation the segments are planned, stored and priced under.
OP = "dsv41_dspark_segment_module"
KINDS = {
    "prefill": (
        "prefill_preamble",
        "prefill_target",
        "prefill_draft_kv",
        "prefill_tail",
    ),
    "decode": (
        "decode_preamble",
        "decode_proposal",
        "decode_target",
        "decode_accept_commit",
        "decode_tail",
    ),
}

NATIVE_SEGMENT_KINDS = MappingProxyType(KINDS)
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
ARCHITECTURE = "DeepseekV41ForCausalLM"
# The entry of the shape of a query that names its work. The other entries are the
# coordinates of the work, the plan fields of the operation: what a CollectPlan lists
# and a stored point answers.
_WORK_FIELDS = ("module_variant",)
SOURCE_WORK_POLICY = "native_region_golden351_decode_work_v1"
# Helper modules of the conditional whole-segment call graph. A file inventory that
# lists them does not establish callable aliases or loaded-code equivalence.
SOURCE_WORK_HELPERS_0522 = (
    "sglang.srt.speculative.draft_worker_common",
    "sglang.srt.speculative.spec_sampling_mask",
    "sglang.srt.model_executor.model_runner_components.ngram_embedding_manager",
    "sglang.srt.mem_cache.kv.alloc.runner_ids",
)
_DECODE_FIELDS = frozenset(
    {
        "draft_history_tokens",
        "buffer_capacity",
        "buffer_device_matches",
        "draft_capture_key",
        "target_capture_key",
        "verify_plan_cpu_max_seq_len",
    }
)


def _decode_fields(version):
    return (
        _DECODE_FIELDS
        if version == 1
        else (_DECODE_FIELDS - {"draft_history_tokens"}) | {"draft_read_extent_tokens"}
    )


def native_draft_read_extent(native):
    """Nominal cached entries for the non-ring HIP SWA128 branch.

    This is attention metadata work, never evidence of initialized/valid KV. The
    branch has no validity floor and no request ring; current-block entries and
    physical mapping masks are not counted.
    """
    if type(native) is not NativeForwardInput or native.phase != "decode":
        raise ValueError("native draft read extent requires a decode input")
    return [min(128, request.prefix_len) for request in native.requests]


def _canonical(value):
    return canonical_json_bytes(value).decode()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate native segment input field")
        result[key] = value
    return result


def _capture(value, batch, variant, *, padding=False):
    size = value.get("size") if isinstance(value, Mapping) else None
    if type(size) is not int or not batch <= size <= (64 if padding else batch):
        raise ValueError("native segment capture bucket differs from logical work")
    expected = dict(
        size=size, attention_variant=variant, stream_idx=None, variant_label=None
    )
    if _canonical(value) != _canonical(expected):
        raise ValueError("native segment requires its selected uniform capture key")
    return size


_MAX_CACHED_QUERY_KEY_BYTES = 1024 * 1024


@lru_cache(maxsize=512)
def _cached_native_segment_query(cls, segment_kind, module_variant):
    # Only successful normal construction is retained. Full immutable strings
    # and the exact class remain in the key; no geometry is reduced.
    return cls(segment_kind, module_variant)


@lru_cache(maxsize=512)
def _cached_native_segment_shape(query):
    # The exact frozen query's hash/equality retain both complete public
    # fields. Keep only immutable scalar pairs; every caller receives a new dict.
    return tuple(query._to_shape_uncached().items())


@lru_cache(maxsize=128)
def _validated_native_segment_identity(cls, values, identity_items):
    query = _cached_native_segment_query(cls, *values)
    # Both sides contain normalized exact builtin str/int fields here.
    if dict(identity_items) != _coordinates(query.to_shape()):
        raise ValueError("native segment flat coordinates disagree with causal inputs")
    return query


def _coordinates(shape):
    return {name: value for name, value in shape.items() if name not in _WORK_FIELDS}


@dataclass(frozen=True, slots=True)
class _NativeSegmentRuntime:
    tp: int | None
    buffer_capacity: int | None
    buffer_device_matches: bool | None
    draft_capture_size: int | None
    target_capture_size: int | None
    target_attention_variant: str | None
    planner: int | None

    @property
    def tp_size(self):
        if self.tp is None:
            raise KeyError("tp_size")
        return self.tp


def _native_segment_runtime(data, native):
    draft, target = data["draft_capture_key"], data["target_capture_key"]
    return _NativeSegmentRuntime(
        native.get("tp_size"),
        data["buffer_capacity"],
        data["buffer_device_matches"],
        draft["size"] if draft is not None else None,
        target["size"] if target is not None else None,
        target["attention_variant"] if target is not None else None,
        data.get("verify_plan_cpu_max_seq_len"),
    )


@lru_cache(maxsize=64)
def _cached_native_segment_runtime(module_variant, native_json):
    # Retain only scalar metadata from the two complete immutable inputs. No
    # parsed request/sampling dictionaries, costs or reduced geometry are cached.
    return _native_segment_runtime(json.loads(module_variant), json.loads(native_json))


_RUNTIME_JSON_LOADS = json.loads
_RUNTIME_JSON_LOADS_CODE = json.loads.__code__


def _read_work_variant(
    native,
    schema_version,
    buffer_capacity,
    buffer_device_matches,
    draft_capture_key,
    target_capture_key,
    verify_plan_cpu_max_seq_len,
):
    return _canonical(
        dict(
            schema_version=schema_version,
            native_forward_input=native.to_dict(),
            draft_read_extent_tokens=native_draft_read_extent(native)
            if native.phase == "decode"
            else None,
            buffer_capacity=buffer_capacity,
            buffer_device_matches=buffer_device_matches,
            draft_capture_key=draft_capture_key,
            target_capture_key=target_capture_key,
            verify_plan_cpu_max_seq_len=verify_plan_cpu_max_seq_len,
        )
    )


@lru_cache(maxsize=64)
def _cached_read_work_variant(
    native,
    schema_version,
    buffer_capacity,
    buffer_device_matches,
    draft_key_json,
    target_key_json,
    verify_plan_cpu_max_seq_len,
):
    return _read_work_variant(
        native,
        schema_version,
        buffer_capacity,
        buffer_device_matches,
        json.loads(draft_key_json),
        json.loads(target_key_json),
        verify_plan_cpu_max_seq_len,
    )


_READ_WORK_NATIVE_API = (
    NativeForwardInput.to_dict,
    NativeForwardInput.phase.fget,
    NativeForwardInput.requests.fget,
    native_draft_read_extent,
)
_READ_WORK_NATIVE_CODES = tuple(method.__code__ for method in _READ_WORK_NATIVE_API)


def _standard_capture_key(value):
    return value is None or (
        type(value) is dict
        and len(value) <= 8
        and all(type(k) is str and len(k) <= 256 for k in value)
        and all(
            v is None or type(v) is int or type(v) is str and len(v) <= 256
            for v in value.values()
        )
    )


def _parse_native_segment_payload(module_variant):
    data = json.loads(module_variant, object_pairs_hook=_unique)
    version = data.get("schema_version") if isinstance(data, dict) else None
    decode_fields = _decode_fields(version)
    if (
        not isinstance(data, dict)
        or type(version) is not int
        or version not in (1, 2, 3)
        or set(data) != {"schema_version", "native_forward_input"} | decode_fields
        or _canonical(data) != module_variant
    ):
        raise ValueError("native segment module_variant schema differs")
    native = NativeForwardInput.from_dict(data["native_forward_input"])
    nfi = native.to_dict()
    # The native forward input holds one of the layouts that have an identity; the
    # first payload version names TP2 work only.
    if nfi["schema_version"] != 2 or version == 1 and nfi["tp_size"] != 2:
        raise ValueError("native segment requires a schema2 input; payload 1 TP2 only")
    phase, batch = native.phase, len(native.requests)
    if not 1 <= batch <= (64 if version == 3 else 8):
        raise ValueError("native segment phase or versioned batch domain differs")
    recipe = nfi["sampling_recipe"]
    if (
        set(recipe) != {"per_attention_dp"}
        or not isinstance(recipe["per_attention_dp"], list)
        or len(recipe["per_attention_dp"]) != 1
        or not isinstance(recipe["per_attention_dp"][0], list)
        or len(recipe["per_attention_dp"][0]) != batch
        or any(
            not isinstance(p, dict)
            or set(p) != SAMPLING_FIELDS
            or p["is_normalized"] is not True
            for p in recipe["per_attention_dp"][0]
        )
    ):
        raise ValueError("native segment requires complete ordered normalized sampling")
    if phase == "prefill":
        if any(data[k] is not None for k in decode_fields):
            raise ValueError(
                "prefill decode-only inputs must be explicitly inapplicable"
            )
        if version == 3 and batch <= 8:
            raise ValueError("native segment small unpadded work retains query schema2")
        return native, version
    history = data[
        "draft_history_tokens" if version == 1 else "draft_read_extent_tokens"
    ]
    if (
        not isinstance(history, list)
        or len(history) != batch
        or any(
            type(n) is not int or not 0 <= n <= min(128, request.prefix_len)
            for n, request in zip(history, native.requests, strict=True)
        )
        or type(data["buffer_capacity"]) is not int
        or data["buffer_capacity"] < 0
        or type(data["buffer_device_matches"]) is not bool
        or data["verify_plan_cpu_max_seq_len"] is not None
        and (
            type(data["verify_plan_cpu_max_seq_len"]) is not int
            or data["verify_plan_cpu_max_seq_len"] < 0
        )
    ):
        raise ValueError("native segment requires causal history/buffer/plan inputs")
    if version >= 2 and history != native_draft_read_extent(native):
        raise ValueError("native segment nominal draft read extent differs")
    draft_size = _capture(data["draft_capture_key"], batch, None, padding=version == 3)
    bound = nfi["groups"][0]["target_seq_len_upper_bound"]
    variant = (
        "candidate_unfiltered"
        if bound is not None and bound + 6 <= 16384
        else "candidate_filtered"
    )
    target_size = _capture(
        data["target_capture_key"], batch, variant, padding=version == 3
    )
    if draft_size != target_size:
        raise ValueError("native segment uniform role capture buckets differ")
    if version == 3 and batch <= 8 and draft_size == batch:
        raise ValueError("native segment small unpadded work retains query schema2")

    return native, version


@lru_cache(maxsize=64)
def _cached_native_segment_payload(module_variant):
    native, version = _parse_native_segment_payload(module_variant)
    return native.canonical_json, version


_PAYLOAD_NATIVE_API = (
    NativeForwardInput.from_dict.__func__,
    NativeForwardInput.to_dict,
    NativeForwardInput.__post_init__,
    NativeForwardInput.phase.fget,
    NativeForwardInput.requests.fget,
    _capture,
    _decode_fields,
    native_draft_read_extent,
)
_PAYLOAD_NATIVE_CODES = tuple(method.__code__ for method in _PAYLOAD_NATIVE_API)


@dataclass(frozen=True, slots=True)
class NativeSegmentQuery:
    """Exact causal inputs, never a worker outcome or reduced prefix anchor.

    Recognition is not measurement qualification.
    """

    segment_kind: str
    module_variant: str
    _native_input: NativeForwardInput = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.segment_kind) is not str or type(self.module_variant) is not str:
            raise ValueError(
                "native segment requires a segment kind and canonical input"
            )
        current_api = (
            getattr(NativeForwardInput.from_dict, "__func__", None),
            NativeForwardInput.to_dict,
            NativeForwardInput.__post_init__,
            getattr(NativeForwardInput.phase, "fget", None),
            getattr(NativeForwardInput.requests, "fget", None),
            _capture,
            _decode_fields,
            native_draft_read_extent,
        )
        if (
            type(self) is NativeSegmentQuery
            and current_api == _PAYLOAD_NATIVE_API
            and all(
                method.__code__ is code
                for method, code in zip(current_api, _PAYLOAD_NATIVE_CODES)
            )
            and len(self.module_variant) <= _MAX_CACHED_QUERY_KEY_BYTES
            and self.module_variant.isascii()
        ):
            canonical, version = _cached_native_segment_payload(self.module_variant)
            native = NativeForwardInput(canonical)
        else:
            native, version = _parse_native_segment_payload(self.module_variant)
        phase, batch = native.phase, len(native.requests)
        if self.segment_kind not in KINDS[phase] or not 1 <= batch <= (
            64 if version == 3 else 8
        ):
            raise ValueError("native segment phase or versioned batch domain differs")
        object.__setattr__(self, "_native_input", native)

    @classmethod
    def from_input(
        cls,
        *,
        segment_kind,
        native_forward_input,
        draft_history_tokens,
        buffer_capacity,
        buffer_device_matches,
        draft_capture_key,
        target_capture_key,
        verify_plan_cpu_max_seq_len,
    ):
        if type(native_forward_input) is not NativeForwardInput:
            raise TypeError("native segment requires the existing typed native input")
        return cls(
            segment_kind,
            _canonical(
                dict(
                    schema_version=1,
                    native_forward_input=native_forward_input.to_dict(),
                    draft_history_tokens=draft_history_tokens,
                    buffer_capacity=buffer_capacity,
                    buffer_device_matches=buffer_device_matches,
                    draft_capture_key=draft_capture_key,
                    target_capture_key=target_capture_key,
                    verify_plan_cpu_max_seq_len=verify_plan_cpu_max_seq_len,
                )
            ),
        )

    @property
    def native_input(self):
        return self._native_input

    def _runtime_coordinates(self, native=None):
        native = self.native_input if native is None else native
        if (
            type(self) is NativeSegmentQuery
            and type(native) is NativeForwardInput
            and NativeForwardInput.to_dict is _READ_WORK_NATIVE_API[0]
            and NativeForwardInput.to_dict.__code__ is _READ_WORK_NATIVE_CODES[0]
            and json.loads is _RUNTIME_JSON_LOADS
            and json.loads.__code__ is _RUNTIME_JSON_LOADS_CODE
            and len(self.module_variant) <= _MAX_CACHED_QUERY_KEY_BYTES
            and len(native.canonical_json) <= _MAX_CACHED_QUERY_KEY_BYTES
        ):
            return _cached_native_segment_runtime(
                self.module_variant, native.canonical_json
            )
        return _native_segment_runtime(
            json.loads(self.module_variant), native.to_dict()
        )

    def _num_tokens(self, native=None, runtime=None):
        native = self.native_input if native is None else native
        runtime = self._runtime_coordinates(native) if runtime is None else runtime
        return (
            5 * runtime.draft_capture_size
            if self.segment_kind == "decode_proposal"
            else 6 * runtime.target_capture_size
            if self.segment_kind == "decode_target"
            else sum(r.extend_len for r in native.requests)
        )

    @classmethod
    def from_read_work(
        cls,
        *,
        segment_kind,
        native_forward_input,
        buffer_capacity,
        buffer_device_matches,
        draft_capture_key,
        target_capture_key,
        verify_plan_cpu_max_seq_len,
    ):
        """Version2 derives read work; legacy version1 history stays unchanged."""
        return cls._from_read_work(
            schema_version=2,
            segment_kind=segment_kind,
            native_forward_input=native_forward_input,
            buffer_capacity=buffer_capacity,
            buffer_device_matches=buffer_device_matches,
            draft_capture_key=draft_capture_key,
            target_capture_key=target_capture_key,
            verify_plan_cpu_max_seq_len=verify_plan_cpu_max_seq_len,
        )

    @classmethod
    def from_graph_work(cls, **kwargs):
        """Use schema3 only for large or padded work; preserve existing keys."""
        native = kwargs.get("native_forward_input")
        if type(native) is not NativeForwardInput:
            raise TypeError("native segment requires the existing typed native input")
        batch = len(native.requests)
        padded = native.phase == "decode" and any(
            isinstance(kwargs.get(name), Mapping) and kwargs[name].get("size") != batch
            for name in ("draft_capture_key", "target_capture_key")
        )
        return cls._from_read_work(
            schema_version=3 if batch > 8 or padded else 2, **kwargs
        )

    @classmethod
    def _from_read_work(
        cls,
        *,
        schema_version,
        segment_kind,
        native_forward_input,
        buffer_capacity,
        buffer_device_matches,
        draft_capture_key,
        target_capture_key,
        verify_plan_cpu_max_seq_len,
    ):
        if type(native_forward_input) is not NativeForwardInput:
            raise TypeError("native segment requires the existing typed native input")
        current_api = (
            NativeForwardInput.to_dict,
            getattr(NativeForwardInput.phase, "fget", None),
            getattr(NativeForwardInput.requests, "fget", None),
            native_draft_read_extent,
        )
        cacheable = (
            cls is NativeSegmentQuery
            and current_api == _READ_WORK_NATIVE_API
            and all(
                method.__code__ is code
                for method, code in zip(current_api, _READ_WORK_NATIVE_CODES)
            )
            and type(native_forward_input.canonical_json) is str
            and len(native_forward_input.canonical_json) <= _MAX_CACHED_QUERY_KEY_BYTES
            and native_forward_input.canonical_json.isascii()
            and type(schema_version) is int
            and type(buffer_capacity) in (int, type(None))
            and type(buffer_device_matches) in (bool, type(None))
            and type(verify_plan_cpu_max_seq_len) in (int, type(None))
            and _standard_capture_key(draft_capture_key)
            and _standard_capture_key(target_capture_key)
        )
        variant = (
            _cached_read_work_variant(
                native_forward_input,
                schema_version,
                buffer_capacity,
                buffer_device_matches,
                _canonical(draft_capture_key),
                _canonical(target_capture_key),
                verify_plan_cpu_max_seq_len,
            )
            if cacheable
            else _read_work_variant(
                native_forward_input,
                schema_version,
                buffer_capacity,
                buffer_device_matches,
                draft_capture_key,
                target_capture_key,
                verify_plan_cpu_max_seq_len,
            )
        )
        values = (segment_kind, variant)
        if (
            cls is NativeSegmentQuery
            and all(type(value) is str and value.isascii() for value in values)
            and sum(map(len, values)) <= _MAX_CACHED_QUERY_KEY_BYTES
        ):
            return _cached_native_segment_query(cls, *values)
        return cls(*values)

    def to_shape(self):
        values = (self.segment_kind, self.module_variant)
        if (
            type(self) is NativeSegmentQuery
            and all(type(value) is str and value.isascii() for value in values)
            and sum(map(len, values)) <= _MAX_CACHED_QUERY_KEY_BYTES
        ):
            return dict(_cached_native_segment_shape(self))
        return self._to_shape_uncached()

    def _to_shape_uncached(self):
        native = self.native_input
        runtime = self._runtime_coordinates(native)
        summary = summarize_extend_batch(ExtendBatchShape("EXTEND", native.requests))
        shape = dict(
            model_path=MODEL,
            segment_kind=self.segment_kind,
            exec_mode="cuda_graph"
            if self.segment_kind in {"decode_proposal", "decode_target"}
            else "eager",
        )
        if native.phase == "decode":
            shape["target_attention_variant"] = runtime.target_attention_variant
        shape.update(
            tp_size=runtime.tp_size,
            phase=native.phase,
            batch_size=summary.batch_size,
            prefix_len=summary.representative_prefix_len,
            num_tokens=summary.total_extend_tokens,
            module_variant=self.module_variant,
        )
        return shape

    @classmethod
    def from_shape(cls, shape: Mapping):
        spec = spec_by_plan_op(OP)
        if (
            not isinstance(shape, Mapping)
            or set(shape)
            - {f.name for f in spec.plan_fields}
            - {*_WORK_FIELDS, "kernel_source", "quant"}
            or shape.get("kernel_source", "sglang") != "sglang"
            or shape.get("quant", "fp4") != "fp4"
        ):
            raise ValueError("native segment shape differs from its SGLang identity")
        identity = spec.plan_identity(shape)
        values = (identity["segment_kind"], shape.get("module_variant"))
        cacheable = (
            cls is NativeSegmentQuery
            and type(shape) is dict
            and all(
                type(shape.get(name)) is str
                for name in ("segment_kind", "module_variant")
            )
            and all(type(value) is str and value.isascii() for value in values)
            and sum(map(len, values)) <= _MAX_CACHED_QUERY_KEY_BYTES
        )
        if cacheable and all(type(v) in (str, int) for v in identity.values()):
            # Validation is cached only after normalization and unknown-field
            # rejection. Every flat coordinate remains in this immutable key;
            # mutating batch, padding or variant cannot reuse a success.
            return _validated_native_segment_identity(
                cls, values, tuple(identity.items())
            )
        query = cls(*values)
        if _canonical(identity) != _canonical(_coordinates(query.to_shape())):
            raise ValueError(
                "native segment flat coordinates disagree with causal inputs"
            )
        return query
