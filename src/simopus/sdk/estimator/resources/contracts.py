"""Pure-Python model storage and declared memory-budget contracts."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from simopus.schema import (
    SimOpusError,
    SchemaValidationError,
    require_exact_fields,
    require_schema_version,
)

_DTYPE_BYTES = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "uint16": 2,
    "int16": 2,
    "uint32": 4,
    "int32": 4,
    "uint64": 8,
    "int64": 8,
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "fp8": 1,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
}
_FP8_DTYPES = frozenset(
    name for name in _DTYPE_BYTES if name.startswith(("fp8", "float8"))
)
_SCALE_DTYPES = frozenset({"uint8", "float16", "bfloat16", "float32", "float64"})
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class ResourceError(SimOpusError, ValueError):
    """Resource failure with a stable code and structured details."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message, details=details)
        self.code = code


def _invalid(message: str, **details: Any) -> ResourceError:
    return ResourceError("invalid_resource_contract", message, **details)


def _integer(value: Any, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise _invalid(f"{name} must be an integer >= {minimum}", field=name)


def _string(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise _invalid(f"{name} must be a nonempty trimmed string", field=name)


def _shape(value: Any, name: str, *, empty: bool = False) -> tuple[int, ...]:
    if not isinstance(value, (tuple, list)) or (not value and not empty):
        raise _invalid(f"{name} must be a nonempty shape", field=name)
    for dimension in value:
        _integer(dimension, name, 1)
    return tuple(value)


def _values(value: Any, name: str, item_type: type) -> tuple:
    if not isinstance(value, (tuple, list)) or any(
        not isinstance(item, item_type) for item in value
    ):
        raise _invalid(f"{name} must contain {item_type.__name__} values", field=name)
    return tuple(value)


def _revision(value: Any, name: str) -> None:
    if value is not None and (
        not isinstance(value, str) or not _COMMIT.fullmatch(value)
    ):
        raise _invalid(f"{name} must be null or a full lowercase commit", field=name)


def _payload(cls, data: Any, *, optional: Mapping[str, Any] | None = None) -> dict:
    optional = optional or {}
    try:
        require_schema_version(data, contract=cls.__name__, expected=1)
        if any(not isinstance(key, str) for key in data):
            raise _invalid("resource payload field names must be strings")
        require_exact_fields(
            data,
            contract=cls.__name__,
            required={"schema_version", *(field.name for field in fields(cls))}
            - optional.keys(),
            optional=set(optional),
        )
    except SchemaValidationError as error:
        raise _invalid(str(error), **error.details) from error
    return {
        **optional,
        **{key: value for key, value in data.items() if key != "schema_version"},
    }


def _encode(value: Any) -> Any:
    if isinstance(value, _Contract):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    return value


class _Contract:
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            **{
                field.name: _encode(getattr(self, field.name)) for field in fields(self)
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]):
        return cls(**_payload(cls, data))


@dataclass(frozen=True, slots=True)
class ResourceTopology(_Contract):
    tp_size: int = 1
    ep_size: int = 1
    pp_size: int = 1

    def __post_init__(self) -> None:
        for name in ("tp_size", "ep_size", "pp_size"):
            _integer(getattr(self, name), name, 1)
        if self.tp_size % self.ep_size:
            raise _invalid("tp_size must be divisible by ep_size")

    @property
    def num_ranks(self) -> int:
        return self.tp_size * self.pp_size


@dataclass(frozen=True, slots=True)
class ResourceBuildOptions(_Contract):
    """Explicit loaded-pool realization; slot counts exclude allocator padding."""

    cache_layout: str = "raw"
    state_slots: int | None = None
    max_running_requests: int | None = None
    swa_token_capacity: int | None = None
    state_dtype: str = "float32"
    language_model_only: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.cache_layout, str) or self.cache_layout not in {
            "raw",
            "dsa_scaled_fp8",
            "v4_paged_fp8",
            "v41_paged_fp8",
        }:
            raise ResourceError("resource_storage_unsupported", "unknown cache layout")
        for name in ("state_slots", "max_running_requests", "swa_token_capacity"):
            value = getattr(self, name)
            if value is not None:
                _integer(value, name, 1)
        if not isinstance(self.state_dtype, str) or self.state_dtype not in {
            "float32",
            "bfloat16",
            "float16",
        }:
            raise ResourceError("resource_storage_unsupported", "unknown state dtype")
        if type(self.language_model_only) is not bool:
            raise _invalid("language_model_only must be boolean")


@dataclass(frozen=True, slots=True)
class TensorStorage(_Contract):
    format: str
    data_dtype: str
    block_shape: tuple[int, ...] = ()
    scale_dtype: str | None = None

    def __post_init__(self) -> None:
        _string(self.format, "format")
        _string(self.data_dtype, "data_dtype")
        if self.scale_dtype is not None:
            _string(self.scale_dtype, "scale_dtype")
        if self.format not in {
            "plain",
            "fp8_block",
            "fp8_tensor",
            "mxfp4_group",
        } or self.data_dtype not in {*_DTYPE_BYTES, "fp4"}:
            raise ResourceError(
                "resource_storage_unsupported", "unsupported tensor storage"
            )
        object.__setattr__(
            self, "block_shape", _shape(self.block_shape, "block_shape", empty=True)
        )
        if self.format == "mxfp4_group":
            if (
                self.data_dtype != "fp4"
                or self.block_shape != (1, 32)
                or self.scale_dtype != "uint8"
            ):
                raise ResourceError(
                    "resource_storage_unsupported",
                    "MXFP4 requires packed FP4 and group32 uint8 scales",
                )
        elif self.format == "plain":
            if self.data_dtype == "fp4":
                raise _invalid("FP4 requires an explicit packing recipe")
            if self.block_shape or self.scale_dtype is not None:
                raise _invalid("plain storage cannot declare quantization scales")
        else:
            if (
                self.data_dtype not in _FP8_DTYPES
                or self.scale_dtype not in _SCALE_DTYPES
            ):
                raise ResourceError(
                    "resource_storage_unsupported",
                    "FP8 storage requires explicit FP8 data and scale dtype",
                )
            if self.format == "fp8_block" and len(self.block_shape) != 2:
                raise _invalid(
                    "FP8 block storage requires a two-dimensional block_shape"
                )
            if self.format == "fp8_tensor" and self.block_shape:
                raise _invalid("FP8 tensor storage cannot declare a block_shape")

    def byte_counts(self, local_shape: tuple[int, ...]) -> tuple[int, int]:
        shape = _shape(local_shape, "local_shape")
        if self.format == "mxfp4_group":
            if len(shape) < 2 or shape[-1] % 32:
                raise _invalid("MXFP4 local matrix columns must be divisible by 32")
            elements = math.prod(shape)
            return elements // 2, elements // 32
        data_bytes = math.prod(shape) * _DTYPE_BYTES[self.data_dtype]
        if self.format == "plain":
            return data_bytes, 0
        if len(shape) < 2:
            raise _invalid("FP8 storage requires matrix dimensions")
        matrices = math.prod(shape[:-2])
        if self.format == "fp8_block":
            rows, columns = shape[-2:]
            block_rows, block_columns = self.block_shape
            scales = (
                matrices
                * ((rows + block_rows - 1) // block_rows)
                * ((columns + block_columns - 1) // block_columns)
            )
        else:
            scales = matrices
        return data_bytes, scales * _DTYPE_BYTES[self.scale_dtype]

    def bytes_for_shape(self, local_shape: tuple[int, ...]) -> int:
        return sum(self.byte_counts(local_shape))


@dataclass(frozen=True, slots=True)
class TensorPlacement(_Contract):
    rank_id: int
    tp_rank: int
    pp_rank: int
    local_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in ("rank_id", "tp_rank", "pp_rank"):
            _integer(getattr(self, name), name)
        object.__setattr__(self, "local_shape", _shape(self.local_shape, "local_shape"))


@dataclass(frozen=True, slots=True)
class ResourceTensor(_Contract):
    name: str
    role: str
    global_shape: tuple[int, ...]
    storage: TensorStorage
    placements: tuple[TensorPlacement, ...]
    alias_group: str | None = None

    def __post_init__(self) -> None:
        _string(self.name, "name")
        _string(self.role, "role")
        object.__setattr__(
            self, "global_shape", _shape(self.global_shape, "global_shape")
        )
        if not isinstance(self.storage, TensorStorage):
            raise _invalid("storage must be a TensorStorage")
        placements = _values(self.placements, "placements", TensorPlacement)
        object.__setattr__(self, "placements", placements)
        if not placements or len(
            {placement.rank_id for placement in placements}
        ) != len(placements):
            raise _invalid("a tensor requires unique rank placements", tensor=self.name)
        for placement in placements:
            if len(placement.local_shape) != len(self.global_shape):
                raise _invalid(
                    "local and global tensor shape ranks differ", tensor=self.name
                )
            self.storage.byte_counts(placement.local_shape)
        if self.alias_group is not None:
            _string(self.alias_group, "alias_group")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResourceTensor:
        payload = _payload(cls, data)
        payload["storage"] = TensorStorage.from_dict(payload["storage"])
        placements = payload["placements"]
        if not isinstance(placements, (tuple, list)):
            raise _invalid("placements must be a sequence")
        payload["placements"] = tuple(
            TensorPlacement.from_dict(item) for item in placements
        )
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class CacheAllocation(_Contract):
    name: str
    layout: str
    rank_id: int
    bytes_per_block: int
    tokens_per_block: int
    fixed_bytes: int = 0

    def __post_init__(self) -> None:
        _string(self.name, "name")
        _string(self.layout, "layout")
        _integer(self.rank_id, "rank_id")
        _integer(self.bytes_per_block, "bytes_per_block")
        _integer(self.tokens_per_block, "tokens_per_block", 1)
        _integer(self.fixed_bytes, "fixed_bytes")


@dataclass(frozen=True, slots=True)
class ResourceProvenance(_Contract):
    config_source: str
    requested_revision: str | None
    verified_revision: str | None
    simopus_version: str
    simopus_revision: str | None
    layout_id: str

    def __post_init__(self) -> None:
        for name in (
            "config_source",
            "simopus_version",
            "layout_id",
        ):
            _string(getattr(self, name), name)
        if self.requested_revision is not None:
            _string(self.requested_revision, "requested_revision")
        _revision(self.verified_revision, "verified_revision")
        _revision(self.simopus_revision, "simopus_revision")
        if (
            self.requested_revision is not None
            and self.verified_revision is not None
            and self.requested_revision != self.verified_revision
        ):
            raise ResourceError(
                "resource_identity_mismatch",
                "the requested revision differs from the one the source metadata records",
            )


@dataclass(frozen=True, slots=True)
class RuntimeAllocation(_Contract):
    """Single-layer scratch coefficients, separate from resident storage."""

    rank_id: int
    activation_elements_per_token: int
    workspace_bytes_per_token: int
    logits_elements_per_token: int
    formula_id: str = "decoder_runtime_v1"
    persistent_elements_per_token: int = 0

    def __post_init__(self) -> None:
        for name in (
            "rank_id",
            "activation_elements_per_token",
            "workspace_bytes_per_token",
            "logits_elements_per_token",
            "persistent_elements_per_token",
        ):
            _integer(getattr(self, name), name)
        if self.formula_id != "decoder_runtime_v1":
            raise ResourceError("unsupported_runtime_memory", "unknown runtime formula")

    def to_dict(self) -> dict[str, Any]:
        payload = _Contract.to_dict(self)
        if not self.persistent_elements_per_token:
            payload.pop("persistent_elements_per_token")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeAllocation:
        return cls(**_payload(cls, data, optional={"persistent_elements_per_token": 0}))


@dataclass(frozen=True, slots=True)
class ModelResources(_Contract):
    model_id: str
    architecture: str
    family: str
    topology: ResourceTopology
    tensors: tuple[ResourceTensor, ...]
    cache_allocations: tuple[CacheAllocation, ...]
    provenance: ResourceProvenance
    scope: str = "decoder_backbone"
    runtime_allocations: tuple[RuntimeAllocation, ...] = ()

    def __post_init__(self) -> None:
        for name in ("model_id", "architecture", "family"):
            _string(getattr(self, name), name)
        if self.scope != "decoder_backbone":
            raise ResourceError(
                "resource_scope_unsupported",
                "unknown resident inventory scope",
            )
        if not isinstance(self.topology, ResourceTopology) or not isinstance(
            self.provenance, ResourceProvenance
        ):
            raise _invalid("topology and provenance must be resource contracts")
        tensors = _values(self.tensors, "tensors", ResourceTensor)
        caches = _values(self.cache_allocations, "cache_allocations", CacheAllocation)
        object.__setattr__(self, "tensors", tensors)
        object.__setattr__(self, "cache_allocations", caches)
        if len({tensor.name for tensor in tensors}) != len(tensors):
            raise _invalid("tensor names must be unique")
        aliases = {}
        for tensor in tensors:
            for placement in tensor.placements:
                if (
                    placement.tp_rank >= self.topology.tp_size
                    or placement.pp_rank >= self.topology.pp_size
                    or placement.rank_id
                    != placement.pp_rank * self.topology.tp_size + placement.tp_rank
                ):
                    raise _invalid(
                        "tensor rank placement does not match topology",
                        tensor=tensor.name,
                    )
                if tensor.alias_group is not None:
                    key = (placement.rank_id, tensor.alias_group)
                    identity = (placement.local_shape, tensor.storage)
                    if key in aliases and aliases[key] != identity:
                        raise _invalid(
                            "incompatible same-rank aliases",
                            alias_group=tensor.alias_group,
                        )
                    aliases[key] = identity
        cache_keys = set()
        for cache in caches:
            if cache.rank_id >= self.topology.num_ranks:
                raise _invalid("cache rank does not match topology")
            key = (cache.rank_id, cache.name)
            if key in cache_keys:
                raise _invalid("cache names must be unique within a rank")
            cache_keys.add(key)
        if {cache.rank_id for cache in caches} != set(range(self.topology.num_ranks)):
            raise _invalid("each rank requires a declared cache allocation")
        runtime = _values(
            self.runtime_allocations, "runtime_allocations", RuntimeAllocation
        )
        object.__setattr__(self, "runtime_allocations", runtime)
        if runtime and tuple(item.rank_id for item in runtime) != tuple(
            range(self.topology.num_ranks)
        ):
            raise _invalid("runtime allocations must be complete and ordered")

    def to_dict(self) -> dict[str, Any]:
        payload = _Contract.to_dict(self)
        if not self.runtime_allocations:
            payload.pop("runtime_allocations")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelResources:
        payload = _payload(cls, data, optional={"runtime_allocations": ()})
        payload["topology"] = ResourceTopology.from_dict(payload["topology"])
        payload["provenance"] = ResourceProvenance.from_dict(payload["provenance"])
        for name, item_type in (
            ("tensors", ResourceTensor),
            ("cache_allocations", CacheAllocation),
            ("runtime_allocations", RuntimeAllocation),
        ):
            if not isinstance(payload[name], (tuple, list)):
                raise _invalid(f"{name} must be a sequence")
            payload[name] = tuple(item_type.from_dict(item) for item in payload[name])
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class RuntimeMemoryPolicy(_Contract):
    """Bounds and overridable heuristic reserves for automatic KV sizing."""

    max_num_tokens: int
    max_logit_tokens: int | None = None
    activation_dtype: str = "bfloat16"
    framework_overhead_bytes: int = (14 * (1 << 30) + 9) // 10
    communication_overhead_bytes: int = 256 * (1 << 20)
    extra_overhead_bytes: int = 0
    cache_auxiliary_bytes_per_token: int = 0

    def __post_init__(self) -> None:
        _integer(self.max_num_tokens, "max_num_tokens", 1)
        if self.max_logit_tokens is not None:
            _integer(self.max_logit_tokens, "max_logit_tokens", 1)
            if self.max_logit_tokens > self.max_num_tokens:
                raise _invalid("max_logit_tokens cannot exceed max_num_tokens")
        if not isinstance(self.activation_dtype, str) or self.activation_dtype not in {
            "bfloat16",
            "float16",
            "float32",
        }:
            raise ResourceError(
                "unsupported_runtime_memory", "unsupported activation dtype"
            )
        for name in (
            "framework_overhead_bytes",
            "communication_overhead_bytes",
            "extra_overhead_bytes",
            "cache_auxiliary_bytes_per_token",
        ):
            _integer(getattr(self, name), name)

    def to_dict(self) -> dict[str, Any]:
        payload = _Contract.to_dict(self)
        if not self.cache_auxiliary_bytes_per_token:
            payload.pop("cache_auxiliary_bytes_per_token")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeMemoryPolicy:
        return cls(
            **_payload(cls, data, optional={"cache_auxiliary_bytes_per_token": 0})
        )


@dataclass(frozen=True, slots=True)
class RuntimeMemoryBreakdown(_Contract):
    activation_workspace_bytes: int
    communication_bytes: int
    framework_bytes: int
    extra_bytes: int
    formula_id: str = "decoder_runtime_v1"
    cache_auxiliary_bytes: int = 0

    def __post_init__(self) -> None:
        for name in (
            "activation_workspace_bytes",
            "communication_bytes",
            "framework_bytes",
            "extra_bytes",
            "cache_auxiliary_bytes",
        ):
            _integer(getattr(self, name), name)
        if self.formula_id not in ("decoder_runtime_v1", "decoder_runtime_v2"):
            raise ResourceError("unsupported_runtime_memory", "unknown runtime formula")
        if self.cache_auxiliary_bytes and self.formula_id != "decoder_runtime_v2":
            raise _invalid("cache auxiliary bytes require decoder_runtime_v2")

    def to_dict(self) -> dict[str, Any]:
        payload = _Contract.to_dict(self)
        if not self.cache_auxiliary_bytes:
            payload.pop("cache_auxiliary_bytes")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeMemoryBreakdown:
        return cls(**_payload(cls, data, optional={"cache_auxiliary_bytes": 0}))

    @property
    def total_bytes(self) -> int:
        return (
            self.activation_workspace_bytes
            + self.communication_bytes
            + self.framework_bytes
            + self.extra_bytes
            + self.cache_auxiliary_bytes
        )


@dataclass(frozen=True, slots=True)
class MemoryBudgetPolicy(_Contract):
    mem_fraction_static: float
    runtime_reserve_bytes: int | None = None
    runtime: RuntimeMemoryPolicy | None = None

    def __post_init__(self) -> None:
        value = self.mem_fraction_static
        if (
            type(value) not in (int, float)
            or not 0 < value <= 1
            or not math.isfinite(value)
        ):
            raise _invalid("mem_fraction_static must be finite and in (0, 1]")
        object.__setattr__(self, "mem_fraction_static", float(value))
        if (self.runtime_reserve_bytes is None) == (self.runtime is None):
            raise _invalid("choose explicit runtime_reserve_bytes or automatic runtime")
        if self.runtime is None:
            _integer(self.runtime_reserve_bytes, "runtime_reserve_bytes")
        elif not isinstance(self.runtime, RuntimeMemoryPolicy):
            raise _invalid("runtime must be a RuntimeMemoryPolicy")

    def to_dict(self) -> dict[str, Any]:
        payload = _Contract.to_dict(self)
        if self.runtime is None:
            payload.pop("runtime")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MemoryBudgetPolicy:
        payload = _payload(
            cls, data, optional={"runtime": None, "runtime_reserve_bytes": None}
        )
        if payload["runtime"] is not None:
            payload["runtime"] = RuntimeMemoryPolicy.from_dict(payload["runtime"])
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class TensorMemoryBreakdown(_Contract):
    name: str
    role: str
    local_shape: tuple[int, ...]
    data_bytes: int
    metadata_bytes: int
    alias_of: str | None = None

    def __post_init__(self) -> None:
        _string(self.name, "name")
        _string(self.role, "role")
        object.__setattr__(self, "local_shape", _shape(self.local_shape, "local_shape"))
        _integer(self.data_bytes, "data_bytes")
        _integer(self.metadata_bytes, "metadata_bytes")
        if self.alias_of is not None:
            _string(self.alias_of, "alias_of")
            if self.data_bytes or self.metadata_bytes:
                raise _invalid("aliases cannot be charged twice")


@dataclass(frozen=True, slots=True)
class RankMemoryBudget(_Contract):
    rank_id: int
    tp_rank: int
    pp_rank: int
    device_capacity_bytes: int
    static_budget_bytes: int
    resident_data_bytes: int
    resident_metadata_bytes: int
    runtime_reserve_bytes: int
    fixed_cache_bytes: int
    available_cache_bytes: int
    max_cache_tokens: int | None
    tensors: tuple[TensorMemoryBreakdown, ...]
    runtime_memory: RuntimeMemoryBreakdown | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            if field.name not in {"tensors", "runtime_memory", "max_cache_tokens"}:
                _integer(
                    getattr(self, field.name),
                    field.name,
                    1 if field.name == "device_capacity_bytes" else 0,
                )
        if self.max_cache_tokens is not None:
            _integer(self.max_cache_tokens, "max_cache_tokens")
        elif self.budget_shortfall_bytes:
            raise _invalid(
                "an over-budget stage cannot have unconstrained token capacity"
            )
        tensors = _values(self.tensors, "tensors", TensorMemoryBreakdown)
        object.__setattr__(self, "tensors", tensors)
        if self.runtime_memory is not None and (
            not isinstance(self.runtime_memory, RuntimeMemoryBreakdown)
            or self.runtime_memory.total_bytes != self.runtime_reserve_bytes
        ):
            raise _invalid("runtime breakdown does not match reserve")
        if self.static_budget_bytes > self.device_capacity_bytes:
            raise _invalid("static budget exceeds device capacity")
        ledger = {tensor.name: tensor for tensor in tensors}
        if len(ledger) != len(tensors):
            raise _invalid("tensor breakdown names must be unique")
        for tensor in tensors:
            if tensor.alias_of is not None:
                original = ledger.get(tensor.alias_of)
                if (
                    original is None
                    or original.alias_of is not None
                    or original.local_shape != tensor.local_shape
                ):
                    raise _invalid("tensor breakdown contains an incompatible alias")
        if self.resident_data_bytes != sum(
            tensor.data_bytes for tensor in tensors
        ) or self.resident_metadata_bytes != sum(
            tensor.metadata_bytes for tensor in tensors
        ):
            raise _invalid("resident bytes do not match tensor breakdown")
        available = max(
            0,
            self.static_budget_bytes
            - self.resident_bytes
            - self.runtime_reserve_bytes
            - self.fixed_cache_bytes,
        )
        if self.available_cache_bytes != available:
            raise _invalid("available cache bytes do not match budget charges")

    @property
    def resident_bytes(self) -> int:
        return self.resident_data_bytes + self.resident_metadata_bytes

    @property
    def budget_shortfall_bytes(self) -> int:
        return max(
            0,
            self.resident_bytes
            + self.runtime_reserve_bytes
            + self.fixed_cache_bytes
            - self.static_budget_bytes,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RankMemoryBudget:
        payload = _payload(cls, data, optional={"runtime_memory": None})
        if not isinstance(payload["tensors"], (tuple, list)):
            raise _invalid("tensor breakdown must be a sequence")
        payload["tensors"] = tuple(
            TensorMemoryBreakdown.from_dict(item) for item in payload["tensors"]
        )
        if payload["runtime_memory"] is not None:
            payload["runtime_memory"] = RuntimeMemoryBreakdown.from_dict(
                payload["runtime_memory"]
            )
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        payload = _Contract.to_dict(self)
        if self.runtime_memory is None:
            payload.pop("runtime_memory")
        return payload


@dataclass(frozen=True, slots=True)
class MemoryBudgetEstimate(_Contract):
    policy: MemoryBudgetPolicy
    ranks: tuple[RankMemoryBudget, ...]
    max_cache_tokens: int
    limiting_ranks: tuple[int, ...]
    status: str

    def __post_init__(self) -> None:
        if not isinstance(self.policy, MemoryBudgetPolicy):
            raise _invalid("policy must be a MemoryBudgetPolicy")
        ranks = _values(self.ranks, "ranks", RankMemoryBudget)
        object.__setattr__(self, "ranks", ranks)
        if not ranks or tuple(rank.rank_id for rank in ranks) != tuple(
            range(len(ranks))
        ):
            raise _invalid("rank budgets must be complete and ordered")
        _integer(self.max_cache_tokens, "max_cache_tokens")
        limiting = _values(self.limiting_ranks, "limiting_ranks", int)
        for rank_id in limiting:
            _integer(rank_id, "limiting_ranks")
        object.__setattr__(self, "limiting_ranks", limiting)
        bounded = [
            rank.max_cache_tokens for rank in ranks if rank.max_cache_tokens is not None
        ]
        if not bounded:
            raise _invalid("an estimate requires at least one token-constrained stage")
        minimum = min(bounded)
        if minimum != self.max_cache_tokens or limiting != tuple(
            rank.rank_id for rank in ranks if rank.max_cache_tokens == minimum
        ):
            raise _invalid(
                "replica capacity or limiting ranks do not match rank budgets"
            )
        status = (
            "over_budget"
            if any(rank.budget_shortfall_bytes for rank in ranks)
            else "fits_declared_budget"
        )
        explicit = self.policy.runtime is None
        if self.status != status or any(
            (rank.runtime_memory is None) != explicit
            or (
                explicit
                and rank.runtime_reserve_bytes != self.policy.runtime_reserve_bytes
            )
            for rank in ranks
        ):
            raise _invalid("estimate status or reserve does not match declared budgets")

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, resources: ModelResources
    ) -> MemoryBudgetEstimate:
        from simopus.sdk.estimator.resources.estimate import estimate_memory_budget

        payload = _payload(cls, data)
        payload["policy"] = MemoryBudgetPolicy.from_dict(payload["policy"])
        if not isinstance(payload["ranks"], (tuple, list)):
            raise _invalid("ranks must be a sequence")
        payload["ranks"] = tuple(
            RankMemoryBudget.from_dict(item) for item in payload["ranks"]
        )
        result = cls(**payload)
        expected = estimate_memory_budget(
            resources,
            device_capacity_bytes=tuple(
                rank.device_capacity_bytes for rank in result.ranks
            ),
            policy=result.policy,
        )
        if result.to_dict() != expected.to_dict():
            raise _invalid("memory-budget estimate differs from declared resources")
        return result
