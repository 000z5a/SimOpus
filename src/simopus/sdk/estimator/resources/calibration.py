"""Strict JSON memory calibration, independent of PerfDB and GPU imports."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from simopus.utils.serialization import canonical_json_bytes
from simopus.sdk.contracts.run_identity import RunIdentity
from simopus.schema import MEMORY_CALIBRATION_SCHEMA_VERSION
from simopus.sdk.estimator.resources.contracts import (
    MemoryBudgetPolicy,
    ModelResources,
    ResourceError,
    ResourceTopology,
)
from simopus.sdk.estimator.resources.estimate import estimate_memory_budget

_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_DOMAIN_FIELDS = {
    "execution_mode",
    "min_cache_tokens",
    "max_cache_tokens",
    "max_context_tokens",
    "max_running_requests",
    "graph_config",
}
_SAMPLE_FIELDS = {
    "sample_id",
    "rank_id",
    "cache_tokens",
    "observed_peak_bytes",
    "peak_method",
    "cache_bytes",
    "inventory_verified",
}
_PROFILE_FIELDS = {
    "schema_version",
    "profile_id",
    "model_id",
    "model_revision",
    "topology",
    "layout_id",
    "target_runtime",
    "domain",
    "base_policy",
    "source_run",
    "rank_accounting",
    "samples",
    "margin_bytes",
    "derived_extra_bytes",
}
_PEAK_METHODS = frozenset({"allocator_peak_plus_sampled_non_torch"})


def _invalid(message: str) -> ResourceError:
    return ResourceError("invalid_memory_calibration", message)


def _exact(value: Any, fields: set[str], label: str) -> dict:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise _invalid(f"{label} must contain exactly {sorted(fields)}")
    return dict(value)


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise _invalid(f"{label} must be an integer >= {minimum}")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise _invalid(f"{label} must be a nonempty trimmed string")
    return value


def _json_value(value: Any) -> Any:
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise _invalid("JSON object keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    if type(value) is list:
        return [_json_value(item) for item in value]
    raise _invalid("calibration identities must contain only finite JSON values")


def _runtime(value: Any) -> dict:
    if not isinstance(value, Mapping) or not value:
        raise _invalid("target_runtime must be a nonempty JSON object")
    return _json_value(value)


def _domain(value: Any) -> dict:
    result = _exact(value, _DOMAIN_FIELDS, "domain")
    mode = _string(result["execution_mode"], "execution_mode")
    if mode not in {"eager", "cuda_graph"}:
        raise _invalid("execution_mode must be eager or cuda_graph")
    for key in ("min_cache_tokens", "max_cache_tokens"):
        _integer(result[key], key)
    if result["min_cache_tokens"] > result["max_cache_tokens"]:
        raise _invalid("cache domain is reversed")
    for key in ("max_context_tokens", "max_running_requests"):
        _integer(result[key], key, 1)
    graph = result["graph_config"]
    if mode == "eager":
        if graph is not None:
            raise _invalid("eager domain requires null graph_config")
    elif not isinstance(graph, Mapping) or not graph:
        raise _invalid("cuda_graph domain requires a nonempty graph_config object")
    else:
        result["graph_config"] = _json_value(graph)
    return result


def _base_policy(value: Any) -> MemoryBudgetPolicy:
    policy = (
        value
        if isinstance(value, MemoryBudgetPolicy)
        else MemoryBudgetPolicy.from_dict(value)
    )
    if policy.runtime is None or policy.runtime.extra_overhead_bytes != 0:
        raise _invalid("base_policy must use automatic runtime with extra=0")
    if policy.runtime.cache_auxiliary_bytes_per_token:
        raise _invalid(
            "memory calibration schema v1 cannot use capacity-dependent cache auxiliary bytes"
        )
    return policy


def _rank_accounting(resources: ModelResources, policy: MemoryBudgetPolicy) -> list:
    # Capacity does not affect resident or runtime accounting. No device-capacity
    # claim is made by this internal ledger calculation.
    budget = estimate_memory_budget(resources, device_capacity_bytes=1, policy=policy)
    return [
        {
            "rank_id": rank.rank_id,
            "resident_bytes": rank.resident_bytes,
            "runtime_bytes": rank.runtime_reserve_bytes,
        }
        for rank in budget.ranks
    ]


def _cache_bytes(resources: ModelResources, rank_id: int, tokens: int) -> int:
    caches = [item for item in resources.cache_allocations if item.rank_id == rank_id]
    alignment = math.lcm(*(item.tokens_per_block for item in caches))
    if tokens % alignment:
        raise _invalid("sample cache_tokens must follow allocator block alignment")
    return sum(
        item.fixed_bytes + tokens // item.tokens_per_block * item.bytes_per_block
        for item in caches
    )


def _validate_samples(
    value: Any,
    *,
    domain: Mapping,
    rank_accounting: Sequence[Mapping],
    resources: ModelResources | None = None,
) -> list:
    if not isinstance(value, (list, tuple)) or not value:
        raise _invalid("samples must be a nonempty sequence")
    ranks = set(range(len(rank_accounting)))
    groups: dict[str, dict[int, int]] = {}
    samples = []
    for raw in value:
        sample = _exact(raw, _SAMPLE_FIELDS, "sample")
        sample_id = _string(sample["sample_id"], "sample_id")
        rank_id = _integer(sample["rank_id"], "rank_id")
        if rank_id not in ranks:
            raise _invalid("sample rank_id is outside topology")
        tokens = _integer(sample["cache_tokens"], "cache_tokens")
        if not domain["min_cache_tokens"] <= tokens <= domain["max_cache_tokens"]:
            raise _invalid("sample cache_tokens is outside declared domain")
        cache = _integer(sample["cache_bytes"], "cache_bytes")
        peak = _integer(sample["observed_peak_bytes"], "observed_peak_bytes")
        if peak < rank_accounting[rank_id]["resident_bytes"] + cache:
            raise _invalid(
                "observed peak is smaller than resident inventory plus cache"
            )
        if _string(sample["peak_method"], "peak_method") not in _PEAK_METHODS:
            raise _invalid("unsupported memory peak method")
        if sample["inventory_verified"] is not True:
            raise _invalid("each sample requires verified resident/cache inventory")
        group = groups.setdefault(sample_id, {})
        if rank_id in group:
            raise _invalid("duplicate sample_id/rank_id")
        group[rank_id] = tokens
        if resources is not None and cache != _cache_bytes(resources, rank_id, tokens):
            raise _invalid(
                "sample cache_bytes disagrees with declared complete cache pools"
            )
        samples.append(sample)
    if any(
        set(group) != ranks or len(set(group.values())) != 1
        for group in groups.values()
    ):
        raise _invalid("every sample_id must cover every rank at one cache capacity")
    observed = {item["cache_tokens"] for item in samples}
    if (
        min(observed) != domain["min_cache_tokens"]
        or max(observed) != domain["max_cache_tokens"]
    ):
        raise _invalid("samples must cover both declared cache-domain endpoints")
    return sorted(samples, key=lambda item: (item["sample_id"], item["rank_id"]))


def _extra(samples: Sequence[Mapping], ranks: Sequence[Mapping], margin: int) -> int:
    return (
        max(
            0,
            max(
                sample["observed_peak_bytes"]
                - ranks[sample["rank_id"]]["resident_bytes"]
                - sample["cache_bytes"]
                - ranks[sample["rank_id"]]["runtime_bytes"]
                for sample in samples
            ),
        )
        + margin
    )


def _validate_profile(value: Any) -> dict:
    body = _exact(value, _PROFILE_FIELDS, "profile")
    if (
        type(body["schema_version"]) is not int
        or body["schema_version"] != MEMORY_CALIBRATION_SCHEMA_VERSION
    ):
        raise _invalid(
            f"memory calibration schema_version must be {MEMORY_CALIBRATION_SCHEMA_VERSION}"
        )
    _string(body["profile_id"], "profile_id")
    _string(body["model_id"], "model_id")
    revision = body["model_revision"]
    if revision is not None and (
        not isinstance(revision, str) or not _COMMIT.fullmatch(revision)
    ):
        raise _invalid("model_revision must be null or a full lowercase commit")
    _string(body["layout_id"], "layout_id")
    topology = ResourceTopology.from_dict(body["topology"])
    body["topology"] = topology.to_dict()
    body["target_runtime"] = _runtime(body["target_runtime"])
    body["domain"] = _domain(body["domain"])
    body["base_policy"] = _base_policy(body["base_policy"]).to_dict()
    try:
        run = RunIdentity.from_dict(body["source_run"])
    except ValueError as error:
        raise _invalid(f"invalid source_run: {error}") from error
    if run.status != "passed" or any(
        check.status == "failed" for check in (*run.pre_checks, *run.post_checks)
    ):
        raise _invalid("source_run must have passed without failed checks")
    if run.gpu.count != topology.num_ranks:
        raise _invalid("source_run GPU count does not match resource topology")
    body["source_run"] = run.to_dict()
    rows = body["rank_accounting"]
    if not isinstance(rows, (list, tuple)) or len(rows) != topology.num_ranks:
        raise _invalid("rank_accounting must be complete")
    ranks = []
    for index, row in enumerate(rows):
        row = _exact(
            row, {"rank_id", "resident_bytes", "runtime_bytes"}, "rank_accounting"
        )
        if _integer(row["rank_id"], "rank_id") != index:
            raise _invalid("rank_accounting must be ordered")
        for key in ("resident_bytes", "runtime_bytes"):
            _integer(row[key], key)
        ranks.append(row)
    body["rank_accounting"] = ranks
    body["samples"] = _validate_samples(
        body["samples"], domain=body["domain"], rank_accounting=ranks
    )
    margin = _integer(body["margin_bytes"], "margin_bytes")
    derived = _integer(body["derived_extra_bytes"], "derived_extra_bytes")
    if derived != _extra(body["samples"], ranks, margin):
        raise _invalid("derived_extra_bytes does not match observed residuals")
    return body


@dataclass(frozen=True, slots=True, init=False)
class MemoryCalibrationProfile:
    """Immutable canonical JSON; accessors return fresh values, never mutable state."""

    _encoded: bytes

    def __init__(self, payload: Mapping[str, Any]) -> None:
        object.__setattr__(
            self, "_encoded", canonical_json_bytes(_validate_profile(payload))
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MemoryCalibrationProfile:
        return cls(payload)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._encoded)

    @property
    def profile_id(self) -> str:
        return self.to_dict()["profile_id"]

    @property
    def derived_extra_bytes(self) -> int:
        return self.to_dict()["derived_extra_bytes"]


def build_memory_calibration_profile(
    resources: ModelResources,
    *,
    profile_id: str,
    target_runtime: Mapping[str, Any],
    domain: Mapping[str, Any],
    base_policy: MemoryBudgetPolicy,
    source_run: RunIdentity,
    samples: Sequence[Mapping],
    margin_bytes: int,
) -> MemoryCalibrationProfile:
    """Derive one global extra allowance from verified, bounded observations.

    ``profile_id`` is the name the caller gives the profile; it is unique within
    a calibration document and selects the profile on load.
    """
    if not isinstance(resources, ModelResources):
        raise _invalid("resources must be ModelResources")
    policy = _base_policy(base_policy)
    if not isinstance(source_run, RunIdentity):
        raise _invalid("source_run must be RunIdentity")
    bounds = _domain(domain)
    ranks = _rank_accounting(resources, policy)
    observations = _validate_samples(
        samples, domain=bounds, rank_accounting=ranks, resources=resources
    )
    margin = _integer(margin_bytes, "margin_bytes")
    body = {
        "schema_version": MEMORY_CALIBRATION_SCHEMA_VERSION,
        "profile_id": profile_id,
        "model_id": resources.model_id,
        "model_revision": resources.provenance.verified_revision,
        "topology": resources.topology.to_dict(),
        "layout_id": resources.provenance.layout_id,
        "target_runtime": _runtime(target_runtime),
        "domain": bounds,
        "base_policy": policy.to_dict(),
        "source_run": source_run.to_dict(),
        "rank_accounting": ranks,
        "samples": observations,
        "margin_bytes": margin,
        "derived_extra_bytes": _extra(observations, ranks, margin),
    }
    return MemoryCalibrationProfile(body)


def _document(value: Any) -> dict:
    document = _exact(
        value, {"schema_version", "profiles"}, "memory calibration document"
    )
    if (
        type(document["schema_version"]) is not int
        or document["schema_version"] != MEMORY_CALIBRATION_SCHEMA_VERSION
    ):
        raise _invalid(
            f"memory calibration document schema_version must be {MEMORY_CALIBRATION_SCHEMA_VERSION}"
        )
    if type(document["profiles"]) is not list:
        raise _invalid("profiles must be a list")
    profiles = [
        MemoryCalibrationProfile.from_dict(item).to_dict()
        for item in document["profiles"]
    ]
    ids = [item["profile_id"] for item in profiles]
    if len(set(ids)) != len(ids):
        raise _invalid("duplicate memory calibration profile_id")
    return {"schema_version": MEMORY_CALIBRATION_SCHEMA_VERSION, "profiles": profiles}


def validate_memory_calibration_document(payload: Mapping[str, Any]) -> dict:
    """Validate the complete envelope and return independent canonical values."""
    return _document(payload)


def append_memory_calibration(existing: Mapping, incoming: Mapping) -> dict:
    """Append complete profiles without replacing any existing observation."""
    old = _document(existing)
    new = _document(incoming)
    profiles = {item["profile_id"]: item for item in old["profiles"]}
    for item in new["profiles"]:
        identity = item["profile_id"]
        if identity in profiles and profiles[identity] != item:
            raise _invalid("incoming profile changes an existing profile_id")
        profiles[identity] = item
    return {
        "schema_version": MEMORY_CALIBRATION_SCHEMA_VERSION,
        "profiles": [profiles[key] for key in sorted(profiles)],
    }


def _pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise _invalid(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise _invalid(f"nonfinite JSON constant: {value}")


def read_memory_calibration_document(path: str | Path) -> dict:
    """Read and validate one strict JSON calibration document."""
    payload = Path(path).read_bytes()
    try:
        raw = json.loads(
            payload.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise _invalid(f"invalid memory calibration JSON: {error}") from error
    return _document(raw)


def load_memory_calibration(
    path: str | Path,
    profile_id: str,
    resources: ModelResources,
    target_runtime: Mapping[str, Any],
    requested_domain: Mapping[str, Any],
) -> MemoryBudgetPolicy:
    """Return the named profile's policy for its own resources, runtime and domain.

    The profile must name the same model, revision, topology and layout as
    ``resources`` and reproduce their per-rank resident, runtime and cache bytes.
    """
    if not isinstance(resources, ModelResources):
        raise _invalid("resources must be ModelResources")
    document = read_memory_calibration_document(path)
    matches = [
        item for item in document["profiles"] if item["profile_id"] == profile_id
    ]
    if len(matches) != 1:
        raise _invalid("memory calibration profile_id is absent or ambiguous")
    selected = matches[0]
    expected = {
        "model_id": resources.model_id,
        "model_revision": resources.provenance.verified_revision,
        "topology": resources.topology.to_dict(),
        "layout_id": resources.provenance.layout_id,
    }
    if any(selected[key] != value for key, value in expected.items()):
        raise _invalid("memory calibration resource identity mismatch")
    if canonical_json_bytes(selected["target_runtime"]) != canonical_json_bytes(
        _runtime(target_runtime)
    ):
        raise _invalid("memory calibration runtime identity mismatch")
    requested = _domain(requested_domain)
    bounds = selected["domain"]
    if (
        requested["execution_mode"] != bounds["execution_mode"]
        or canonical_json_bytes(requested["graph_config"])
        != canonical_json_bytes(bounds["graph_config"])
        or requested["min_cache_tokens"] < bounds["min_cache_tokens"]
        or requested["max_cache_tokens"] > bounds["max_cache_tokens"]
        or requested["max_context_tokens"] > bounds["max_context_tokens"]
        or requested["max_running_requests"] > bounds["max_running_requests"]
    ):
        raise _invalid("requested memory domain is outside calibration bounds")
    policy = _base_policy(selected["base_policy"])
    ranks = _rank_accounting(resources, policy)
    if ranks != selected["rank_accounting"]:
        raise _invalid("memory calibration rank accounting mismatch")
    _validate_samples(
        selected["samples"], domain=bounds, rank_accounting=ranks, resources=resources
    )
    assert policy.runtime is not None
    return replace(
        policy,
        runtime=replace(
            policy.runtime, extra_overhead_bytes=selected["derived_extra_bytes"]
        ),
    )
