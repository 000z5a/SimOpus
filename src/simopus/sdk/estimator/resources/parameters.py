"""Optional, strict runtime memory parameters without PerfDB or GPU dependencies."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from simopus.sdk.contracts.run_identity import RunIdentity
from simopus.sdk.estimator.resources.contracts import MemoryBudgetPolicy, ResourceError

_RUNTIME = {"gpu_sku", "backend", "backend_version", "operator_stack"}
_SHARED = {
    "model_family",
    "execution_mode",
    "activation_dtype",
    "kv_cache_dtype",
    "cache_page_size",
    "max_context_tokens",
    "max_running_requests",
}
_APPLICABILITY = _SHARED | {
    "tp_sizes",
    "max_num_tokens",
    "max_logit_tokens",
    "max_state_slots",
    "max_graph_batch",
    "max_graph_captures",
}
_REQUEST = _SHARED | {"tp_size", "state_slots", "graph_capture_batches"}
_PARAMETERS = {
    "framework_overhead_bytes",
    "communication_overhead_bytes",
    "extra_overhead_bytes",
    "cache_auxiliary_bytes_per_token",
}
_ENTRY = {
    "parameter_set_id",
    "formula_id",
    "runtime_identity",
    "applicability",
    "parameters",
    "evidence",
}


def _invalid(message: str) -> ResourceError:
    return ResourceError("invalid_memory_parameters", message)


def _exact(value: Any, fields: set[str], label: str) -> dict:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise _invalid(f"{label} must contain exactly {sorted(fields)}")
    return dict(value)


def _integer(value: Any, label: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise _invalid(f"{label} must be an integer >= {minimum}")


def _string(value: Any, label: str) -> None:
    if type(value) is not str or not value or value != value.strip():
        raise _invalid(f"{label} must be a nonempty trimmed string")


def _json(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, Mapping) and all(type(key) is str for key in value):
        return {key: _json(item) for key, item in value.items()}
    if type(value) is list:
        return [_json(item) for item in value]
    raise _invalid("metrics must contain finite JSON values and string keys")


def _runtime(value: Any) -> dict:
    body = _exact(value, _RUNTIME, "runtime_identity")
    for key in _RUNTIME:
        _string(body[key], key)
    if body["backend"] != "sglang":
        raise _invalid("memory parameters backend must be sglang")
    return body


def _domain(value: Any, *, request: bool = False) -> dict:
    body = _exact(value, _REQUEST if request else _APPLICABILITY, "domain")
    for key in ("model_family", "activation_dtype", "kv_cache_dtype"):
        _string(body[key], key)
    if body["activation_dtype"] not in ("bfloat16", "float16", "float32"):
        raise _invalid("unsupported activation_dtype")
    mode = body["execution_mode"]
    if mode not in ("eager", "cuda_graph"):
        raise _invalid("execution_mode must be eager or cuda_graph")
    for key in ("cache_page_size", "max_context_tokens", "max_running_requests"):
        _integer(body[key], key, 1)
    if request:
        _integer(body["tp_size"], "tp_size", 1)
        _integer(body["state_slots"], "state_slots")
        batches = body["graph_capture_batches"]
        if type(batches) is not list:
            raise _invalid("graph_capture_batches must be a sorted unique list")
        for item in batches:
            _integer(item, "graph_capture_batches", 1)
        if batches != sorted(set(batches)) or bool(batches) != (mode == "cuda_graph"):
            raise _invalid("graph_capture_batches must match mode and be sorted unique")
    else:
        sizes = body["tp_sizes"]
        if type(sizes) is not list or not sizes:
            raise _invalid("tp_sizes must be a nonempty unique list")
        for item in sizes:
            _integer(item, "tp_sizes", 1)
        if len(set(sizes)) != len(sizes):
            raise _invalid("tp_sizes must be unique")
        for key in ("max_num_tokens", "max_logit_tokens"):
            _integer(body[key], key, 1)
        if body["max_logit_tokens"] > body["max_num_tokens"]:
            raise _invalid("max_logit_tokens cannot exceed max_num_tokens")
        _integer(body["max_state_slots"], "max_state_slots")
        for key in ("max_graph_batch", "max_graph_captures"):
            _integer(body[key], key, 1 if mode == "cuda_graph" else 0)
            if mode == "eager" and body[key] != 0:
                raise _invalid("eager applicability requires zero graph bounds")
    return _json(body)


def _evidence(value: Any) -> dict:
    body = _exact(
        value,
        {
            "source_runs",
            "fit_run_indexes",
            "holdout_run_indexes",
            "validation_status",
            "metrics",
        },
        "evidence",
    )
    if body["validation_status"] != "passed":
        raise _invalid("evidence validation_status must be passed")
    if type(body["source_runs"]) is not list or not body["source_runs"]:
        raise _invalid("source_runs must be a nonempty list")
    runs: list[dict] = []
    for raw in body["source_runs"]:
        try:
            run = RunIdentity.from_dict(raw)
        except (TypeError, ValueError, KeyError) as error:
            raise _invalid(f"invalid source_run: {error}") from error
        if run.status != "passed" or any(
            check.status == "failed" for check in (*run.pre_checks, *run.post_checks)
        ):
            raise _invalid("source_runs must have passed without failed checks")
        payload = run.to_dict()
        if payload in runs:
            raise _invalid("duplicate source_run")
        runs.append(payload)
    # Fit and holdout runs are named by their position in source_runs.
    groups = []
    for key in ("fit_run_indexes", "holdout_run_indexes"):
        indexes = body[key]
        if type(indexes) is not list or not indexes:
            raise _invalid(f"{key} must be a nonempty list")
        for index in indexes:
            _integer(index, key)
        if len(set(indexes)) != len(indexes) or max(indexes) >= len(runs):
            raise _invalid(f"{key} must uniquely reference source_runs")
        groups.append(set(indexes))
    if groups[0] & groups[1]:
        raise _invalid("fit and holdout runs must be disjoint")
    if not isinstance(body["metrics"], Mapping):
        raise _invalid("metrics must be a finite JSON object")
    return _json({**body, "source_runs": runs})


def _entry(value: Any) -> dict:
    body = _exact(value, _ENTRY, "parameter set")
    _string(body["parameter_set_id"], "parameter_set_id")
    body["runtime_identity"] = _runtime(body["runtime_identity"])
    body["applicability"] = _domain(body["applicability"])
    body["parameters"] = _exact(body["parameters"], _PARAMETERS, "parameters")
    for key, item in body["parameters"].items():
        _integer(item, key)
    formula = (
        "decoder_runtime_v2"
        if body["parameters"]["cache_auxiliary_bytes_per_token"]
        else "decoder_runtime_v1"
    )
    if body["formula_id"] != formula:
        raise _invalid("formula_id disagrees with cache auxiliary slope")
    body["evidence"] = _evidence(body["evidence"])
    runtime = body["runtime_identity"]
    evidence = body["evidence"]
    referenced = {*evidence["fit_run_indexes"], *evidence["holdout_run_indexes"]}
    for index, run in enumerate(evidence["source_runs"]):
        if (
            run["gpu"]["sku"] != runtime["gpu_sku"]
            or run["runtime"] != runtime["backend_version"]
            or run["operator_stack"] != runtime["operator_stack"]
        ):
            raise _invalid("source_run identity disagrees with runtime_identity")
        if (
            index in referenced
            and run["gpu"]["count"] not in body["applicability"]["tp_sizes"]
        ):
            raise _invalid("fit/holdout source_run GPU count is outside tp_sizes")
    return body


def validate_memory_parameters_document(payload: Mapping[str, Any]) -> dict:
    """Return independent validated values without selecting a model or preset."""
    body = _exact(payload, {"schema_version", "parameter_sets"}, "memory parameters")
    if type(body["schema_version"]) is not int or body["schema_version"] != 1:
        raise _invalid("memory parameters schema_version must be 1")
    if type(body["parameter_sets"]) is not list:
        raise _invalid("parameter_sets must be a list")
    entries = [_entry(item) for item in body["parameter_sets"]]
    if len({item["parameter_set_id"] for item in entries}) != len(entries):
        raise _invalid("duplicate parameter_set_id")
    return {"schema_version": 1, "parameter_sets": entries}


def append_memory_parameters(existing: Mapping, incoming: Mapping) -> dict:
    """Append parameter sets by name; repeating identical content is idempotent."""
    entries = {}
    for document in (existing, incoming):
        for item in validate_memory_parameters_document(document)["parameter_sets"]:
            identity = item["parameter_set_id"]
            if identity in entries and entries[identity] != item:
                raise _invalid("conflicting parameter_set_id")
            entries[identity] = item
    return {
        "schema_version": 1,
        "parameter_sets": [entries[key] for key in sorted(entries)],
    }


def _pairs(pairs: list[tuple[str, Any]]) -> dict:
    body = {}
    for key, value in pairs:
        if key in body:
            raise _invalid(f"duplicate JSON key: {key}")
        body[key] = value
    return body


def _constant(value: str) -> None:
    raise _invalid(f"nonfinite JSON constant: {value}")


def read_memory_parameters_document(path: str | Path) -> dict:
    """Read and validate one strict JSON parameter document."""
    data = Path(path).read_bytes()
    try:
        payload = json.loads(
            data.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise _invalid(f"invalid memory parameters JSON: {error}") from error
    return validate_memory_parameters_document(payload)


def load_memory_parameters(
    path: str | Path,
    parameter_set_id: str,
    target_runtime: Mapping[str, Any],
    requested_domain: Mapping[str, Any],
    policy: MemoryBudgetPolicy,
) -> MemoryBudgetPolicy:
    """Apply four runtime allowances within an explicit implementation domain."""
    document = read_memory_parameters_document(path)
    matches = [
        item
        for item in document["parameter_sets"]
        if item["parameter_set_id"] == parameter_set_id
    ]
    if len(matches) != 1:
        raise _invalid("parameter_set_id is absent or ambiguous")
    selected = matches[0]
    if selected["runtime_identity"] != _runtime(target_runtime):
        raise _invalid("memory parameters runtime identity mismatch")
    request = _domain(requested_domain, request=True)
    bounds = selected["applicability"]
    if not isinstance(policy, MemoryBudgetPolicy) or policy.runtime is None:
        raise _invalid("memory parameters require an automatic runtime policy")
    settings = policy.runtime
    exact = (
        "model_family",
        "execution_mode",
        "activation_dtype",
        "kv_cache_dtype",
        "cache_page_size",
    )
    if (
        any(request[key] != bounds[key] for key in exact)
        or request["tp_size"] not in bounds["tp_sizes"]
        or settings.activation_dtype != request["activation_dtype"]
        or settings.max_num_tokens > bounds["max_num_tokens"]
        or (settings.max_logit_tokens or settings.max_num_tokens)
        > bounds["max_logit_tokens"]
        or request["max_context_tokens"] > bounds["max_context_tokens"]
        or request["max_running_requests"] > bounds["max_running_requests"]
        or request["state_slots"] > bounds["max_state_slots"]
        or len(request["graph_capture_batches"]) > bounds["max_graph_captures"]
        or max(request["graph_capture_batches"], default=0) > bounds["max_graph_batch"]
    ):
        raise _invalid("requested memory domain is outside parameter applicability")
    return replace(policy, runtime=replace(settings, **selected["parameters"]))
