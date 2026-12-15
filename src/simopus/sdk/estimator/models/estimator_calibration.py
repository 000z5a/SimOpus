"""Bind stored calibration profiles and apply estimator-specific policies."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from simopus.sdk.perfdb.calibration import stored_serving_calibration_overlay
from simopus.sdk.perfdb.database import database_name

if TYPE_CHECKING:
    from simopus.sdk.perfdb.database import PerfDB

_REALIZATION_COMPONENT_MODELS = frozenset(
    {
        "whole_forward_anchor_plus_exact_mla_delta_v1",
        "whole_forward_residual_axis_plus_mla_range_v1",
    }
)
_TARGET_IDENTITY_KEY = "__v4_target_identity__"
_TARGET_FIELDS = (
    "model",
    "model_revision",
    "platform",
    "backend",
    "framework_version",
    "catalog_id",
)


_SERVING_OVERLAY_PROFILE_KEYS = frozenset(
    {"decode_runtime_calibrations", "prefill_runtime_calibrations"}
)
_KIMI_MODEL_ID = "moonshotai/Kimi-K3"
_SERVING_RUNTIME_FIT_KEYS = (
    "decode_runtime_calibrations",
    "decode_forward_runtime_calibrations",
    "prefill_runtime_calibrations",
    "ragged_runtime_calibrations",
)
_SERVING_RUNTIME_FIT_SOURCES = frozenset(
    {
        "axis_a_affine_fit",
        "axis_a_real_weight_affine_fit",
    }
)


def without_kimi_serving_runtime_fits(
    calibration: Mapping[str, Any],
    *,
    model_id: str,
) -> dict[str, Any]:
    """Drop Kimi runtime fits that were regressed against serving runs.

    The PerfDB may still store those profiles. Default model-forward prediction
    must not bind them; an explicit serving overlay remains the opt-in path.
    """
    copied = dict(calibration)
    if model_id != _KIMI_MODEL_ID:
        return copied
    for key in _SERVING_RUNTIME_FIT_KEYS:
        table = copied.get(key)
        if not isinstance(table, Mapping):
            continue
        kept = {
            name: entry
            for name, entry in table.items()
            if not _is_serving_runtime_fit(entry)
        }
        if kept:
            copied[key] = kept
        else:
            copied.pop(key, None)
    return copied


def _is_serving_runtime_fit(entry: Any) -> bool:
    if not isinstance(entry, Mapping):
        return False
    if entry.get("source_csv"):
        return True
    return entry.get("source") in _SERVING_RUNTIME_FIT_SOURCES


def validate_prefix_calibration_target(
    calibration: Mapping[str, Any],
    *,
    model_id: str,
    model_revision: str,
    system: str,
    backend: str | None,
    framework_version: str | None,
) -> None:
    """Bind full-forward calibration to one reviewed prediction target.

    Realization-aware calibration is silicon evidence, not a portable model preset.  A model
    builder must therefore prove that the envelope and every realization profile match
    its exact model revision, PerfDB target, and recorded fit evidence before
    copying any calibration values into model geometry.
    """
    runtime_calibrations = calibration.get("prefix_extend_runtime_calibrations")
    if not isinstance(runtime_calibrations, Mapping):
        return
    realization_entries = {
        key: value
        for key, value in runtime_calibrations.items()
        if isinstance(value, Mapping)
        and value.get("component_model") in _REALIZATION_COMPONENT_MODELS
    }
    target = runtime_calibrations.get(_TARGET_IDENTITY_KEY)
    if not realization_entries and target is None:
        return
    if model_revision == "main":
        raise ValueError(
            "prefix calibration requires an exact requested model revision; "
            "revision='main' is not evidence identity"
        )
    if len(model_revision) != 40 or any(
        character not in "0123456789abcdef" for character in model_revision
    ):
        raise ValueError(
            "prefix calibration requires a lowercase 40-character requested "
            "model revision"
        )
    actual_runtime = {
        "model": model_id,
        "model_revision": model_revision,
        "platform": system,
        "backend": backend,
        "framework_version": framework_version,
    }
    for field, value in actual_runtime.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"prefix calibration requires a non-empty runtime {field}")
    expected_target_fields = {
        "schema_version",
        *_TARGET_FIELDS,
        "fit_evidence_identity",
    }
    if not isinstance(target, Mapping) or set(target) != expected_target_fields:
        raise ValueError("prefix calibration target identity is missing or malformed")
    if target.get("schema_version") != 2:
        raise ValueError("prefix calibration target identity schema must be 2")
    for field, value in actual_runtime.items():
        if target.get(field) != value:
            raise ValueError(
                "prefix calibration does not match the model/PerfDB target: "
                f"{field} expected={value!r} actual={target.get(field)!r}"
            )

    fit_identity = target.get("fit_evidence_identity")
    if not isinstance(fit_identity, Mapping):
        raise ValueError("prefix calibration fit evidence identity is malformed")
    for field in _TARGET_FIELDS:
        if fit_identity.get(field) != target.get(field):
            raise ValueError(
                "prefix calibration fit evidence differs from its target: "
                f"{field} expected={target.get(field)!r} "
                f"actual={fit_identity.get(field)!r}"
            )

    if not isinstance(target.get("catalog_id"), str) or not target["catalog_id"]:
        raise ValueError("prefix calibration source catalog identity is missing")

    expected = {field: target[field] for field in _TARGET_FIELDS}
    if not realization_entries:
        raise ValueError(
            "prefix calibration target has no realization calibration profiles"
        )
    for key, entry in realization_entries.items():
        actual = {field: entry.get(field) for field in _TARGET_FIELDS}
        if actual != expected or entry.get("fit_evidence_identity") != fit_identity:
            raise ValueError(
                "prefix calibration profile target identity mismatch: "
                f"key={key!r} expected={expected!r} actual={actual!r}"
            )


def validate_decode_forward_calibration_target(
    calibration: Mapping[str, Any],
    *,
    model_id: str,
    model_revision: str,
    system: str,
    backend: str | None,
    framework_version: str | None,
) -> None:
    """Bind realization-aware decode anchors to one immutable runtime target.

    Unlike legacy scalar decode corrections, these anchors are whole-forward
    measurements.  Every entry must therefore carry a fit-evidence identity for the
    exact model revision, platform, backend, and framework.
    """
    entries = calibration.get("decode_forward_runtime_calibrations")
    if not isinstance(entries, Mapping):
        return
    expected = {
        "model": model_id,
        "model_revision": model_revision,
        "platform": system,
        "backend": backend,
        "framework_version": framework_version,
    }
    for key, entry in entries.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"decode forward calibration {key!r} must be an object")
        identity = entry.get("fit_evidence_identity")
        if not isinstance(identity, Mapping):
            raise ValueError(
                f"decode forward calibration {key!r} has no fit evidence identity"
            )
        if identity.get("split") != "fit":
            raise ValueError(
                f"decode forward calibration {key!r} was not constructed from fit data"
            )
        for field, value in expected.items():
            if not isinstance(value, str) or not value:
                raise ValueError(f"decode forward calibration requires runtime {field}")
            if identity.get(field) != value:
                raise ValueError(
                    "decode forward calibration differs from its runtime target: "
                    f"{field} expected={value!r} actual={identity.get(field)!r}"
                )


def load_serving_calibration_overlay(
    database: PerfDB,
    *,
    model_id: str | None = None,
    hidden_size: int | None = None,
    expected_gpu_sku: str | None = None,
    overlay_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Load the experimental serving overlay of one model; returns only runtime calibration keys.

    The overlay is the entry ``database`` serves for the model, or the profile of the model
    in the JSON file ``overlay_path`` when the caller supplies its own
    (``{"schema_version": 1, "gpu_sku": ..., "profiles": {model: {...}}}``).
    """
    if model_id is None:
        return None
    path: str | Path
    profile: Any
    if overlay_path is not None:
        path = Path(overlay_path)
        payload = (
            json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        )
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: serving overlay must be a JSON object")
        if payload.get("schema_version") != 1:
            raise ValueError(f"{path}: serving overlay must use schema_version 1")
        measured_gpu = payload.get("gpu_sku")
        if expected_gpu_sku is not None and measured_gpu != expected_gpu_sku:
            raise ValueError(
                f"{path}: overlay gpu_sku {measured_gpu!r} does not match "
                f"expected GPU {expected_gpu_sku!r}"
            )
        profiles = payload.get("profiles")
        if not isinstance(profiles, dict):
            raise ValueError(f"{path}: serving overlay profiles must be an object")
        profile = profiles.get(model_id)
    else:
        path = f"{database_name(database)}: serving calibration overlay"
        if expected_gpu_sku is not None and expected_gpu_sku != database.system:
            raise ValueError(
                f"{path}: overlay of GPU {database.system!r} does not match "
                f"expected GPU {expected_gpu_sku!r}"
            )
        profile = stored_serving_calibration_overlay(database, model_id)
    if not isinstance(profile, dict):
        return None
    measured_hidden = profile.get("hidden_size")
    if (
        hidden_size is not None
        and measured_hidden is not None
        and measured_hidden != hidden_size
    ):
        raise ValueError(
            f"{path}: overlay profile {model_id!r} hidden_size "
            f"{measured_hidden!r} does not match model geometry {hidden_size}"
        )
    overlay: dict[str, Any] = {}
    for key in _SERVING_OVERLAY_PROFILE_KEYS:
        value = profile.get(key)
        if isinstance(value, dict):
            overlay[key] = value
    return overlay or None


def resolve_isl_batch_prefill_factor(
    geometry: Mapping[str, Any],
    *,
    runtime_calibration_key: str,
    isl: int,
    batch_size: int,
) -> float:
    """Per-(ISL, batch) prefill multiplier for static InferenceX grids."""
    calibrations = geometry.get("prefill_runtime_calibrations")
    if not isinstance(calibrations, Mapping):
        return 1.0
    profile = calibrations.get(runtime_calibration_key)
    if not isinstance(profile, Mapping):
        return 1.0
    table = profile.get("isl_batch_prefill_correction")
    if not isinstance(table, Mapping):
        return 1.0
    key = f"{isl}:{batch_size}"
    value = table.get(key, 1.0)
    try:
        factor = float(value)
    except (TypeError, ValueError):
        return 1.0
    return factor if factor > 0.0 else 1.0


def resolve_isl_prefill_factor(
    geometry: Mapping[str, Any],
    *,
    runtime_calibration_key: str,
    isl: int,
) -> float:
    """Optional per-ISL multiplier on prefill wall time (four-scenario grids)."""
    calibrations = geometry.get("prefill_runtime_calibrations")
    if not isinstance(calibrations, Mapping):
        return 1.0
    profile = calibrations.get(runtime_calibration_key)
    if not isinstance(profile, Mapping):
        return 1.0
    table = profile.get("isl_prefill_correction")
    if not isinstance(table, Mapping):
        return 1.0
    value = table.get(str(isl), table.get(isl, 1.0))
    try:
        factor = float(value)
    except (TypeError, ValueError):
        return 1.0
    return factor if factor > 0.0 else 1.0


def resolve_batch_decode_factor(
    geometry: Mapping[str, Any],
    *,
    runtime_calibration_key: str,
    batch_size: int,
) -> float:
    """Optional per-batch decode multiplier (seven batch sizes on static grids)."""
    calibrations = geometry.get("decode_runtime_calibrations")
    if not isinstance(calibrations, Mapping):
        return 1.0
    profile = calibrations.get(runtime_calibration_key)
    if not isinstance(profile, Mapping):
        return 1.0
    table = profile.get("batch_decode_correction")
    if not isinstance(table, Mapping):
        return 1.0
    value = table.get(str(batch_size), table.get(batch_size, 1.0))
    try:
        factor = float(value)
    except (TypeError, ValueError):
        return 1.0
    return factor if factor > 0.0 else 1.0


def resolve_decode_serving_factor(
    geometry: Mapping[str, Any],
    *,
    runtime_calibration_key: str,
) -> float:
    """Axis-B style decode multiplier scoped to one runtime topology key."""
    calibrations = geometry.get("decode_runtime_calibrations")
    if not isinstance(calibrations, Mapping):
        return 1.0
    profile = calibrations.get(runtime_calibration_key)
    if not isinstance(profile, Mapping):
        return 1.0
    value = profile.get("decode_serving_factor", 1.0)
    try:
        factor = float(value)
    except (TypeError, ValueError):
        return 1.0
    return factor if factor > 0.0 else 1.0


def resolve_serving_shape_latency_factors(
    geometry: Mapping[str, Any],
    *,
    runtime_calibration_key: str,
    isl: int,
    osl: int,
    batch_size: int,
) -> tuple[float, float]:
    """Optional per-shape serving overlay on top of runtime latency factors.

    When ``decode_runtime_calibrations`` carries ``serving_shape_calibrations``,
    returns multipliers for prefill and decode wall time.
    """
    calibrations = geometry.get("decode_runtime_calibrations")
    if not isinstance(calibrations, Mapping):
        return 1.0, 1.0
    profile = calibrations.get(runtime_calibration_key)
    if not isinstance(profile, Mapping):
        return 1.0, 1.0
    shapes = profile.get("serving_shape_calibrations")
    if not isinstance(shapes, list):
        return 1.0, 1.0
    for entry in shapes:
        if not isinstance(entry, Mapping):
            continue
        if (
            int(entry.get("isl", -1)) == isl
            and int(entry.get("osl", -1)) == osl
            and int(entry.get("batch_size", -1)) == batch_size
        ):
            prefill = float(entry.get("prefill_latency_factor", 1.0))
            decode = float(entry.get("decode_latency_factor", 1.0))
            if prefill <= 0 or decode <= 0:
                return 1.0, 1.0
            return prefill, decode
    return 1.0, 1.0
