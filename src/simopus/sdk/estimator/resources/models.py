"""Build analytical decoder resources from one canonical HF configuration."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simopus import __revision__, __version__
from simopus.sdk.estimator.models.families import ARCHITECTURE_TO_MODEL_FAMILY
from simopus.sdk.estimator.models.model_config import resolve_model_config_path
from simopus.sdk.estimator.resources.inventory import build_resource_inventory
from simopus.sdk.estimator.resources.contracts import (
    ModelResources,
    ResourceError,
    ResourceProvenance,
    ResourceTopology,
    ResourceBuildOptions,
)

_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ResourceError(
                "invalid_model_config", "duplicate configuration key", field=key
            )
        result[key] = value
    return result


def _read_object(payload: bytes, source: Path) -> dict[str, Any]:
    try:
        result = json.loads(payload.decode("utf-8"), object_pairs_hook=_object)
    except (ValueError, UnicodeError) as error:
        raise ResourceError(
            "invalid_model_config",
            "configuration must be valid UTF-8 JSON",
            config_source=str(source),
        ) from error
    if not isinstance(result, dict):
        raise ResourceError(
            "invalid_model_config",
            "configuration must be a JSON object",
            config_source=str(source),
        )
    return result


def _source_revision(source: Path, model_id: str) -> str | None:
    """Return the commit that the sidecar or manifest records for this file."""
    metadata = source.with_suffix(".metadata.json")
    recorded = []
    if metadata.is_file():
        value = _read_object(metadata.read_bytes(), metadata)
        if value.get("hf_model_id") != model_id:
            raise ResourceError(
                "config_identity_mismatch",
                "configuration metadata has a different model identity",
                config_source=str(source),
            )
        recorded.append(value.get("revision"))
    manifest = source.parent / "manifest.json"
    if manifest.is_file():
        entries = _read_object(manifest.read_bytes(), manifest).get("models", {})
        entry = entries.get(model_id) if isinstance(entries, Mapping) else None
        if isinstance(entry, Mapping) and entry.get("filename") == source.name:
            recorded.append(entry.get("source_revision"))
    revisions = {
        revision
        for revision in recorded
        if isinstance(revision, str) and _COMMIT.fullmatch(revision)
    }
    if len(revisions) > 1:
        raise ResourceError(
            "config_identity_mismatch",
            "configuration source metadata has conflicting revisions",
            revisions=sorted(revisions),
        )
    return next(iter(revisions), None)


def build_model_resources(
    model_id: str,
    *,
    topology: ResourceTopology,
    kv_cache_dtype: str,
    kv_page_size: int = 1,
    shared_expert_tp_size: int | None = None,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
    revision: str | None = None,
    options: ResourceBuildOptions | None = None,
) -> ModelResources:
    """Describe logical decoder storage; never open PerfDB or download a model.

    A requested revision is only a request. The verified revision is the commit
    that the source sidecar or manifest records for this model and file.
    MTP/draft modules and backend repacking are not loaded by this inventory.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ResourceError(
            "invalid_model_config", "model_id must be a nonempty string"
        )
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ResourceError(
            "invalid_model_config", "revision must be a nonempty string or null"
        )
    try:
        source = (
            Path(path).expanduser().resolve()
            if path is not None
            else resolve_model_config_path(model_id, config_dir=config_dir)
        )
        payload = source.read_bytes()
    except OSError as error:
        raise ResourceError(
            "invalid_model_config",
            "cannot read canonical model configuration",
            model_id=model_id,
        ) from error
    # Resolve through the canonical model-config API, then read and parse once.
    config = _read_object(payload, source)
    verified = _source_revision(source, model_id)
    if verified is not None and revision is not None and revision != verified:
        raise ResourceError(
            "config_identity_mismatch",
            "requested revision differs from verified configuration revision",
            requested_revision=revision,
            verified_revision=verified,
        )
    architectures = config.get("architectures")
    if (
        not isinstance(architectures, list)
        or not architectures
        or not isinstance(architectures[0], str)
    ):
        raise ResourceError(
            "invalid_model_config",
            "configuration requires a nonempty architectures array",
        )
    architecture = architectures[0]
    family = ARCHITECTURE_TO_MODEL_FAMILY.get(architecture)
    if family is None:
        raise ResourceError(
            "unsupported_model_resources",
            "architecture has no registered family",
            reason="unregistered_architecture",
            architecture=architecture,
        )
    tensors, caches, layout, runtime = build_resource_inventory(
        config,
        architecture=architecture,
        family=family,
        topology=topology,
        kv_cache_dtype=kv_cache_dtype,
        kv_page_size=kv_page_size,
        shared_expert_tp_size=shared_expert_tp_size,
        options=options,
    )
    provenance = ResourceProvenance(
        str(source),
        revision,
        verified,
        __version__,
        __revision__,
        layout,
    )
    return ModelResources(
        model_id,
        architecture,
        family,
        topology,
        tensors,
        caches,
        provenance,
        scope="decoder_backbone",
        runtime_allocations=runtime,
    )
