"""Strict, privacy-safe identity for reproducible SimOpus runs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any

from simopus.schema import RUN_IDENTITY_SCHEMA_VERSION

_FULL_COMMIT = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_STATUSES = {"passed", "failed", "cancelled"}
_CHECK_STATUSES = {"passed", "failed", "skipped"}


@dataclass(frozen=True, slots=True)
class EvidenceFile:
    path: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class RunCheck:
    name: str
    status: str


@dataclass(frozen=True, slots=True)
class GpuIdentity:
    sku: str
    count: int
    topology: str


@dataclass(frozen=True, slots=True)
class RunIdentity:
    """Closed v2 run identity; intentionally excludes host, user, and transport."""

    kind: str
    simopus_commit: str
    image: str
    runtime: str
    operator_stack: str
    gpu: GpuIdentity
    started_at: str
    finished_at: str
    pre_checks: tuple[RunCheck, ...]
    post_checks: tuple[RunCheck, ...]
    logs: tuple[EvidenceFile, ...]
    artifacts: tuple[EvidenceFile, ...]
    status: str
    schema_version: int = RUN_IDENTITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_run_identity_payload(asdict(self))

    def to_dict(self) -> dict[str, Any]:
        # JSON round-trip normalizes tuple-backed immutable fields to contract lists.
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunIdentity":
        validate_run_identity_payload(payload)
        return cls(
            schema_version=int(payload["schema_version"]),
            kind=str(payload["kind"]),
            simopus_commit=str(payload["simopus_commit"]),
            image=str(payload["image"]),
            runtime=str(payload["runtime"]),
            operator_stack=str(payload["operator_stack"]),
            gpu=GpuIdentity(**dict(payload["gpu"])),
            started_at=str(payload["started_at"]),
            finished_at=str(payload["finished_at"]),
            pre_checks=tuple(RunCheck(**dict(item)) for item in payload["pre_checks"]),
            post_checks=tuple(
                RunCheck(**dict(item)) for item in payload["post_checks"]
            ),
            logs=tuple(EvidenceFile(**dict(item)) for item in payload["logs"]),
            artifacts=tuple(
                EvidenceFile(**dict(item)) for item in payload["artifacts"]
            ),
            status=str(payload["status"]),
        )


def validate_run_identity_payload(payload: Any, *, source: str = "RunIdentity") -> None:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{source} must be a mapping")
    required = {
        "schema_version",
        "kind",
        "simopus_commit",
        "image",
        "runtime",
        "operator_stack",
        "gpu",
        "started_at",
        "finished_at",
        "pre_checks",
        "post_checks",
        "logs",
        "artifacts",
        "status",
    }
    _require_fields(payload, required, source)
    version = payload["schema_version"]
    if type(version) is not int or version != RUN_IDENTITY_SCHEMA_VERSION:
        raise ValueError(
            f"{source}.schema_version must be {RUN_IDENTITY_SCHEMA_VERSION}"
        )
    for field in ("kind", "image", "runtime", "operator_stack"):
        _nonempty(payload[field], f"{source}.{field}")
    commit = payload["simopus_commit"]
    if not isinstance(commit, str) or _FULL_COMMIT.fullmatch(commit) is None:
        raise ValueError(f"{source}.simopus_commit must be a full lowercase commit id")
    gpu = payload["gpu"]
    if not isinstance(gpu, Mapping):
        raise ValueError(f"{source}.gpu must be a mapping")
    _require_fields(gpu, {"sku", "count", "topology"}, f"{source}.gpu")
    _nonempty(gpu["sku"], f"{source}.gpu.sku")
    _nonempty(gpu["topology"], f"{source}.gpu.topology")
    if type(gpu["count"]) is not int or gpu["count"] < 1:
        raise ValueError(f"{source}.gpu.count must be a positive integer")
    started = _utc(payload["started_at"], f"{source}.started_at")
    finished = _utc(payload["finished_at"], f"{source}.finished_at")
    if finished < started:
        raise ValueError(f"{source}.finished_at precedes started_at")
    _checks(payload["pre_checks"], f"{source}.pre_checks")
    _checks(payload["post_checks"], f"{source}.post_checks")
    _evidence_files(payload["logs"], f"{source}.logs")
    _evidence_files(payload["artifacts"], f"{source}.artifacts")
    if payload["status"] not in _STATUSES:
        raise ValueError(f"{source}.status must be one of {sorted(_STATUSES)}")


def _checks(value: Any, field: str) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be a list")
    names: set[str] = set()
    for index, item in enumerate(value):
        label = f"{field}[{index}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{label} must be a mapping")
        _require_fields(item, {"name", "status"}, label)
        name = _nonempty(item["name"], f"{label}.name")
        if name in names:
            raise ValueError(f"{field} duplicates check {name!r}")
        names.add(name)
        if item["status"] not in _CHECK_STATUSES:
            raise ValueError(f"{label}.status must be one of {sorted(_CHECK_STATUSES)}")


def _evidence_files(value: Any, field: str) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be a list")
    paths: set[str] = set()
    for index, item in enumerate(value):
        label = f"{field}[{index}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{label} must be a mapping")
        _require_fields(item, {"path", "size_bytes"}, label)
        path = _nonempty(item["path"], f"{label}.path")
        pure = PurePosixPath(path)
        if (
            pure.is_absolute()
            or str(pure) != path
            or any(part in {"", ".", ".."} for part in pure.parts)
        ):
            raise ValueError(f"{label}.path is unsafe")
        if path in paths:
            raise ValueError(f"{field} duplicates path {path!r}")
        paths.add(path)
        if type(item["size_bytes"]) is not int or item["size_bytes"] < 0:
            raise ValueError(f"{label}.size_bytes must be a non-negative integer")


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{field} must use UTC")
    return parsed


def _require_fields(
    value: Mapping[str, Any], required: set[str], contract: str
) -> None:
    actual = set(value)
    if actual != required:
        missing = sorted(required - actual)
        extra = sorted(actual - required)
        raise ValueError(
            f"{contract} fields are closed; missing={missing}, extra={extra}"
        )


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value
