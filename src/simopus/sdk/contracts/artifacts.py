"""Portable artifact descriptions and canonical JSON contract I/O."""

from __future__ import annotations

import json

from collections.abc import Mapping

from dataclasses import dataclass

from pathlib import Path

from typing import Any, Protocol


from simopus.utils.validation import (
    canonical_json_bytes,
    require_int,
    require_mapping,
    require_relative_path,
)

from simopus.schema import require_exact_fields, require_string


@dataclass(frozen=True, slots=True)
class Artifact:
    """One portable bundle member; its path is relative to the bundle root."""

    path: str
    size_bytes: int
    media_type: str

    def __post_init__(self) -> None:
        require_relative_path(self.path, "dashboard.artifact.path")
        require_int(self.size_bytes, "dashboard.artifact.size_bytes", minimum=0)
        require_string(
            self.media_type,
            contract="dashboard.artifact",
            field_name="media_type",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "media_type": self.media_type,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Artifact":
        require_exact_fields(
            data,
            contract="dashboard.artifact",
            required={"path", "size_bytes", "media_type"},
        )
        return cls(
            path=require_relative_path(data["path"], "dashboard.artifact.path"),
            size_bytes=require_int(
                data["size_bytes"],
                "dashboard.artifact.size_bytes",
                minimum=0,
            ),
            media_type=require_string(
                data["media_type"],
                contract="dashboard.artifact",
                field_name="media_type",
            ),
        )


class _JsonContract(Protocol):
    def to_dict(self) -> dict[str, Any]: ...


def write_json_contract(contract: _JsonContract, path: str | Path) -> Path:
    """Write one canonical, newline-terminated Dashboard JSON artifact."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(canonical_json_bytes(contract.to_dict()) + b"\n")
    return output


def read_json_payload(path: str | Path) -> Mapping[str, Any]:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    return require_mapping(payload, str(source))
