"""Shared bounded JSON/YAML mapping decoding; callers own field interpretation."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import yaml
from simopus.utils.files import read_bounded_regular_file


class _StrictLoader(yaml.SafeLoader):
    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise ValueError("collect job must not contain YAML aliases")
        return super().compose_node(parent, index)


def unique_pairs(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if not isinstance(key, str):
            raise ValueError("collect job mapping keys must be strings")
        if key in result:
            raise ValueError(f"collect job contains duplicate field {key!r}")
        result[key] = value
    return result


def _yaml_mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict[str, Any]:
    return unique_pairs(
        [
            (loader.construct_object(key), loader.construct_object(value))
            for key, value in node.value
        ]
    )


def reject_constant(value: str) -> None:
    raise ValueError(f"collect job contains non-finite JSON value {value}")


def load_config_mapping(
    path: str | Path,
    *,
    label: str = "configuration",
    max_bytes: int = 1024 * 1024,
) -> dict[str, Any]:
    """Read a bounded strict JSON/YAML mapping without interpreting its fields.

    Tool entry points may share this parser; schema validation and environment
    substitution remain the responsibility of the owning contract loader.
    """
    path = Path(path)
    raw = read_bounded_regular_file(path, max_bytes, label=label)
    try:
        text = raw.decode("utf-8")
        if path.suffix.lower() == ".json":
            parsed = json.loads(
                text, object_pairs_hook=unique_pairs, parse_constant=reject_constant
            )
        elif path.suffix.lower() in {".yaml", ".yml"}:
            parsed = yaml.load(text, Loader=_StrictLoader)
        else:
            raise ValueError(f"{label} must use .json, .yaml, or .yml")
    except (UnicodeError, yaml.YAMLError, RecursionError) as exc:
        # The class and the place only: PyYAML's own text quotes the file.
        mark = getattr(exc, "problem_mark", None)
        place = (
            "" if mark is None else f": line {mark.line + 1} column {mark.column + 1}"
        )
        raise ValueError(f"invalid {label}: {type(exc).__name__}{place}") from exc
    if not isinstance(parsed, dict) or any(not isinstance(key, str) for key in parsed):
        raise ValueError(f"{label} must be a mapping with string keys")
    return parsed


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _yaml_mapping
)
