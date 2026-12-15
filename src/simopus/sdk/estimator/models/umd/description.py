"""Unified Model Description (UMD) core types + family registry + builder.

See ``docs/developer/architecture/umd.md`` §5.1 / §6 / §9 / §12.

- :class:`ModelDescription` is the single source of truth for a model's op graph and
  symbolic shapes. It is built from HF ``config.json`` geometry plus a per-**family** template.
- ``ARCHITECTURE_TO_MODEL_FAMILY`` maps the HF ``architectures[0]`` string to the
  family that supplies the template.
- Families declare an ``op_graph`` and may attach a latency-composition tree. A phase engine
  may bind family-specific runtime variables, but prediction and trace share the declared
  max/sum/repeat/select semantics.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from simopus.schema import (
    UMD_COMPOSITION_SCHEMA_VERSION,
    UMD_EXPRESSION_SCHEMA_VERSION,
    UMD_MODEL_SCHEMA_VERSION,
    SchemaValidationError,
    require_exact_fields,
    require_schema_version,
    require_string,
)
from simopus.sdk.estimator.models.model_config import (
    load_model_config,
    resolve_model_config_path,
)
from simopus.sdk.estimator.models.families import ARCHITECTURE_TO_MODEL_FAMILY
from simopus.sdk.estimator.models.umd.composition import validate_composition_contract
from simopus.sdk.estimator.models.umd.expr import Expr, validate_expr

if TYPE_CHECKING:
    from simopus.sdk.contracts.runtime.decode import DecodeExecutionProfile
    from simopus.sdk.contracts.runtime.extend import (
        ExtendExecutionProfile,
        ExtendRequestShape,
    )
    from simopus.sdk.perfdb.database import PerfDB


@dataclass(frozen=True, slots=True)
class OpNode:
    """One operator instance in the op graph, with a symbolic (expression-tree) shape.

    Attributes:
        id: Stable node id (matches the legacy op name where possible, aids tracing).
        op: Op family name mapping to a collector registry op / SDK operation
            (e.g. ``gemm``, ``attn_prefill``, ``allreduce``, ``const_latency``).
        shape: Mapping of shape-param name -> expression tree (§5.1.1).
        count: How many identical queries this node contributes per layer (summed
            ``count`` times, matching legacy floating-point accumulation order).
        cond: Optional expression tree; when present and falsy, the node is skipped.
        layer_group: Which layer group this node belongs to (``"all"`` for homogeneous
            models; heterogeneous families use groups like ``"dense"`` / ``"moe"``).
    """

    id: str
    op: str
    shape: Mapping[str, Expr]
    count: int = 1
    cond: Expr | None = None
    layer_group: str = "all"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "op": self.op,
            "shape": _json_value(self.shape),
            "count": self.count,
            "cond": _json_value(self.cond),
            "layer_group": self.layer_group,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OpNode":
        require_exact_fields(
            data,
            contract="umd.model.op_node",
            required={"id", "op", "shape", "count", "cond", "layer_group"},
        )
        shape = data["shape"]
        if not isinstance(shape, Mapping):
            raise SchemaValidationError("umd.model.op_node.shape must be a mapping")
        count = data["count"]
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise SchemaValidationError(
                "umd.model.op_node.count must be a positive integer"
            )
        node = cls(
            id=require_string(
                data["id"], contract="umd.model.op_node", field_name="id"
            ),
            op=require_string(
                data["op"], contract="umd.model.op_node", field_name="op"
            ),
            shape=dict(shape),
            count=count,
            cond=data["cond"],
            layer_group=require_string(
                data["layer_group"],
                contract="umd.model.op_node",
                field_name="layer_group",
            ),
        )
        for expr in node.shape.values():
            validate_expr(expr)
        if node.cond is not None:
            validate_expr(node.cond)
        return node


@dataclass(frozen=True, slots=True)
class OpGraph:
    """Operator nodes, layer counts, and optional declarative latency compositions."""

    prefill: tuple[OpNode, ...]
    decode: tuple[OpNode, ...]
    layer_repeat: Mapping[str, int]
    prefill_composition: Any | None = None
    decode_composition: Any | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefill": [node.to_dict() for node in self.prefill],
            "decode": [node.to_dict() for node in self.decode],
            "layer_repeat": dict(self.layer_repeat),
            "prefill_composition": _json_value(self.prefill_composition),
            "decode_composition": _json_value(self.decode_composition),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OpGraph":
        require_exact_fields(
            data,
            contract="umd.model.op_graph",
            required={
                "prefill",
                "decode",
                "layer_repeat",
                "prefill_composition",
                "decode_composition",
            },
        )
        prefill = data["prefill"]
        decode = data["decode"]
        layer_repeat = data["layer_repeat"]
        if not isinstance(prefill, list) or not isinstance(decode, list):
            raise SchemaValidationError(
                "umd.model op_graph prefill and decode must be lists"
            )
        if not isinstance(layer_repeat, Mapping):
            raise SchemaValidationError(
                "umd.model op_graph layer_repeat must be a mapping"
            )
        repeats: dict[str, int] = {}
        for key, value in layer_repeat.items():
            if (
                not isinstance(key, str)
                or not key
                or not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise SchemaValidationError(
                    "umd.model op_graph layer_repeat requires string keys "
                    "and non-negative integer values"
                )
            repeats[key] = value
        graph = cls(
            prefill=tuple(
                OpNode.from_dict(_require_mapping(v, "prefill node")) for v in prefill
            ),
            decode=tuple(
                OpNode.from_dict(_require_mapping(v, "decode node")) for v in decode
            ),
            layer_repeat=repeats,
            prefill_composition=data["prefill_composition"],
            decode_composition=data["decode_composition"],
        )
        validate_op_graph(graph)
        return graph


@dataclass(frozen=True, slots=True)
class ModelDescription:
    """Parametric description of a model: geometry + op graph (symbolic shapes).

    ``op_graph`` is the collect/trace contract. Executable family hooks live exclusively in
    :class:`FamilySpec`, keeping the serialized description data-only.
    """

    model: str
    architecture: str
    family: str
    backend: str
    geometry: Mapping[str, Any]
    runtime_vars: tuple[str, ...]
    op_graph: OpGraph | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": UMD_MODEL_SCHEMA_VERSION,
            "expression_schema_version": UMD_EXPRESSION_SCHEMA_VERSION,
            "composition_schema_version": UMD_COMPOSITION_SCHEMA_VERSION,
            "model": self.model,
            "architecture": self.architecture,
            "family": self.family,
            "backend": self.backend,
            "geometry": _json_value(self.geometry),
            "runtime_vars": list(self.runtime_vars),
            "op_graph": self.op_graph.to_dict() if self.op_graph is not None else None,
            "extra": _json_value(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelDescription":
        require_schema_version(
            data,
            contract="umd.model",
            expected=UMD_MODEL_SCHEMA_VERSION,
        )
        require_exact_fields(
            data,
            contract="umd.model",
            required={
                "schema_version",
                "expression_schema_version",
                "composition_schema_version",
                "model",
                "architecture",
                "family",
                "backend",
                "geometry",
                "runtime_vars",
                "op_graph",
                "extra",
            },
        )
        _require_nested_version(
            data,
            field_name="expression_schema_version",
            expected=UMD_EXPRESSION_SCHEMA_VERSION,
            contract="umd.expression",
        )
        _require_nested_version(
            data,
            field_name="composition_schema_version",
            expected=UMD_COMPOSITION_SCHEMA_VERSION,
            contract="umd.composition",
        )
        geometry = data["geometry"]
        runtime_vars = data["runtime_vars"]
        extra = data["extra"]
        if not isinstance(geometry, Mapping) or not isinstance(extra, Mapping):
            raise SchemaValidationError("umd.model geometry and extra must be mappings")
        if (
            not isinstance(runtime_vars, list)
            or any(not isinstance(v, str) or not v for v in runtime_vars)
            or len(runtime_vars) != len(set(runtime_vars))
        ):
            raise SchemaValidationError(
                "umd.model runtime_vars must be a list of unique non-empty strings"
            )
        graph_data = data["op_graph"]
        graph = (
            None
            if graph_data is None
            else OpGraph.from_dict(_require_mapping(graph_data, "op_graph"))
        )
        return cls(
            model=require_string(
                data["model"], contract="umd.model", field_name="model"
            ),
            architecture=require_string(
                data["architecture"],
                contract="umd.model",
                field_name="architecture",
            ),
            family=require_string(
                data["family"], contract="umd.model", field_name="family"
            ),
            backend=require_string(
                data["backend"], contract="umd.model", field_name="backend"
            ),
            geometry=dict(geometry),
            runtime_vars=tuple(runtime_vars),
            op_graph=graph,
            extra=dict(extra),
        )


def write_model_description(model_desc: ModelDescription, path: str | Path) -> Path:
    """Write one canonical UMD model artifact."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(model_desc.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def read_model_description(path: str | Path) -> ModelDescription:
    """Read and strictly validate one canonical UMD model artifact."""
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(f"{source}: UMD model payload must be a mapping")
    return ModelDescription.from_dict(payload)


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"umd.model {label} must be a mapping")
    return value


def _require_nested_version(
    data: Mapping[str, Any],
    *,
    field_name: str,
    expected: int,
    contract: str,
) -> None:
    actual = data.get(field_name)
    if actual != expected:
        raise SchemaValidationError(
            f"unsupported {contract} version {actual!r}; expected {expected}",
            details={
                "contract": contract,
                "actual": actual,
                "expected": expected,
            },
        )


@dataclass(frozen=True, slots=True)
class FamilySpec:
    """How to build a UMD for one family.

    Attributes:
        runtime_vars: Runtime variable names bound at collection (grid) / prediction (point).
        build_geometry: HF ``config.json`` -> geometry dict (family-specific extractor).
        build_op_graph: Declarative op graph (drives collection §3(B), and prediction for
            homogeneous families). Present for every family that can be collected.
        build_phase_model: Optional family phase engine, called
            ``(database, geometry, op_graph)``. Its ``phase_ms(phase, point)`` receives
            ``"prefill"`` or ``"decode"`` and one runtime point. It may validate/bind
            family-specific runtime axes, but must evaluate the composition declared by the
            op graph rather than hide latency math in an untraceable hook.
        bind_runtime: Optional hook ``(geometry, point) -> env`` that augments a raw
            grid/runtime point with **derived** variables (e.g. ``moe_tp_size`` from ``tp``/``ep``)
            before shape evaluation. Defaults to ``{**geometry, **point}``.
        prepare_forward: Optional pure preparation of an explicit profile/request
            vector into a description and runtime point. It must not query a database
            or compute latency; the facade binds and executes the declared graph.
    """

    runtime_vars: tuple[str, ...]
    build_geometry: Callable[..., dict[str, Any]]
    build_op_graph: Callable[[Mapping[str, Any]], OpGraph] | None = None
    build_phase_model: (
        Callable[["PerfDB", Mapping[str, Any], "OpGraph"], Any] | None
    ) = None
    bind_runtime: (
        Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]] | None
    ) = None
    # Canonical categorical runtime bindings shared by collect-plan, trace, and prediction.
    runtime_defaults: Mapping[str, Any] = field(default_factory=dict)
    # Positive P is model-scoped even within a family; do not accidentally widen a
    # validated slice to sibling checkpoints that happen to share an op graph.
    prefix_extend_models: frozenset[str] = field(default_factory=frozenset)
    prepare_forward: (
        Callable[
            [
                ModelDescription,
                str,
                tuple[ExtendRequestShape, ...],
                ExtendExecutionProfile | DecodeExecutionProfile,
                Mapping[str, Any],
            ],
            tuple[ModelDescription, dict[str, Any]],
        ]
        | None
    ) = None


def family_spec(name: str) -> FamilySpec:
    """Return the registered :class:`FamilySpec` for ``name`` (imports templates first)."""
    from simopus.sdk.estimator.models.umd import templates as _templates  # noqa: F401

    spec = _FAMILY_SPECS.get(name)
    if spec is None:
        raise KeyError(
            f"no FamilySpec registered for family {name!r}; registered: {sorted(_FAMILY_SPECS)}"
        )
    return spec


def bind_runtime_point(
    model_desc: ModelDescription,
    runtime_point: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind one runtime point with explicit > model geometry > family-default precedence."""
    spec = family_spec(model_desc.family)
    explicit = {key: value for key, value in runtime_point.items() if value is not None}
    base = {**dict(spec.runtime_defaults), **dict(model_desc.geometry)}
    if spec.bind_runtime is not None:
        return spec.bind_runtime(base, explicit)
    return {**base, **explicit}


_FAMILY_SPECS: dict[str, FamilySpec] = {}


def register_family(name: str, spec: FamilySpec) -> None:
    """Register a family spec (idempotent overwrite so module reloads are safe)."""
    if spec.build_op_graph is None and spec.build_phase_model is None:
        raise ValueError(
            f"family {name!r} must provide build_op_graph or build_phase_model"
        )
    _FAMILY_SPECS[name] = spec


def validate_op_graph(graph: OpGraph) -> None:
    """Validate node ids/groups and exact graph/composition coverage for both phases."""
    for phase, nodes, composition in (
        ("prefill", graph.prefill, graph.prefill_composition),
        ("decode", graph.decode, graph.decode_composition),
    ):
        for node in nodes:
            for expr in node.shape.values():
                validate_expr(expr)
            if node.cond is not None:
                validate_expr(node.cond)
        node_ids = [node.id for node in nodes]
        duplicates = sorted(
            {node_id for node_id in node_ids if node_ids.count(node_id) > 1}
        )
        unknown_groups = sorted(
            {
                node.layer_group
                for node in nodes
                if node.layer_group not in graph.layer_repeat
            }
        )
        if duplicates or unknown_groups:
            raise ValueError(
                f"{phase}: invalid op graph: duplicate_node_ids={duplicates}, "
                f"unknown_layer_groups={unknown_groups}"
            )
        if composition is None:
            raise ValueError(f"{phase}: op graph requires a declarative composition")
        validate_composition_contract(
            composition,
            node_ids=set(node_ids),
            layer_repeat=graph.layer_repeat,
            phase=phase,
        )


def resolve_family(architecture: str) -> str:
    """Map an HF ``architectures[0]`` string to its model family."""
    try:
        return ARCHITECTURE_TO_MODEL_FAMILY[architecture]
    except KeyError as exc:
        raise KeyError(
            f"no family mapping for architecture {architecture!r}; "
            "add it to ARCHITECTURE_TO_MODEL_FAMILY in models/families.py"
        ) from exc


def build_model_description(
    hf_id: str,
    backend: str = "sglang",
    *,
    family: str | None = None,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
    allow_download: bool = False,
    revision: str = "main",
    cache_dir: str | Path | None = None,
) -> ModelDescription:
    """Stage (A): HF ``config.json`` + family template -> :class:`ModelDescription`.

    Reuses ``load_model_config`` (and the per-family geometry extractor) so geometry stays
    HF-authoritative and never duplicates magic numbers.
    """
    # Import templates for their registration side effects.
    from simopus.sdk.estimator.models.umd import templates as _templates  # noqa: F401

    config_path = (
        Path(path).expanduser().resolve()
        if path is not None
        else resolve_model_config_path(
            hf_id,
            config_dir=config_dir,
            allow_download=allow_download,
            revision=revision,
            cache_dir=cache_dir,
        )
    )
    cfg = load_model_config(hf_id, path=config_path)
    architectures = cfg.get("architectures") or []
    if not architectures:
        raise KeyError(f"{hf_id}: config.json has no 'architectures'")
    architecture = str(architectures[0])

    fam = family or resolve_family(architecture)
    spec = _FAMILY_SPECS.get(fam)
    if spec is None:
        raise NotImplementedError(
            f"family {fam!r} (arch {architecture!r}) has no UMD template yet; "
            f"registered: {sorted(_FAMILY_SPECS)}"
        )

    geometry = dict(spec.build_geometry(hf_id, path=config_path, config_dir=None))
    # Preserve the limit from the exact loaded text configuration, including overrides.
    language = cfg.get("text_config")
    language = language if isinstance(language, Mapping) else cfg
    limit = language.get("max_position_embeddings")
    if type(limit) is int and limit > 0:
        geometry["max_position_embeddings"] = limit
    # Collection needs the HF id / architecture for model-coupled ops (e.g. MLA module).
    geometry.setdefault("model_path", hf_id)
    geometry.setdefault("architecture", architecture)
    op_graph = (
        spec.build_op_graph(geometry) if spec.build_op_graph is not None else None
    )
    if op_graph is not None:
        validate_op_graph(op_graph)
    return ModelDescription(
        model=hf_id,
        architecture=architecture,
        family=fam,
        backend=backend,
        geometry=geometry,
        runtime_vars=spec.runtime_vars,
        op_graph=op_graph,
    )
