"""Support registry (UMD doc §5.4): model capabilities and supported versions.

Collection is **model-decoupled**: a capability (GPU × backend × profile + supported version
patterns) plus the **set of supported models** determines one collection set. Each collection
binds an exact framework version explicitly. The registry also drives scan-grid defaults and
the ``simopus collector --list`` view.
"""

from __future__ import annotations
from simopus.sdk.perfdb.collect_plan import CollectTarget as CollectTarget

from collections.abc import Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from simopus.schema import SUPPORT_MATRIX_SCHEMA_VERSION


def _version_matches(version: str, rule: str) -> bool:
    """Whether ``version`` satisfies one support rule.

    A rule is an exact version or glob (``"0.5.17"``, ``"0.5.*"``) or, when it starts with
    a comparison operator, a version range (``">=0.5.21,<0.6"``).

    Example: ``_version_matches("0.5.22", ">=0.5.21,<0.6")`` -> ``True``;
    ``_version_matches("0.5.12", ">=0.5.21,<0.6")`` -> ``False``.
    """
    if rule[:1] not in "<>=!~":
        return fnmatchcase(version, rule)
    try:
        return SpecifierSet(rule).contains(Version(version), prereleases=True)
    except InvalidVersion:
        return False


@dataclass(frozen=True, slots=True)
class SupportCapability:
    """Supported GPU/backend/profile plus certified compatibility version patterns.

    A pattern such as ``0.5.*`` certifies the software capability. Collection and prediction still
    bind one exact version, while silicon/accuracy evidence records which exact version was run.
    """

    gpu: str
    backend: str
    profile: str = "framework"
    supported_versions: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.gpu}_{self.backend}_{self.profile}"

    def supports_version(self, version: str) -> bool:
        """Whether ``version`` matches a certified exact value, glob pattern or range."""
        return any(_version_matches(version, rule) for rule in self.supported_versions)

    def collection_target(self, version: str) -> "CollectTarget":
        """Bind this capability to one explicit framework version."""
        if not self.supports_version(version):
            raise ValueError(
                f"framework version {version!r} is not supported by capability {self.key!r}; "
                f"supported_versions={list(self.supported_versions)!r}"
            )
        return CollectTarget(
            gpu=self.gpu,
            backend=self.backend,
            version=version,
            profile=self.profile,
        )


@dataclass(frozen=True, slots=True)
class SupportEntry:
    """One supported model on one or more capabilities."""

    model: str
    family: str
    capabilities: tuple[str, ...]
    supported_versions: tuple[str, ...] = ()
    scan_grid_override: Mapping[str, list[int]] = field(default_factory=dict)

    def supports_version(self, version: str) -> bool:
        """Whether the model permits this exact capability-bound version."""
        return not self.supported_versions or any(
            _version_matches(version, rule) for rule in self.supported_versions
        )


@dataclass(frozen=True, slots=True)
class SupportRegistry:
    """Committed model support and version capability declarations."""

    capabilities: Mapping[str, SupportCapability]
    models: tuple[SupportEntry, ...]

    def capability(self, key: str) -> SupportCapability:
        try:
            return self.capabilities[key]
        except KeyError as exc:
            raise KeyError(
                f"unknown support capability {key!r}; known: {sorted(self.capabilities)}"
            ) from exc

    def entries_for_capability(self, capability_key: str) -> list[SupportEntry]:
        return [e for e in self.models if capability_key in e.capabilities]

    def entry_for_model(self, model: str) -> SupportEntry:
        for e in self.models:
            if e.model == model:
                return e
        raise KeyError(f"model {model!r} not in support registry")


# --- default committed registry ------------------------------------------------------
# Version is runtime input, not a code default. The capability declares which versions have
# been certified; collection binds one exact version explicitly.
_MI350X_SGLANG = SupportCapability(
    gpu="mi350x",
    backend="sglang",
    profile="framework",
    supported_versions=("0.5.*",),
)
_MI355X_SGLANG = SupportCapability(
    gpu="mi355x",
    backend="sglang",
    profile="framework",
    supported_versions=("0.5.*",),
)

DEFAULT_REGISTRY = SupportRegistry(
    capabilities={
        _MI350X_SGLANG.key: _MI350X_SGLANG,
        _MI355X_SGLANG.key: _MI355X_SGLANG,
    },
    models=(
        SupportEntry(
            model="Qwen/Qwen3-32B-FP8",
            family="LLAMA",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
        ),
        SupportEntry(
            model="deepseek-ai/DeepSeek-R1",
            family="DEEPSEEK",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
        ),
        SupportEntry(
            model="Qwen/Qwen3.5-397B-A17B",
            family="QWEN35",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
        ),
        SupportEntry(
            model="amd/Qwen3.8-2.4T-A95B-Quark-MXFP4",
            family="QWEN35",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
        ),
        SupportEntry(
            model="Qwen/Qwen3.8-Flash-Next",
            family="QWEN4EXP",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
            # The release whose model code realizes its layers.
            supported_versions=(">=0.5.22,<0.6",),
        ),
        SupportEntry(
            model="moonshotai/Kimi-K3",
            family="KIMIK3",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
            # Cover both the historical 4P+4D TP4/EP2 prediction envelope and
            # the loadable single-node TP8/EP1 serving envelope. P is the
            # cached prefix; collection stores the extend S-P, which is what
            # prefix-cache prediction queries. This Cartesian prefix list stays
            # inside the 8k recipes. The 16k chunk queries, including the
            # remainder of a 32k request and the later chunks of a cold 48k or
            # 64k request, are exact points added by the collect plan.
            # G is the decode prefix. The published scenarios walk from each
            # isl through isl+osl-2, so the grid keeps those starts and the
            # next anchor (1536 for 1k-512, 3072 for 2k-1k, 9216 for 8k-1k,
            # 32894 for 32k-128) plus the long contexts already on the family grid.
            scan_grid_override={
                "tp": [3, 4, 6, 8],
                "P": [0, 512, 2048],
                "G": [0, 512, 1024, 1536, 2048, 3072, 8192, 9216, 32768, 32894, 131072],
            },
        ),
        SupportEntry(
            model="deepseek-ai/DeepSeek-V4-Pro",
            family="DEEPSEEKV4",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
            supported_versions=(">=0.5.17,<0.6",),
            scan_grid_override={"tp": [8], "ep": [1]},
        ),
        SupportEntry(
            model="deepseek-ai/DeepSeek-V4.1-Flash",
            family="DEEPSEEKV41",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
            supported_versions=(">=0.5.21,<0.6",),
        ),
        SupportEntry(
            model="deepseek-ai/DeepSeek-V3.2",
            family="DEEPSEEKV32",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
        ),
        SupportEntry(
            model="zai-org/GLM-5.2",
            family="DEEPSEEKV32",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
        ),
        SupportEntry(
            model="amd/GLM-5.2-MXFP4",
            family="DEEPSEEKV32",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
        ),
        SupportEntry(
            model="zai-org/GLM-5.3",
            family="DEEPSEEKV32",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
        ),
        SupportEntry(
            model="amd/DeepSeek-R1-0528-MXFP4",
            family="DEEPSEEK",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
            supported_versions=(">=0.5.12,<0.6",),
            scan_grid_override={
                "B": [4, 8, 16, 32, 64],
                "S": [128, 512, 1024, 4096, 8192],
                "G": [8192, 9216],
                "tp": [4, 8],
                "ep": [1],
            },
        ),
        SupportEntry(
            model="zai-org/GLM-5.3-Flash",
            family="GLM5NEXT",
            capabilities=(_MI350X_SGLANG.key, _MI355X_SGLANG.key),
            # SGLang 0.5.22 has the model class, Glm5NextForConditionalGeneration.
            supported_versions=(">=0.5.22,<0.6",),
        ),
        # Other Q3 roadmap models register here only after gate sign-off.
    ),
)

DEFAULT_CAPABILITY_KEY = _MI350X_SGLANG.key


def render_support_matrix(
    registry: "SupportRegistry" = DEFAULT_REGISTRY, *, fmt: str = "md"
) -> str:
    """Render the registry as a model × platform table (UMD doc §5.4).

    Shows family, capability (gpu/backend/profile/version patterns), and whether the model declares an
    explicit latency-composition tree. ``fmt`` is ``md`` or ``json``.
    """
    from simopus.sdk.estimator.models.umd.description import build_model_description

    rows = []
    for e in registry.models:
        graph = build_model_description(e.model).op_graph
        has_composition = graph is not None and (
            graph.prefill_composition is not None
            or graph.decode_composition is not None
        )
        for capability_key in e.capabilities:
            capability = registry.capabilities[capability_key]
            rows.append(
                {
                    "model": e.model,
                    "family": e.family,
                    "gpu": capability.gpu,
                    "backend": capability.backend,
                    "profile": capability.profile,
                    "supported_versions": list(
                        e.supported_versions or capability.supported_versions
                    ),
                    "predictor": "op-graph + composition"
                    if has_composition
                    else "op-graph",
                }
            )
    if fmt == "json":
        import json

        return (
            json.dumps(
                {
                    "schema_version": SUPPORT_MATRIX_SCHEMA_VERSION,
                    "support_matrix": rows,
                },
                indent=2,
            )
            + "\n"
        )
    lines = [
        "# SimOpus support matrix (UMD)",
        "",
        "| model | family | gpu | backend | profile | supported versions | estimator |",
        "|-------|--------|-----|---------|---------|--------------------|-----------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['family']} | {r['gpu']} | {r['backend']} | "
            f"{r['profile']} | {', '.join(r['supported_versions'])} | {r['predictor']} |"
        )
    return "\n".join(lines) + "\n"
