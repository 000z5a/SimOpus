"""Storage-neutral persisted contracts for PerfDB, prediction and real-run releases.

Field and compatibility reference: ``docs/developer/reference/schemas.md``.

This module owns data shapes, strict parsing, and cross-manifest identity checks. It deliberately
does not own storage transport, workflow execution, release publication, or frontend rendering.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from packaging.version import InvalidVersion, Version

from simopus.utils.validation import (
    require_commit,
    require_enum,
    require_id,
    require_int,
    require_list,
    require_mapping,
    require_number,
    require_optional_commit,
    require_optional_string,
    require_relative_path,
    require_unique,
    require_utc_timestamp,
)
from simopus.schema import (
    DASHBOARD_METRICS_SCHEMA_VERSION,
    DASHBOARD_PERFORMANCE_POINT_SCHEMA_VERSION,
    DASHBOARD_PREDICTION_RUN_SCHEMA_VERSION,
    DASHBOARD_REAL_RUN_SCHEMA_VERSION,
    PREDICTION_QUERY_RESOLUTIONS,
    SchemaValidationError,
    require_exact_fields,
    require_schema_version,
    require_string,
)
from simopus.sdk.contracts.artifacts import Artifact as Artifact
from simopus.sdk.contracts.artifacts import _JsonContract as _JsonContract
from simopus.sdk.contracts.artifacts import read_json_payload as read_json_payload
from simopus.sdk.contracts.artifacts import write_json_contract as write_json_contract

RUN_STATUSES = frozenset({"succeeded", "partial", "failed"})
VISIBILITIES = frozenset({"internal", "public"})


AGGREGATIONS = frozenset({"mean", "median", "p50"})
METRICS_SCHEMA_VERSION = DASHBOARD_METRICS_SCHEMA_VERSION
POINT_SOURCES = frozenset({"silicon", "empirical", "sol", "mixed", "measured"})
POINT_RESOLUTIONS = PREDICTION_QUERY_RESOLUTIONS | {"measured"}


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    model_id: str
    revision: str

    def __post_init__(self) -> None:
        require_string(self.model_id, contract="dashboard.model", field_name="id")
        require_commit(
            self.revision,
            "dashboard.model.revision",
        )

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.model_id, "revision": self.revision}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelIdentity":
        require_exact_fields(
            data,
            contract="dashboard.model",
            required={"id", "revision"},
        )
        return cls(
            model_id=require_string(
                data["id"], contract="dashboard.model", field_name="id"
            ),
            revision=require_commit(data["revision"], "dashboard.model.revision"),
        )


@dataclass(frozen=True, slots=True)
class PlatformCapability:
    gpu: str
    gpu_count: int
    topology: str

    def __post_init__(self) -> None:
        require_id(self.gpu, "dashboard.platform.gpu")
        require_int(self.gpu_count, "dashboard.platform.gpu_count", minimum=1)
        require_id(self.topology, "dashboard.platform.topology")

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu": self.gpu,
            "gpu_count": self.gpu_count,
            "topology": self.topology,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlatformCapability":
        require_exact_fields(
            data,
            contract="dashboard.platform",
            required={"gpu", "gpu_count", "topology"},
        )
        return cls(
            gpu=require_id(data["gpu"], "dashboard.platform.gpu"),
            gpu_count=require_int(
                data["gpu_count"],
                "dashboard.platform.gpu_count",
                minimum=1,
            ),
            topology=require_id(data["topology"], "dashboard.platform.topology"),
        )


@dataclass(frozen=True, slots=True)
class FrameworkIdentity:
    """A serving framework and its release, such as SGLang 0.5.22."""

    name: str
    version: str

    def __post_init__(self) -> None:
        require_id(self.name, "dashboard.framework.name")
        version = require_string(
            self.version,
            contract="dashboard.framework",
            field_name="version",
        )
        try:
            Version(version)
        except InvalidVersion as exc:
            raise SchemaValidationError(
                "dashboard.framework.version must be one exact PEP 440 version"
            ) from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, authored: bool = False
    ) -> "FrameworkIdentity":
        """Read a framework identity, of an authored recipe when ``authored`` is set.

        A record that SimOpus wrote before recipes stopped naming a container image also
        holds ``image``, which is not read; an authored recipe names none.
        """
        require_exact_fields(
            data,
            contract="dashboard.framework",
            required={"name", "version"},
            optional=set() if authored else {"image"},
        )
        return cls(
            name=require_id(data["name"], "dashboard.framework.name"),
            version=require_string(
                data["version"],
                contract="dashboard.framework",
                field_name="version",
            ),
        )


def _validate_artifacts(
    artifacts: Sequence[Artifact],
    contract: str,
    *,
    required_paths: frozenset[str] = frozenset(),
) -> None:
    paths = tuple(artifact.path for artifact in artifacts)
    require_unique(paths, f"{contract}.artifacts")
    missing = required_paths - set(paths)
    if missing:
        raise SchemaValidationError(
            f"{contract}.artifacts missing required paths {sorted(missing)}"
        )


def _validate_case_ids(case_ids: Sequence[str], contract: str, status: str) -> None:
    if status == "failed" and not case_ids:
        return
    normalized = tuple(require_id(value, contract) for value in case_ids)
    require_unique(normalized, contract)


def _validate_url(value: str | None, contract: str) -> None:
    if value is None:
        return
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.netloc:
        raise SchemaValidationError(f"{contract} must be an HTTPS URL")


@dataclass(frozen=True, slots=True)
class PredictionRunManifest:
    release_id: str
    created_at: str
    status: str
    visibility: str
    recipe_id: str
    case_ids: tuple[str, ...]
    simopus_commit: str | None
    perfdb_release_id: str
    metrics_schema_version: int
    artifacts: tuple[Artifact, ...]

    def __post_init__(self) -> None:
        require_id(self.release_id, "dashboard.prediction_run.release_id")
        require_utc_timestamp(self.created_at, "dashboard.prediction_run.created_at")
        require_enum(self.status, RUN_STATUSES, "dashboard.prediction_run.status")
        require_enum(
            self.visibility,
            VISIBILITIES,
            "dashboard.prediction_run.visibility",
        )
        require_id(self.recipe_id, "dashboard.prediction_run.recipe_id")
        _validate_case_ids(
            self.case_ids, "dashboard.prediction_run.case_ids", self.status
        )
        require_optional_commit(
            self.simopus_commit,
            "dashboard.prediction_run.simopus_commit",
        )
        require_id(
            self.perfdb_release_id,
            "dashboard.prediction_run.perfdb_release_id",
        )
        if self.metrics_schema_version != METRICS_SCHEMA_VERSION:
            raise SchemaValidationError(
                "dashboard.prediction_run.metrics_schema_version is unsupported"
            )
        _validate_artifacts(
            self.artifacts,
            "dashboard.prediction_run",
            required_paths=(
                frozenset({"expanded-cases.json", "prediction-points.jsonl"})
                if self.status == "succeeded"
                else frozenset()
            ),
        )

    @property
    def measurement_type(self) -> str:
        return "model_forward"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DASHBOARD_PREDICTION_RUN_SCHEMA_VERSION,
            "release_id": self.release_id,
            "created_at": self.created_at,
            "status": self.status,
            "visibility": self.visibility,
            "measurement_type": self.measurement_type,
            "recipe_id": self.recipe_id,
            "case_ids": sorted(self.case_ids),
            "simopus_commit": self.simopus_commit,
            "perfdb_release_id": self.perfdb_release_id,
            "metrics_schema_version": self.metrics_schema_version,
            "artifacts": [
                artifact.to_dict()
                for artifact in sorted(self.artifacts, key=lambda value: value.path)
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PredictionRunManifest":
        require_schema_version(
            data,
            contract="dashboard.prediction_run",
            expected=DASHBOARD_PREDICTION_RUN_SCHEMA_VERSION,
        )
        required = {
            "schema_version",
            "release_id",
            "created_at",
            "status",
            "visibility",
            "measurement_type",
            "recipe_id",
            "case_ids",
            "simopus_commit",
            "perfdb_release_id",
            "metrics_schema_version",
            "artifacts",
        }
        require_exact_fields(
            data, contract="dashboard.prediction_run", required=required
        )
        if data["measurement_type"] != "model_forward":
            raise SchemaValidationError(
                "prediction run measurement_type must be 'model_forward'"
            )
        return cls(
            release_id=require_id(
                data["release_id"], "dashboard.prediction_run.release_id"
            ),
            created_at=require_utc_timestamp(
                data["created_at"], "dashboard.prediction_run.created_at"
            ),
            status=require_enum(
                data["status"],
                RUN_STATUSES,
                "dashboard.prediction_run.status",
            ),
            visibility=require_enum(
                data["visibility"],
                VISIBILITIES,
                "dashboard.prediction_run.visibility",
            ),
            recipe_id=require_id(
                data["recipe_id"], "dashboard.prediction_run.recipe_id"
            ),
            case_ids=tuple(
                require_id(value, "dashboard.prediction_run.case_id")
                for value in require_list(
                    data["case_ids"], "dashboard.prediction_run.case_ids"
                )
            ),
            simopus_commit=require_optional_commit(
                data["simopus_commit"],
                "dashboard.prediction_run.simopus_commit",
            ),
            perfdb_release_id=require_id(
                data["perfdb_release_id"],
                "dashboard.prediction_run.perfdb_release_id",
            ),
            metrics_schema_version=require_int(
                data["metrics_schema_version"],
                "dashboard.prediction_run.metrics_schema_version",
                minimum=1,
            ),
            artifacts=tuple(
                Artifact.from_dict(
                    require_mapping(item, "dashboard.prediction_run.artifact")
                )
                for item in require_list(
                    data["artifacts"], "dashboard.prediction_run.artifacts"
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class RealRunManifest:
    release_id: str
    created_at: str
    status: str
    visibility: str
    recipe_id: str
    case_ids: tuple[str, ...]
    simopus_commit: str
    metrics_schema_version: int
    observed_model: ModelIdentity
    observed_platform: PlatformCapability
    observed_framework: FrameworkIdentity
    runtime_stack: Mapping[str, Any]
    workflow_run_url: str | None
    warmup_runs: int
    repetitions: int
    aggregation: str
    artifacts: tuple[Artifact, ...]

    def __post_init__(self) -> None:
        require_id(self.release_id, "dashboard.real_run.release_id")
        require_utc_timestamp(self.created_at, "dashboard.real_run.created_at")
        require_enum(self.status, RUN_STATUSES, "dashboard.real_run.status")
        require_enum(self.visibility, VISIBILITIES, "dashboard.real_run.visibility")
        require_id(self.recipe_id, "dashboard.real_run.recipe_id")
        _validate_case_ids(self.case_ids, "dashboard.real_run.case_ids", self.status)
        require_commit(self.simopus_commit, "dashboard.real_run.simopus_commit")
        if self.metrics_schema_version != METRICS_SCHEMA_VERSION:
            raise SchemaValidationError(
                "dashboard.real_run.metrics_schema_version is unsupported"
            )
        require_mapping(self.runtime_stack, "dashboard.real_run.runtime_stack")
        _validate_url(self.workflow_run_url, "dashboard.real_run.workflow_run_url")
        require_int(self.warmup_runs, "dashboard.real_run.warmup_runs", minimum=0)
        require_int(self.repetitions, "dashboard.real_run.repetitions", minimum=1)
        require_enum(self.aggregation, AGGREGATIONS, "dashboard.real_run.aggregation")
        _validate_artifacts(
            self.artifacts,
            "dashboard.real_run",
            required_paths=(
                frozenset({"expanded-cases.json", "real-run-points.jsonl"})
                if self.status == "succeeded"
                else frozenset()
            ),
        )

    @property
    def measurement_type(self) -> str:
        return "real_serving"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DASHBOARD_REAL_RUN_SCHEMA_VERSION,
            "release_id": self.release_id,
            "created_at": self.created_at,
            "status": self.status,
            "visibility": self.visibility,
            "measurement_type": self.measurement_type,
            "recipe_id": self.recipe_id,
            "case_ids": sorted(self.case_ids),
            "simopus_commit": self.simopus_commit,
            "metrics_schema_version": self.metrics_schema_version,
            "observed_model": self.observed_model.to_dict(),
            "observed_platform": self.observed_platform.to_dict(),
            "observed_framework": self.observed_framework.to_dict(),
            "runtime_stack": dict(self.runtime_stack),
            "workflow_run_url": self.workflow_run_url,
            "warmup_runs": self.warmup_runs,
            "repetitions": self.repetitions,
            "aggregation": self.aggregation,
            "artifacts": [
                artifact.to_dict()
                for artifact in sorted(self.artifacts, key=lambda value: value.path)
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RealRunManifest":
        require_schema_version(
            data,
            contract="dashboard.real_run",
            expected=DASHBOARD_REAL_RUN_SCHEMA_VERSION,
        )
        required = {
            "schema_version",
            "release_id",
            "created_at",
            "status",
            "visibility",
            "measurement_type",
            "recipe_id",
            "case_ids",
            "simopus_commit",
            "metrics_schema_version",
            "observed_model",
            "observed_platform",
            "observed_framework",
            "runtime_stack",
            "workflow_run_url",
            "warmup_runs",
            "repetitions",
            "aggregation",
            "artifacts",
        }
        require_exact_fields(data, contract="dashboard.real_run", required=required)
        if data["measurement_type"] != "real_serving":
            raise SchemaValidationError(
                "real run measurement_type must be 'real_serving'"
            )
        runtime_stack = require_mapping(
            data["runtime_stack"], "dashboard.real_run.runtime_stack"
        )
        workflow_url = require_optional_string(
            data["workflow_run_url"],
            "dashboard.real_run.workflow_run_url",
        )
        return cls(
            release_id=require_id(data["release_id"], "dashboard.real_run.release_id"),
            created_at=require_utc_timestamp(
                data["created_at"], "dashboard.real_run.created_at"
            ),
            status=require_enum(
                data["status"], RUN_STATUSES, "dashboard.real_run.status"
            ),
            visibility=require_enum(
                data["visibility"],
                VISIBILITIES,
                "dashboard.real_run.visibility",
            ),
            recipe_id=require_id(data["recipe_id"], "dashboard.real_run.recipe_id"),
            case_ids=tuple(
                require_id(value, "dashboard.real_run.case_id")
                for value in require_list(
                    data["case_ids"], "dashboard.real_run.case_ids"
                )
            ),
            simopus_commit=require_commit(
                data["simopus_commit"],
                "dashboard.real_run.simopus_commit",
            ),
            metrics_schema_version=require_int(
                data["metrics_schema_version"],
                "dashboard.real_run.metrics_schema_version",
                minimum=1,
            ),
            observed_model=ModelIdentity.from_dict(
                require_mapping(
                    data["observed_model"],
                    "dashboard.real_run.observed_model",
                )
            ),
            observed_platform=PlatformCapability.from_dict(
                require_mapping(
                    data["observed_platform"],
                    "dashboard.real_run.observed_platform",
                )
            ),
            observed_framework=FrameworkIdentity.from_dict(
                require_mapping(
                    data["observed_framework"],
                    "dashboard.real_run.observed_framework",
                )
            ),
            runtime_stack=dict(runtime_stack),
            workflow_run_url=workflow_url,
            warmup_runs=require_int(
                data["warmup_runs"],
                "dashboard.real_run.warmup_runs",
                minimum=0,
            ),
            repetitions=require_int(
                data["repetitions"],
                "dashboard.real_run.repetitions",
                minimum=1,
            ),
            aggregation=require_enum(
                data["aggregation"],
                AGGREGATIONS,
                "dashboard.real_run.aggregation",
            ),
            artifacts=tuple(
                Artifact.from_dict(require_mapping(item, "dashboard.real_run.artifact"))
                for item in require_list(
                    data["artifacts"], "dashboard.real_run.artifacts"
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Nonnegative metrics; zero can encode N/A under the case's metric convention."""

    ttft_ms: float
    tpot_ms: float
    request_throughput_per_second: float
    tokens_per_second_per_gpu: float
    tokens_per_second_per_user: float

    def __post_init__(self) -> None:
        for field in self.__dataclass_fields__:
            value = require_number(
                getattr(self, field),
                f"dashboard.performance_metrics.{field}",
                minimum=0,
            )
            object.__setattr__(self, field, value)

    def to_dict(self) -> dict[str, Any]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PerformanceMetrics":
        fields = set(cls.__dataclass_fields__)
        require_exact_fields(
            data, contract="dashboard.performance_metrics", required=fields
        )
        return cls(
            **{
                field: require_number(
                    data[field],
                    f"dashboard.performance_metrics.{field}",
                    minimum=0,
                )
                for field in fields
            }
        )


@dataclass(frozen=True, slots=True)
class PerformancePoint:
    run_release_id: str
    case_id: str
    measurement_type: str
    source: str
    resolutions: tuple[str, ...]
    metrics: PerformanceMetrics
    evidence_path: str

    def __post_init__(self) -> None:
        require_id(self.run_release_id, "dashboard.performance_point.run_release_id")
        require_id(self.case_id, "dashboard.performance_point.case_id")
        require_enum(
            self.measurement_type,
            frozenset({"model_forward", "real_serving"}),
            "dashboard.performance_point.measurement_type",
        )
        require_enum(self.source, POINT_SOURCES, "dashboard.performance_point.source")
        if self.measurement_type == "real_serving" and self.source != "measured":
            raise SchemaValidationError(
                "real-serving performance points require measured source"
            )
        if self.measurement_type == "model_forward" and self.source == "measured":
            raise SchemaValidationError(
                "model-forward performance points cannot use measured source"
            )
        require_unique(self.resolutions, "dashboard.performance_point.resolutions")
        for resolution in self.resolutions:
            require_enum(
                resolution,
                POINT_RESOLUTIONS,
                "dashboard.performance_point.resolution",
            )
        object.__setattr__(self, "resolutions", tuple(sorted(self.resolutions)))
        if self.measurement_type == "real_serving" and self.resolutions != (
            "measured",
        ):
            raise SchemaValidationError(
                "real-serving performance points require measured resolution"
            )
        if self.measurement_type == "model_forward" and "measured" in self.resolutions:
            raise SchemaValidationError(
                "model-forward performance points cannot use measured resolution"
            )
        require_relative_path(
            self.evidence_path,
            "dashboard.performance_point.evidence_path",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DASHBOARD_PERFORMANCE_POINT_SCHEMA_VERSION,
            "run_release_id": self.run_release_id,
            "case_id": self.case_id,
            "measurement_type": self.measurement_type,
            "source": self.source,
            "resolutions": sorted(self.resolutions),
            "metrics": self.metrics.to_dict(),
            "evidence_path": self.evidence_path,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PerformancePoint":
        require_schema_version(
            data,
            contract="dashboard.performance_point",
            expected=DASHBOARD_PERFORMANCE_POINT_SCHEMA_VERSION,
        )
        require_exact_fields(
            data,
            contract="dashboard.performance_point",
            required={
                "schema_version",
                "run_release_id",
                "case_id",
                "measurement_type",
                "source",
                "resolutions",
                "metrics",
                "evidence_path",
            },
        )
        return cls(
            run_release_id=require_id(
                data["run_release_id"],
                "dashboard.performance_point.run_release_id",
            ),
            case_id=require_id(data["case_id"], "dashboard.performance_point.case_id"),
            measurement_type=require_enum(
                data["measurement_type"],
                frozenset({"model_forward", "real_serving"}),
                "dashboard.performance_point.measurement_type",
            ),
            source=require_enum(
                data["source"],
                POINT_SOURCES,
                "dashboard.performance_point.source",
            ),
            resolutions=tuple(
                require_enum(
                    resolution,
                    POINT_RESOLUTIONS,
                    "dashboard.performance_point.resolution",
                )
                for resolution in require_list(
                    data["resolutions"],
                    "dashboard.performance_point.resolutions",
                )
            ),
            metrics=PerformanceMetrics.from_dict(
                require_mapping(data["metrics"], "dashboard.performance_point.metrics")
            ),
            evidence_path=require_relative_path(
                data["evidence_path"],
                "dashboard.performance_point.evidence_path",
            ),
        )
