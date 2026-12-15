"""UMD family templates, symbolic operations, composition and CollectPlan.

See ``docs/developer/architecture/umd.md`` for the common model workflow.
"""

from importlib import import_module

from simopus.sdk.estimator.models.umd.description import (
    ARCHITECTURE_TO_MODEL_FAMILY,
    FamilySpec,
    ModelDescription,
    OpGraph,
    OpNode,
    bind_runtime_point,
    build_model_description,
    read_model_description,
    register_family,
    resolve_family,
    write_model_description,
)
from simopus.sdk.estimator.models.umd.expr import UmdExprError, evaluate, evaluate_shape
from simopus.sdk.perfdb.collect_plan import (
    CollectPlan,
    CollectTaskGroup,
    collect_plan_summary_md,
    load_collect_plan,
    write_collect_plan,
)
from simopus.sdk.estimator.models.umd.collect_plan import (
    generate_collect_plan,
    generate_module_collect_plan,
    generate_prepared_collect_plan,
)
from simopus.sdk.estimator.models.umd.trace import (
    OpTrace,
    build_op_trace,
    read_op_trace,
    resolve_op_trace,
    write_op_trace,
)
from simopus.sdk.estimator.results.prediction import (
    DatabaseProvenance,
    InterpolationAxis,
    NodeEvidence,
    PredictionResult,
    QueryEvidence,
    SamplingInfo,
    SubstitutionEvidence,
    read_prediction_result,
    write_prediction_result,
)
from simopus.sdk.perfdb.collect_plan import CollectTarget
from simopus.sdk.estimator.models.umd.support_registry import (
    DEFAULT_CAPABILITY_KEY,
    DEFAULT_REGISTRY,
    SupportCapability,
    SupportEntry,
    SupportRegistry,
)

_EXPORTS = {
    "UMDStaticModel": "simopus.sdk.estimator.models.umd.umd_static",
    "build_umd_static_model": "simopus.sdk.estimator.models.umd.umd_static",
}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ARCHITECTURE_TO_MODEL_FAMILY",
    "CollectPlan",
    "CollectTaskGroup",
    "CollectTarget",
    "DEFAULT_CAPABILITY_KEY",
    "DEFAULT_REGISTRY",
    "DatabaseProvenance",
    "FamilySpec",
    "ModelDescription",
    "InterpolationAxis",
    "NodeEvidence",
    "OpGraph",
    "OpNode",
    "OpTrace",
    "PredictionResult",
    "QueryEvidence",
    "SamplingInfo",
    "SubstitutionEvidence",
    "SupportCapability",
    "SupportEntry",
    "SupportRegistry",
    "UMDStaticModel",
    "UmdExprError",
    "build_model_description",
    "bind_runtime_point",
    "build_op_trace",
    "build_umd_static_model",
    "collect_plan_summary_md",
    "evaluate",
    "evaluate_shape",
    "generate_collect_plan",
    "generate_module_collect_plan",
    "generate_prepared_collect_plan",
    "load_collect_plan",
    "register_family",
    "read_model_description",
    "read_op_trace",
    "read_prediction_result",
    "resolve_family",
    "resolve_op_trace",
    "write_collect_plan",
    "write_model_description",
    "write_op_trace",
    "write_prediction_result",
]
