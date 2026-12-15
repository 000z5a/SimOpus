"""Analytical model resources without the latency or accelerator runtime stack."""

from simopus.sdk.estimator.resources.contracts import (
    CacheAllocation,
    MemoryBudgetEstimate,
    MemoryBudgetPolicy,
    ModelResources,
    RankMemoryBudget,
    ResourceError,
    ResourceBuildOptions,
    ResourceProvenance,
    ResourceTensor,
    ResourceTopology,
    RuntimeAllocation,
    RuntimeMemoryBreakdown,
    RuntimeMemoryPolicy,
    TensorMemoryBreakdown,
    TensorPlacement,
    TensorStorage,
)
from simopus.sdk.estimator.resources.estimate import estimate_memory_budget
from simopus.sdk.estimator.resources.calibration import (
    MemoryCalibrationProfile,
    build_memory_calibration_profile,
    load_memory_calibration,
)
from simopus.sdk.estimator.resources.parameters import load_memory_parameters

__all__ = [
    "CacheAllocation",
    "MemoryBudgetEstimate",
    "MemoryBudgetPolicy",
    "MemoryCalibrationProfile",
    "ModelResources",
    "RankMemoryBudget",
    "ResourceError",
    "ResourceBuildOptions",
    "ResourceProvenance",
    "ResourceTensor",
    "ResourceTopology",
    "RuntimeAllocation",
    "RuntimeMemoryBreakdown",
    "RuntimeMemoryPolicy",
    "TensorMemoryBreakdown",
    "TensorPlacement",
    "TensorStorage",
    "estimate_memory_budget",
    "build_memory_calibration_profile",
    "load_memory_calibration",
    "load_memory_parameters",
]
