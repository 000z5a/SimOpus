"""Shared enums and constants for the PerfDB."""

from __future__ import annotations


from enum import Enum


class DatabaseProfile(Enum):
    """How the measurements of the PerfDB were taken.

    ``FRAMEWORK`` is the only profile: every measurement is taken inside a serving
    framework and is scoped by GPU, backend and version.
    """

    FRAMEWORK = "framework"


class DatabaseMode(Enum):
    """How a cost is answered that the runs a prediction reads did not measure.

    ``SILICON`` refuses it. ``HYBRID`` answers it with the estimate its operation
    implements. ``SOL`` reads no run, so every cost is such an estimate from the
    hardware description.
    """

    SILICON = "silicon"
    HYBRID = "hybrid"
    SOL = "sol"


class GEMMQuantMode(Enum):
    """GEMM quantization modes (Phase 0 subset)."""

    bfloat16 = "bfloat16"
    fp8 = "fp8"
    fp8_block = "fp8_block"
    mxfp4 = "mxfp4"
    int8 = "int8"


class MoEQuantMode(Enum):
    """Weight quantization of the fused MoE operator (``quant`` of ``fused_moe``)."""

    fp8_block = "fp8_block"
    fp8 = "fp8"
    fp4 = "fp4"
    mxfp4 = "mxfp4"
    bfloat16 = "bfloat16"


# The values of kernel_source and what each names are rows of the PerfDB table
# ``kernel_source`` (simopus.sdk.perfdb.schema.registry).

# Default operator lib per op family when querying without explicit kernel_source.
OP_FAMILY_DEFAULT_LIB: dict[str, str] = {
    "gemm": "hipblaslt",
    "allreduce": "rccl",
    "attention": "aiter",
    "attn_prefill": "aiter",
    "attn_decode": "aiter",
    "fused_moe": "aiter",
    "mla_module": "aiter",
    "mla_prefill": "aiter",
    "mla_decode": "aiter",
    "kda_module": "triton",
}
