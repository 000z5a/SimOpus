"""CPU descriptions of allocations made by the SGLang collection adapters.

These are necessary storage lower bounds, not a replacement for the framework's
allocator. Native repacking, workspaces and Graph pools remain explicit unknowns.
No serving model is loaded to assess an isolated operator task.
"""

from simopus.sdk.collector.assessment.contracts import MemoryRequirement
from simopus.sdk.estimator.resources.contracts import TensorStorage
from simopus.sdk.collector.sglang.gemm.inputs import (
    fp8_block_shape_supported,
    fp8_weight_chunk_rows,
)


def gemm_weight_bytes(n, k, quant):
    """Storage of a local GEMM's serialized weight and scale tensors."""
    if any(type(v) is not int or v < 1 for v in (n, k)):
        raise ValueError("GEMM dimensions must be positive integers")
    if quant == "bfloat16":
        return TensorStorage("plain", "bfloat16").bytes_for_shape((n, k))
    elif quant == "fp8_block":
        if not fp8_block_shape_supported(n=n, k=k):
            raise ValueError("native FP8 block GEMM requires n and k divisible by 128")
        return TensorStorage(
            "fp8_block", "float8_e4m3fn", (128, 128), "float32"
        ).bytes_for_shape((n, k))
    elif quant == "fp8":
        return TensorStorage(
            "fp8_tensor", "float8_e4m3fn", scale_dtype="float32"
        ).bytes_for_shape((n, k))
    raise ValueError(f"native SGLang GEMM does not implement quant={quant!r}")


def gemm_memory(shape, *, environment, kernel_sources):
    """Describe the selected probe, including its bounded FP32 preparation buffer."""
    m, n, k = shape["m"], shape["n"], shape["k"]
    quant = shape["quant"]
    if type(m) is not int or m < 1:
        raise ValueError("GEMM dimensions must be positive integers")
    weight = gemm_weight_bytes(n, k, quant)
    runtime = MemoryRequirement(
        "forward payload",
        weight + 2 * m * (k + n),
        0,
        "weight, BF16 input and output of this local GEMM; logical TP does not load a model",
        ("native packing/workspace", "timing and profiling allocations"),
    )
    if quant != "fp8_block":
        return (runtime,)
    # Activations are allocated later. Compare preparation and forward separately.
    return (
        runtime,
        MemoryRequirement(
            "synthetic weight construction",
            n * k,
            4 * k * fp8_weight_chunk_rows(n, k),
            "FP8 target plus one bounded FP32 chunk in synthetic_fp8_block_checkpoint_tensors",
            ("allocator overhead",),
        ),
    )


def allreduce_memory(shape, *, environment, kernel_sources):
    """Each rank owns the complete all-reduce payload; it is not divided by TP."""
    return (
        MemoryRequirement(
            "all-reduce payload",
            shape["size_bytes"],
            0,
            "one complete payload on every participating rank",
            ("native communication buffers", "Graph capture and timing allocations"),
        ),
    )


def calibration_memory(shape, *, environment, kernel_sources):
    """Storage of the actual fused add/RMSNorm calibration buffers."""
    hidden = shape["hidden_size"]
    tokens = shape["batch_size"] * shape["isl"]
    return (
        MemoryRequirement(
            "calibration forward",
            2 * (4 * tokens * hidden + hidden),
            0,
            "four BF16 activation/result buffers and one BF16 norm weight; iterations reuse them",
            ("native fused norm workspace and runtime context",),
            host_bytes=0,
        ),
    )
