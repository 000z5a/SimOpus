"""CPU descriptions of the actual local FFN and routed-expert probes."""

from simopus.sdk.collector.assessment.contracts import MemoryRequirement
from simopus.sdk.collector.sglang.gemm.inputs import fp8_weight_chunk_rows
from simopus.sdk.collector.sglang.moe.inputs import FP8_WEIGHT_FILL_ELEMENTS
from simopus.sdk.collector.sglang.requirements import gemm_weight_bytes
from simopus.sdk.estimator.resources.contracts import TensorStorage


def ffn_memory(shape, *, environment, kernel_sources):
    m, hidden, inter, tp = (
        shape[k] for k in ("num_tokens", "hidden_size", "intermediate_size", "tp_size")
    )
    local = max(1, inter // max(1, tp))
    quant = shape["quant"]
    legs = ((local, hidden), (local, hidden), (hidden, local))
    weights = [gemm_weight_bytes(n, k, quant) for n, k in legs]
    inputs = [2 * m * k for _, k in legs]
    unknown = ["native GEMM packing/workspace and loading allocations"]
    if shape["exec_mode"] == "cuda_graph":
        unknown.append("native Graph pool and capture allocations")
    stages = [
        MemoryRequirement(
            "FFN forward",
            sum(weights) + sum(inputs) + 2 * m * max(hidden, local),
            0,
            "three retained GEMM weights/inputs plus the largest individual output; additional retained Graph outputs are unassessed",
            tuple(unknown),
        )
    ]
    if quant == "fp8_block":
        retained = 0
        for index, ((n, k), weight, activation) in enumerate(
            zip(legs, weights, inputs)
        ):
            stages.append(
                MemoryRequirement(
                    f"FFN weight construction {index + 1}",
                    retained + n * k,
                    4 * k * fp8_weight_chunk_rows(n, k),
                    "already-built GEMM weights/inputs coexist with the next FP8 target and bounded FP32 chunk",
                    ("native repacking and allocator overhead",),
                )
            )
            retained += weight + activation
    return tuple(stages)


def fused_moe_memory(shape, *, environment, kernel_sources):
    experts, tp, ep = (shape[k] for k in ("num_experts", "moe_tp_size", "moe_ep_size"))
    hidden, inter = shape["hidden_size"], shape["moe_intermediate_size"]
    if experts % ep or inter % tp:
        raise ValueError("invalid MoE parallel slice for case geometry")
    local, width = experts // ep, inter // tp
    quant = shape["quant"]
    if quant == "fp8_block":
        storage = TensorStorage("fp8_block", "float8_e4m3fn", (128, 128), "float32")
    elif quant == "bfloat16":
        storage = TensorStorage("plain", "bfloat16")
    elif quant in {"fp4", "mxfp4"}:
        storage = TensorStorage("mxfp4_group", "fp4", (1, 32), "uint8")
    else:
        raise ValueError(f"native MoE does not implement quant={quant!r}")
    matrices = ((local, 2 * width, hidden), (local, hidden, width))
    weights = sum(storage.bytes_for_shape(s) for s in matrices)
    largest_elements = max(local * n * k for _, n, k in matrices)
    temporary = (
        2 * min(largest_elements, FP8_WEIGHT_FILL_ELEMENTS)
        if quant == "fp8_block"
        else (0 if quant == "bfloat16" else (largest_elements + 1) // 2)
    )
    if quant == "fp8_block":
        # Scale initialization uses rand_like(..., float32) * .01 + .01.
        scale_bytes = max(
            storage.bytes_for_shape(s) - s[0] * s[1] * s[2] for s in matrices
        )
        temporary = max(temporary, 2 * scale_bytes)
    tokens, num_experts_per_tok = shape["num_tokens"], shape["num_experts_per_tok"]
    distribution = shape["distribution"]
    filtered = ep > 1 and distribution != "uniform"
    unknown = ["native expert padding, repacking and workspace"]
    if (shape.get("exec_mode") or "cuda_graph") == "cuda_graph":
        unknown.append("native Graph pool and capture allocations")
    if filtered:
        # Rank-0 token filtering is data-dependent. Never charge all submitted
        # hidden states as a necessary allocation or invent a zero-sized route.
        runtime = weights
        unknown.append("rank-0 routed input/output and top-k population")
    else:
        logit_item = 4 if distribution == "uniform" else 2
        runtime = (
            weights
            + 4 * tokens * hidden
            + 8 * tokens * num_experts_per_tok
            + logit_item * tokens * local
        )
    host = (
        8 * tokens * num_experts_per_tok * experts
        if distribution == "balanced"
        else None
    )
    stages = [
        MemoryRequirement(
            "MoE weight construction",
            weights,
            temporary,
            "all local routed experts and scales; in-place BF16 fill, bounded FP8 fill or one packed MXFP4 initialization tensor",
            ("native quantization repacking and CPU construction",),
        ),
        MemoryRequirement(
            "MoE forward",
            runtime,
            0,
            "local routed experts use actual EP and intermediate TP slicing; logical groups do not launch more GPUs",
            tuple(unknown),
            host_bytes=None,
        ),
    ]
    if host is not None:
        stages.append(
            MemoryRequirement(
                "MoE routing preparation",
                weights + (4 * tokens * experts if filtered else 0),
                0,
                "balanced CPU one-hot routing and, for EP, the global GPU router logits before rank-local filtering",
                ("other routing temporaries and data-dependent rank-local population",),
                host_bytes=host,
            )
        )
    return tuple(stages)
