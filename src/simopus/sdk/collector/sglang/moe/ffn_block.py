"""A dense MLP block as one target: gate, up and down projections.

The block is composed of the same SGLang GEMM kernels the single-GEMM Collection uses, sized
per rank, so a fused block matches the per-operation GEMMs of the fallback path.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import Any

from simopus.sdk.collector.execution.device import torch_sync
from simopus.sdk.collector.sglang.gemm.gemm_kernels import build_sglang_gemm_kernel
from simopus.sdk.collector.sglang.gemm.gemm_kernels import (
    dispatch_env_for_kernel_source,
)
from simopus.sdk.collector.sglang.shapes import GemmCase
from simopus.sdk.collector.tasks.simple import Prepared


def build_ffn_block_forward(
    *, m: int, hidden: int, inter: int, tp: int, quant: str
) -> Callable[[], None]:
    """Compose gate, up and down GEMM kernels (sharded per rank) into one forward.

    Example:
        ``build_ffn_block_forward(m=4, hidden=4096, inter=12288, tp=2, quant="fp8")``
        runs two ``4 x 6144 x 4096`` GEMMs and one ``4 x 4096 x 6144`` GEMM per call.
    """
    inter_per_rank = max(1, inter // max(1, tp))
    gate = build_sglang_gemm_kernel(
        GemmCase(m=m, n=inter_per_rank, k=hidden, quant=quant)
    )
    up = build_sglang_gemm_kernel(
        GemmCase(m=m, n=inter_per_rank, k=hidden, quant=quant)
    )
    down = build_sglang_gemm_kernel(
        GemmCase(m=m, n=hidden, k=inter_per_rank, quant=quant)
    )

    def forward() -> None:
        gate()
        up()
        down()

    return forward


def prepare_ffn_block(inputs: Mapping[str, Any], fixture: Any = None) -> Prepared:
    """Prepare one MLP-block run point for the simple task.

    ``inputs`` uses the plan field names ``num_tokens``, ``hidden_size``,
    ``intermediate_size``, ``tp_size``, ``quant`` and ``exec_mode``, plus ``kernel_source``.
    With ``exec_mode == "cuda_graph"`` the block is captured after warmup and the replay is
    timed.
    """
    stack = ExitStack()
    try:
        stack.enter_context(
            dispatch_env_for_kernel_source(str(inputs["kernel_source"]))
        )
        forward = build_ffn_block_forward(
            m=int(inputs["num_tokens"]),
            hidden=int(inputs["hidden_size"]),
            inter=int(inputs["intermediate_size"]),
            tp=int(inputs["tp_size"]),
            quant=str(inputs["quant"]),
        )
    except BaseException:
        stack.close()
        raise
    return Prepared(
        calls={"kernel": forward},
        sync=torch_sync,
        close=stack.close,
        graph=str(inputs.get("exec_mode", "cuda_graph")) == "cuda_graph",
    )
