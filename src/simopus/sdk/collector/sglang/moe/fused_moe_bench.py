"""Fused MoE on the SGLang AITER serving path, prepared for the simple task.

The measured call is ``FusedMoE.forward`` through AITER (``ck::kernel_moe_gemm``), the
path serving takes; there is no Triton ``fused_moe`` path here. The weights are native
unquantized BF16, block FP8 or MXFP4 (``moe_aiter_bench`` builds the layer).
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from typing import Any

from simopus.sdk.collector.execution.device import require_rocm
from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.execution.native_environment import native_source_environment
from simopus.sdk.collector.sglang.runtime.log_watch import LogWatch
from simopus.sdk.collector.tasks.simple import Prepared
from simopus.sdk.contracts.runtime.execution import require_exec_mode

FUSED_MOE_DTYPES = frozenset({"bfloat16", "fp8_block", "fp4", "mxfp4"})
# The execution mode of a run point that names none: serving runs the decode MoE inside
# the decode CUDA graph, and eager execution adds launch and sort overhead to every layer.
DEFAULT_FUSED_MOE_EXEC_MODE = "cuda_graph"
# SGLang logs this when a fused-MoE shape has no tuned kernel configuration and falls back
# to a generic one: the measured kernel is then not the one serving would run.
DEFAULT_CONFIG_MESSAGE = r"default\s+MoE\s+kernel\s+config|sub-optimal"
# Fact of a run point: whether that message was logged while the point was built and run.
DEFAULT_CONFIG_FACT = "moe_default_kernel_config"


def parse_moe_distribution(distribution: str) -> tuple[str, float | None]:
    """Return the routing distribution and, for a power law, its exponent.

    Example:
        ``parse_moe_distribution("power_law_1.5")`` -> ``("power_law", 1.5)``
    """
    if distribution == "power_law":
        return "power_law", 1.01
    if distribution.startswith("power_law_"):
        return "power_law", float(distribution.removeprefix("power_law_"))
    return distribution, None


def prepare_fused_moe(inputs: Mapping[str, Any], fixture: Any = None) -> Prepared:
    """Prepare one fused-MoE run point for the simple task.

    ``inputs`` uses the plan field names: ``quant``, ``num_tokens``, ``hidden_size``,
    ``moe_intermediate_size``, ``num_experts_per_tok``, ``num_experts``,
    ``moe_tp_size``, ``moe_ep_size``, ``distribution``, plus ``kernel_source`` and
    optionally ``exec_mode``. ``num_experts`` is the routed-expert count; shared experts
    are measured with the surrounding MLP block.
    With ``exec_mode == "cuda_graph"``, and when the inputs name no execution mode, the
    forward is captured after warmup and the replay is timed, as serving runs the decode
    MoE inside the decode graph. With ``"eager"`` the forward is called directly.

    Raises:
        UnsupportedSiliconCase: the stack cannot run this shape.
        ValueError: ``exec_mode`` is not an execution mode.
    """
    exec_mode = str(inputs.get("exec_mode") or DEFAULT_FUSED_MOE_EXEC_MODE)
    require_exec_mode("exec_mode", exec_mode)
    require_rocm()
    quant, kernel_source = str(inputs["quant"]), str(inputs["kernel_source"])
    moe_tp_size, moe_ep_size = int(inputs["moe_tp_size"]), int(inputs["moe_ep_size"])
    num_experts = int(inputs["num_experts"])
    inter = int(inputs["moe_intermediate_size"])
    if quant not in FUSED_MOE_DTYPES:
        raise UnsupportedSiliconCase(f"unsupported MoE dtype {quant!r}")
    if kernel_source != "aiter":
        raise UnsupportedSiliconCase(f"unsupported MoE kernel_source {kernel_source!r}")
    if inter % moe_tp_size != 0 or num_experts % moe_ep_size != 0:
        raise UnsupportedSiliconCase("invalid MoE parallel slice for case geometry")
    try:
        import sglang  # noqa: F401
    except ImportError as exc:
        raise UnsupportedSiliconCase("SGLang is not installed") from exc

    import torch

    from simopus.sdk.collector.sglang.moe import moe_aiter_bench as bench
    from simopus.sdk.collector.sglang.runtime.sglang_server_mock import (
        prepare_sglang_moe_collector_env,
    )

    distribution, alpha = parse_moe_distribution(str(inputs["distribution"]))
    watch = LogWatch(DEFAULT_CONFIG_MESSAGE)
    stack = ExitStack()
    try:
        stack.enter_context(native_source_environment(kernel_source))
        prepare_sglang_moe_collector_env()
        stack.enter_context(bench._moe_runner_backend(bench.MoeRunnerBackend.AITER))
        stack.callback(bench.clear_moe_layer_cache)
        stack.enter_context(watch)
        try:
            forward = bench.build_fused_moe_forward(
                quant=quant,
                num_tokens=int(inputs["num_tokens"]),
                num_experts=num_experts // moe_ep_size,
                shard_intermediate_size=2 * inter // moe_tp_size,
                hidden_size=int(inputs["hidden_size"]),
                num_experts_per_tok=int(inputs["num_experts_per_tok"]),
                dtype=torch.bfloat16,
                distributed=distribution,
                moe_tp_size=moe_tp_size,
                moe_ep_size=moe_ep_size,
                global_num_experts=num_experts,
                power_law_alpha=alpha,
            )
        except torch.OutOfMemoryError as exc:
            raise UnsupportedSiliconCase(
                f"MoE {quant} out of memory: experts={num_experts} tp={moe_tp_size} "
                f"ep={moe_ep_size} tokens={inputs['num_tokens']}"
            ) from exc
    except BaseException:
        stack.close()
        raise
    return Prepared(
        calls={"kernel": forward},
        sync=torch.cuda.synchronize,
        close=stack.close,
        facts=lambda: {DEFAULT_CONFIG_FACT: watch.hit},
        graph=exec_mode == "cuda_graph",
    )
