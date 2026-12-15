"""SGLang's complete LatentMoE module in a rank group: fixture and builder.

The measured callable is ``KimiK3MoE.forward``: router, shared experts, latent
projections, routed experts, normalization and the tensor-parallel all-reduce. The module
is built from the model's configuration with synthetic weights (no checkpoint) and driven
with inputs that realize balanced routing through the real router and grouped TopK.

Every rank of the launch builds the module in genuine SGLang parallel groups, a single
rank included: the module calls the group's all-reduce at every width, so one rank runs in
a real one-rank group. The ``moe_tp_size * moe_ep_size`` ranks form one tensor-parallel
group, and with ``moe_ep_size`` above 1 every rank holds ``num_experts / moe_ep_size``
whole experts, as SGLang's ``--tp-size N --ep-size moe_ep_size`` without an all-to-all
backend runs them. Costs are never scaled from another width.

Example of the Collection that uses this module::

    TorchrunTask(builder="...moe.kimik3_latent_moe_bench:prepare_latent_moe",
                 fixture="...moe.kimik3_latent_moe_bench:latent_moe_group",
                 ranks=("moe_tp_size", "moe_ep_size"), exit="hard")
"""

from __future__ import annotations

import importlib
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.sglang.runtime.distributed_cleanup import (
    release_message_queue,
)
from simopus.sdk.collector.tasks.simple import Prepared
from simopus.sdk.estimator.models.model_config import load_model_config
from simopus.sdk.perfdb.dispatch import kernel_source_env

# Plan field -> key of the module configuration that has to agree with it.
_GEOMETRY = {
    "hidden_size": "hidden_size",
    "routed_expert_hidden_size": "routed_expert_hidden_size",
    "num_experts": "num_experts",
    "num_shared_experts": "num_shared_experts",
    "num_experts_per_tok": "num_experts_per_token",
    "moe_intermediate_size": "moe_intermediate_size",
}


@dataclass(frozen=True, slots=True)
class LatentMoeGroup:
    """What a rank knows about its launch.

    ``warmups`` is the number of eager executions that precede a graph capture.
    ``work_dir`` holds the files of the launch.
    """

    world_size: int
    rank: int
    warmups: int
    work_dir: str

    def close(self) -> None:
        """Release what this rank alone can release: the message queue of the
        tensor-parallel group that the first run point built.

        The process groups stay as they are. Destroying them takes every rank of the
        group, and a rank of this Collection leaves without that teardown.
        """
        release_message_queue()


def latent_moe_group(context: Any) -> LatentMoeGroup:
    """Fixture of the torchrun task: describe the rank group ``torchrun`` started.

    The SGLang groups are built with the first run point, whose inputs name their widths.
    """
    rank = int(os.environ.get("RANK", "0"))
    return LatentMoeGroup(
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        rank=rank,
        warmups=max(pass_.warmups for pass_ in context.collection.passes),
        work_dir=str(context.work_dir),
    )


def module_config(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return the text-backbone configuration of the model the run point names.

    The module is built from the model's own configuration, so a run point that asks for
    another geometry cannot be executed.

    Raises:
        UnsupportedSiliconCase: an input disagrees with the model configuration.
    """
    config = dict(load_model_config(str(inputs["model_path"]))["text_config"])
    differing = {
        name: (inputs[name], config.get(key))
        for name, key in _GEOMETRY.items()
        if name in inputs and inputs[name] != config.get(key)
    }
    if differing:
        raise UnsupportedSiliconCase(
            f"LatentMoE geometry differs from the configuration of "
            f"{inputs['model_path']} (requested, configured): {differing}"
        )
    return config


def require_supported(inputs: Mapping[str, Any], group: LatentMoeGroup) -> None:
    """Reject the inputs this module cannot execute, before any GPU import.

    Raises:
        UnsupportedSiliconCase: naming the input the mechanics have no path for.
        ValueError: the run point needs another number of ranks than the launch has.
    """
    tp, ep = int(inputs["moe_tp_size"]), int(inputs["moe_ep_size"])
    if tp * ep != group.world_size:
        raise ValueError(
            f"run point needs {tp * ep} ranks but the group has {group.world_size}"
        )
    if str(inputs["kernel_source"]) != "aiter":
        raise UnsupportedSiliconCase(
            "the LatentMoE module runs its MXFP4 experts through AITER; "
            f"kernel_source={inputs['kernel_source']!r}"
        )
    if str(inputs.get("quant", "mxfp4")) != "mxfp4":
        raise UnsupportedSiliconCase(
            f"the LatentMoE module holds MXFP4 experts; quant={inputs['quant']!r}"
        )
    if str(inputs["exec_mode"]) not in {"eager", "cuda_graph"}:
        raise UnsupportedSiliconCase(
            f"unknown execution mode exec_mode={inputs['exec_mode']!r}"
        )
    if str(inputs.get("distribution", "balanced")) != "balanced":
        raise UnsupportedSiliconCase(
            "the LatentMoE inputs realize balanced routing only; "
            f"distribution={inputs['distribution']!r}"
        )


def _initialize_parameters(layer: Any, torch: Any) -> None:
    """Initialize every actual serialized tensor, with bounded temporary storage."""
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            if parameter.dtype == torch.uint8:
                parameter.fill_(127 if "scale" in name else 0x22)
            elif parameter.is_floating_point():
                if "norm" in name and name.endswith("weight"):
                    parameter.fill_(1)
                elif "bias" in name:
                    parameter.zero_()
                else:
                    flat = parameter.view(-1)
                    for start in range(0, flat.numel(), 1024 * 1024):
                        end = min(start + 1024 * 1024, flat.numel())
                        flat[start:end].copy_(
                            torch.empty(
                                end - start,
                                device=parameter.device,
                                dtype=torch.bfloat16,
                            ).uniform_(-0.002, 0.002)
                        )
            else:
                raise ValueError(f"unsupported native parameter dtype: {name}")
        # Match the normal loader's native weight-layout preparation, leaf by leaf.
        for module in layer.modules():
            method = getattr(module, "quant_method", None)
            process = getattr(method, "process_weights_after_loading", None)
            if callable(process):
                process(module)


def _validate_layer_bindings(layer: Any) -> None:
    # TopK retains the gate Parameter by reference. Moving a meta module with
    # to_empty replaces Parameters and leaves that native reference dangling.
    # Construct on the real device and require the original alias to survive.
    if layer.topk.topk_config.correction_bias is not layer.gate.e_score_correction_bias:
        raise RuntimeError("native TopK no longer owns the actual gate bias")
    for name, value in list(layer.named_parameters()) + list(layer.named_buffers()):
        if value.device.type != "cuda":
            raise RuntimeError(f"native LatentMoE tensor is not on the GPU: {name}")


@lru_cache(maxsize=1)
def _native_rendezvous(parent: str | None = None) -> str:
    # FileStore is reused by later native group construction, after world init: the
    # process has one directory for it, also for later run points. The directory stays
    # when the process ends.
    return tempfile.mkdtemp(prefix="simopus-single-rank-", dir=parent)


def _initialize_native_parallel(
    tp_size: int = 1, *, ep_size: int = 1, rendezvous_parent: str | None = None
) -> None:
    """Build genuine native groups, including the single-rank coordinator.

    ``tp_size`` ranks form the tensor-parallel group, and ``ep_size`` of them the
    expert-parallel group of every expert. Several ranks meet at the store ``torchrun``
    hosts; a single rank uses a file store under ``rendezvous_parent`` (the system
    temporary directory by default).
    """
    import torch.distributed as distributed

    from sglang.srt.distributed.parallel_state import (
        get_tp_group,
        init_distributed_environment,
    )

    parallel_state = importlib.import_module("sglang.srt.distributed.parallel_state")

    rank = int(os.environ["RANK"]) if tp_size > 1 else 0
    local_rank = int(os.environ["LOCAL_RANK"]) if tp_size > 1 else 0
    if tp_size > 1 and int(os.environ["WORLD_SIZE"]) != tp_size:
        raise RuntimeError("the rank group differs from the requested TP width")
    if distributed.is_initialized():
        if distributed.get_world_size() != tp_size or distributed.get_rank() != rank:
            raise RuntimeError(
                "the LatentMoE module requires a single-rank runtime"
                if tp_size == 1
                else "the rank has an incompatible process group"
            )
    else:
        rendezvous = (
            f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}"
            if tp_size > 1
            else (Path(_native_rendezvous(rendezvous_parent)) / "rendezvous").as_uri()
        )
        init_distributed_environment(
            world_size=tp_size,
            rank=rank,
            local_rank=local_rank,
            distributed_init_method=rendezvous,
            backend="nccl",
            timeout=60,
        )
    ensure_initialized = getattr(
        parallel_state, "ensure_model_parallel_initialized", None
    )
    if ensure_initialized is not None:
        ensure_initialized(
            tensor_model_parallel_size=tp_size,
            expert_model_parallel_size=ep_size,
            pipeline_model_parallel_size=1,
            backend="nccl",
        )
    elif not parallel_state.model_parallel_is_initialized():
        # This runtime builds its groups at the widths of the published runtime context.
        parallel_state.initialize_model_parallel(backend="nccl")
    group = get_tp_group()
    if group.world_size != tp_size or group.rank_in_group != rank:
        raise RuntimeError("the native TP group differs from the requested placement")


@contextmanager
def mxfp4_aiter_dispatch() -> Iterator[dict[str, bool]]:
    """Select AITER in SGLang's cached MXFP4 dispatch, then restore the selectors.

    Yields the selection in force, for example
    ``{"_use_aiter": True, "_aiter_k3_opt": False}``.
    """
    with kernel_source_env("aiter"):
        from sglang.srt.layers.quantization import mxfp4
        from sglang.srt.utils.common import get_bool_env_var

        if getattr(mxfp4, "_is_hip", None) is not True:
            raise RuntimeError("native MXFP4 AITER dispatch requires the HIP owner")
        selected = {
            "_use_aiter": True,
            "_aiter_k3_opt": get_bool_env_var("SGLANG_AITER_K3_OPT"),
        }
        previous = {name: getattr(mxfp4, name, None) for name in selected}
        if any(type(value) is not bool for value in previous.values()):
            raise RuntimeError("native MXFP4 dispatch selector contract differs")
        # Another kernel source can have imported this module with AITER disabled.
        # Reuse the original quant method with its serving selectors; changing only
        # MoeRunnerBackend would pass Triton quant info to AITER.
        try:
            for name, value in selected.items():
                setattr(mxfp4, name, value)
            yield selected
        finally:
            for name, value in previous.items():
                setattr(mxfp4, name, value)


@lru_cache(maxsize=1)
def _build_layer(
    model_path: str,
    moe_tp_size: int,
    moe_ep_size: int,
    rendezvous_parent: str | None = None,
) -> Any:
    """Build the module once per model and placement; every run point reuses it."""
    import torch

    from simopus.sdk.collector.sglang.moe.moe_aiter_bench import (
        _moe_runner_backend,
        _publish_moe_runtime_context,
    )

    world_size = moe_tp_size * moe_ep_size
    _publish_moe_runtime_context(
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
        world_rank=int(os.environ["RANK"]) if world_size > 1 else 0,
    )
    # Unlike a routed-expert-only numeric probe, the complete native module
    # calls get_tp_group().all_reduce even at TP1. Its genuine coordinator
    # owns the single-rank no-op; do not replace that owner with None or a stub.
    _initialize_native_parallel(
        world_size, ep_size=moe_ep_size, rendezvous_parent=rendezvous_parent
    )

    from sglang.srt.configs.kimi_linear import KimiLinearConfig
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
    from sglang.srt.models.kimi_k3 import KimiK3MoE

    config = KimiLinearConfig(**module_config({"model_path": model_path}))
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with _moe_runner_backend(MoeRunnerBackend.AITER), torch.device("cuda"):
            layer = KimiK3MoE(
                config,
                quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
                prefix="collector.kimi_k3.mlp",
                layer_idx=1,
            )
    finally:
        torch.set_default_dtype(previous_dtype)
    _initialize_parameters(layer, torch)
    _validate_layer_bindings(layer)
    layer.eval()
    return layer


def _balanced_workload(
    layer: Any,
    *,
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    num_experts_per_tok: int,
) -> tuple[Any, dict[str, int]]:
    """Return the hidden states that route evenly, and the routing they realize.

    Deterministic inputs and router weights implement the balanced workload through the
    real router GEMM and native grouped TopK, not a patched forward or a precomputed
    routed-expert input. The second value holds the smallest and the largest number of
    tokens any expert received.
    """
    import torch

    from simopus.sdk.collector.sglang.moe.moe_routing import balanced_logits

    hidden = torch.zeros((num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16)
    token_ids = torch.arange(num_tokens, device="cuda")
    routing_period = min(num_tokens, num_experts)
    hidden[token_ids, token_ids % routing_period] = 1
    logits = balanced_logits(routing_period, num_experts, num_experts_per_tok)
    layer.gate.weight[:, :routing_period].copy_(
        logits.T.to(device="cuda", dtype=layer.gate.weight.dtype)
    )
    merge = getattr(layer, "_merge_front_weights", None)
    if callable(merge):
        merge()
    topk_output = layer.topk(hidden, layer.gate(hidden))
    ids = topk_output.topk_ids.to(dtype=torch.int64)
    counts = torch.bincount(ids.flatten(), minlength=num_experts)
    return hidden, {"min": int(counts.min()), "max": int(counts.max())}


def _capture(forward: Callable[[], Any], warmups: int) -> Any:
    """Capture ``forward`` into a CUDA graph inside the TP group's capture context.

    The group's capture context owns the buffers of its all-reduce, so the graph is
    captured on the stream it provides. A failed capture raises: a run point that asks for
    a graph never times eager execution in its place.
    """
    import torch

    from sglang.srt.distributed.parallel_state import get_tp_group

    for _ in range(warmups):
        forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with get_tp_group().graph_capture() as capture:
        with torch.cuda.graph(graph, stream=capture.stream):
            forward()
    return graph


def prepare_latent_moe(inputs: Mapping[str, Any], group: LatentMoeGroup) -> Prepared:
    """Prepare one LatentMoE run point on this rank.

    ``inputs`` uses the plan field names: ``model_path``, ``num_tokens``,
    ``moe_tp_size``, ``moe_ep_size``, ``exec_mode`` (``eager`` or ``cuda_graph``),
    ``kernel_source`` and optionally ``distribution`` and the module geometry. The
    prepared callable ``forward`` runs the module once on ``num_tokens`` tokens; with
    ``cuda_graph`` it is the replay of a graph captured in the TP group's capture
    context.

    Example:
        ``prepare_latent_moe({"model_path": "moonshotai/Kimi-K3", "num_tokens": 128,
        "moe_tp_size": 8, "moe_ep_size": 1, "exec_mode": "eager", "kernel_source":
        "aiter"}, group).calls["forward"]()`` runs the module once in the 8-rank group.
    """
    require_supported(inputs, group)
    config = module_config(inputs)

    import torch

    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from simopus.sdk.collector.sglang.moe.moe_aiter_bench import (
        _moe_runner_backend,
    )

    use_graph = str(inputs["exec_mode"]) == "cuda_graph"
    stack = ExitStack()
    try:
        dispatch = stack.enter_context(mxfp4_aiter_dispatch())
        stack.enter_context(_moe_runner_backend(MoeRunnerBackend.AITER))
        stack.enter_context(torch.no_grad())
        layer = _build_layer(
            str(inputs["model_path"]),
            int(inputs["moe_tp_size"]),
            int(inputs["moe_ep_size"]),
            group.work_dir,
        )
        runner_backend = layer.experts.quant_method.runner.runner_backend
        if not runner_backend.is_aiter():
            raise RuntimeError("the MXFP4 expert runner is not the AITER one requested")
        hidden, routing = _balanced_workload(
            layer,
            num_tokens=int(inputs["num_tokens"]),
            hidden_size=int(config["hidden_size"]),
            num_experts=int(config["num_experts"]),
            num_experts_per_tok=int(config["num_experts_per_token"]),
        )

        def forward() -> Any:
            return layer(hidden)

        finite = bool(torch.isfinite(forward()).all())
        call: Callable[[], Any] = forward
        if use_graph:
            graph = _capture(forward, group.warmups)
            stack.callback(graph.reset)
            call = graph.replay
    except BaseException:
        stack.close()
        raise
    return Prepared(
        calls={"forward": call},
        sync=torch.cuda.synchronize,
        close=stack.close,
        facts={
            "mxfp4_dispatch": dict(dispatch),
            "runner_backend": str(runner_backend),
            "routing_counts": routing,
            "output_finite": finite,
        },
    )


__all__ = [
    "LatentMoeGroup",
    "latent_moe_group",
    "module_config",
    "mxfp4_aiter_dispatch",
    "prepare_latent_moe",
    "require_supported",
]
