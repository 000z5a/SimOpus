"""The all-reduce through SGLang's tensor-parallel group, for the torchrun task.

The measured call is ``tensor_model_parallel_all_reduce`` on the process-group path
serving uses, not raw ``torch.distributed.all_reduce``.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Mapping
from typing import Any

from simopus.sdk.collector.execution.device import torch_sync
from simopus.sdk.collector.sglang.runtime.distributed_cleanup import (
    release_message_queue,
)
from simopus.sdk.collector.tasks.simple import Prepared

_DTYPE_MAP = {
    "bfloat16": "bfloat16",
    "float16": "float16",
    "float32": "float32",
}


def require_sglang_comm_stack() -> None:
    """Raise if the host cannot run the all-reduce through SGLang."""
    try:
        import sglang  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "All-reduce collection requires SGLang on the collection host. "
            "Install SGLang-ROCm."
        ) from exc
    try:
        import_sglang_comm_ops()
    except ImportError as exc:
        raise RuntimeError(
            "All-reduce collection requires SGLang distributed modules "
            "(sglang.srt.distributed.*). Install SGLang-ROCm."
        ) from exc


def import_sglang_comm_ops() -> dict[str, Any]:
    from sglang.srt.distributed import parallel_state
    from sglang.srt.distributed.communication_op import tensor_model_parallel_all_reduce
    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
        set_custom_all_reduce,
        set_torch_symm_mem_all_reduce,
    )

    # SGLang0.5.22 renamed the same MSCCL++ enable flag to set_mscclpp.
    # Both APIs must actively disable it; absence is not a disabled backend.
    set_mscclpp_all_reduce = getattr(parallel_state, "set_mscclpp_all_reduce", None)
    if set_mscclpp_all_reduce is None:
        set_mscclpp_all_reduce = getattr(parallel_state, "set_mscclpp", None)
    if not callable(set_mscclpp_all_reduce):
        raise ImportError("SGLang has no supported MSCCL++ configuration setter")

    return {
        "tensor_model_parallel_all_reduce": tensor_model_parallel_all_reduce,
        "init_distributed_environment": init_distributed_environment,
        "initialize_model_parallel": initialize_model_parallel,
        "set_custom_all_reduce": set_custom_all_reduce,
        "set_mscclpp_all_reduce": set_mscclpp_all_reduce,
        "set_torch_symm_mem_all_reduce": set_torch_symm_mem_all_reduce,
    }


def _init_process_group_with_device_id(
    *,
    backend: str,
    init_method: str,
    world_size: int,
    rank: int,
    local_rank: int,
) -> None:
    import torch
    import torch.distributed as dist

    sig = inspect.signature(dist.init_process_group)
    params: dict[str, Any] = {
        "backend": backend,
        "init_method": init_method,
        "world_size": world_size,
        "rank": rank,
    }
    if "device_id" in sig.parameters:
        params["device_id"] = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(**params)


def setup_sglang_model_parallel(
    *, world_size: int, rank: int, local_rank: int
) -> dict[str, Any]:
    """Initialize torch.distributed and SGLang's TP group for this rank."""
    import torch
    import torch.distributed as dist

    sglang_mods = import_sglang_comm_ops()
    torch.cuda.set_device(local_rank)
    context_widths = _configure_sglang_server_args(
        world_size=world_size, rank=rank, local_rank=local_rank
    )

    master_addr = os.environ.get("MASTER_ADDR", "localhost")
    master_port = os.environ.get("MASTER_PORT", "29500")
    init_method = f"tcp://{master_addr}:{master_port}"
    initialized = dist.is_initialized()
    if not initialized:
        _init_process_group_with_device_id(
            backend="nccl",
            init_method=init_method,
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
        )
    if not initialized or context_widths:
        sglang_mods["init_distributed_environment"](
            world_size=world_size,
            rank=rank,
            distributed_init_method=init_method,
            local_rank=local_rank,
            backend="nccl",
        )

    # Group construction reads this flag when allocating its communicator.
    sglang_mods["set_mscclpp_all_reduce"](False)
    initialize = sglang_mods["initialize_model_parallel"]
    if (
        context_widths
        and "tensor_model_parallel_size" not in inspect.signature(initialize).parameters
    ):
        # The namespace-based0.5.22 API consumes the published real widths.
        initialize(backend="nccl")
    else:
        initialize(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
        )
    sglang_mods["set_custom_all_reduce"](True)
    sglang_mods["set_torch_symm_mem_all_reduce"](False)
    return sglang_mods


def _configure_sglang_server_args(
    *, world_size: int = 1, rank: int = 0, local_rank: int = 0
) -> bool:
    """Publish native namespace configuration or the legacy minimal mock.

    The native dummy boundary resolves communication/topology config without
    constructing a model or requesting checkpoint material.
    """
    from sglang.srt import server_args

    native_args = getattr(server_args, "ServerArgs", None)
    namespaces = getattr(native_args, "_NS_BY_FIELD", None)
    if isinstance(namespaces, dict) and "tp_size" in namespaces:
        from simopus.sdk.collector.sglang.runtime.model_runner_compat import (
            _publish_runtime_context,
        )

        config = native_args(
            model_path="dummy",
            tp_size=world_size,
            pp_size=1,
            dp_size=1,
            enable_symm_mem=False,
            enable_mscclpp=False,
            enable_torch_symm_mem=False,
        )
        config.resolve_once()
        _publish_runtime_context(config, gpu_id=local_rank, tp_rank=rank)
        return True

    class MockServerArgs:
        enable_symm_mem = False

        def resolve_once(self) -> None:
            return None

    server_args.set_global_server_args_for_scheduler(MockServerArgs())
    return False


class RankGroup:
    """The SGLang tensor-parallel group of one rank, built once per rank process."""

    def __init__(self, world_size: int, rank: int, local_rank: int) -> None:
        import torch

        modules = setup_sglang_model_parallel(
            world_size=world_size, rank=rank, local_rank=local_rank
        )
        self.world_size = world_size
        self.device = torch.device(f"cuda:{local_rank}")
        self.all_reduce = modules["tensor_model_parallel_all_reduce"]

    def close(self) -> None:
        """Release what this rank alone can release: the message queue of the group.

        The process groups stay as they are. Destroying them takes every rank of the
        group, and a rank of this Collection leaves without that teardown.
        """
        release_message_queue()


def rank_group(context: Any) -> RankGroup:
    """Fixture of the torchrun task: join this rank to the SGLang TP group of the launch.

    The group has as many ranks as ``torchrun`` started (``WORLD_SIZE``).
    """
    require_sglang_comm_stack()
    rank = int(os.environ.get("RANK", "0"))
    return RankGroup(
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        rank=rank,
        local_rank=int(os.environ.get("LOCAL_RANK", str(rank))),
    )


def prepare_allreduce(inputs: Mapping[str, Any], group: RankGroup) -> Prepared:
    """Prepare one all-reduce run point on this rank.

    ``inputs`` holds ``tensor_dtype``, ``tp_size`` and ``size_bytes``; the reduced
    tensor has ``size_bytes`` bytes of ``tensor_dtype``. The call is SGLang's
    ``tensor_model_parallel_all_reduce``, the path serving uses, on the group of the
    launch.

    Example:
        ``prepare_allreduce({"tensor_dtype": "bfloat16", "tp_size": 8, "size_bytes":
        1 << 20}, group).calls["kernel"]()`` reduces a 1 MiB tensor across the 8 ranks
        once.
    """
    import torch

    if int(inputs["tp_size"]) != group.world_size:
        raise ValueError(
            f"run point needs {inputs['tp_size']} ranks but the group has "
            f"{group.world_size}"
        )
    dtype = getattr(torch, _DTYPE_MAP[str(inputs["tensor_dtype"])])
    elements = int(inputs["size_bytes"]) // torch.tensor([], dtype=dtype).element_size()
    tensor = torch.ones(elements, device=group.device, dtype=dtype)
    return Prepared(calls={"kernel": lambda: group.all_reduce(tensor)}, sync=torch_sync)
