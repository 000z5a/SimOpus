# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by SimOpus to reset collector workers between model runners.

"""SGLang distributed teardown for collector MLA/MoE benchmarks.

Kept separate from ``mla_module_bench`` so that it can be imported without
numpy/torch/sglang model-runner dependencies.
"""

from __future__ import annotations

import errno
import logging
import os
import random
from typing import Any

logger = logging.getLogger("simopus.collector")

_DIST_ENV_KEYS = (
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_SIZE",
    "GROUP_RANK",
)


def pick_rendezvous_port(*, gpu_id: int = 0, attempt: int = 0) -> int:
    """Pick a TCP port for SGLang ``ModelRunner`` distributed init.

    Each of eight devices has ports of its own, 2500 of those from 30000 to 49999, so
    the workers of the devices of a job never take the same one.
    """
    span = 2500
    base = 30000 + (int(gpu_id) % 8) * span
    offset = random.randint(0, span - 1)
    # Prime stride spreads retries when a port is still in TIME_WAIT.
    return base + (offset + int(attempt) * 7919) % span


def is_rendezvous_port_error(exc: BaseException) -> bool:
    """True when ``exc`` looks like a distributed TCP rendezvous bind failure."""
    if exc is None:
        return False
    name = type(exc).__name__
    if name in ("DistNetworkError", "DistStoreError"):
        return True
    text = str(exc).lower()
    if "eaddrinuse" in text or "address already in use" in text:
        return True
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        return is_rendezvous_port_error(cause)
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.EADDRINUSE:
        return True
    return False


def _clear_distributed_env() -> None:
    for key in _DIST_ENV_KEYS:
        os.environ.pop(key, None)


def _destroy_torch_process_group() -> None:
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


def _reset_parallel_groups(state: Any) -> None:
    """Drop stale group handles after a partial or unsupported teardown."""
    for name in (
        "_TP",
        "_PP",
        "_MOE_EP",
        "_MOE_TP",
        "_MOE_DP",
        "_WORLD",
        "_PDMUX_PREFILL_TP_GROUP",
        "_ATTN_TP",
        "_ATTN_CP",
    ):
        if hasattr(state, name):
            setattr(state, name, None)
    _destroy_torch_process_group()


def cleanup_distributed() -> None:
    """Tear down SGLang distributed state so a new ``ModelRunner`` can init.

    SGLang 0.5.12+ adds attention/MoE context-parallel groups (``_ATTN_CP``,
    ``_ATTN_TP``, …) beyond legacy ``_TP``.  Nulling only ``_TP`` leaves later
    ``initialize_model_parallel()`` calls failing with "already initialized".
    Prefer the upstream destroy helpers when present; fall back to manual reset
    for older runtimes.
    """
    import sglang.srt.distributed.parallel_state as parallel_state

    try:
        if hasattr(parallel_state, "cleanup_dist_env_and_memory"):
            parallel_state.cleanup_dist_env_and_memory()
        else:
            if hasattr(parallel_state, "destroy_model_parallel"):
                parallel_state.destroy_model_parallel()
            if hasattr(parallel_state, "destroy_distributed_environment"):
                parallel_state.destroy_distributed_environment()
            else:
                _reset_parallel_groups(parallel_state)
    except Exception as exc:
        print(
            f"  Warning: SGLang distributed teardown failed: {type(exc).__name__}: {exc}"
        )
        _reset_parallel_groups(parallel_state)

    import sglang.srt.eplb.expert_location as expert_location

    if hasattr(expert_location, "_global_expert_location_metadata"):
        expert_location._global_expert_location_metadata = None
    set_expert_metadata = getattr(
        expert_location,
        "set_global_expert_location_metadata",
        None,
    )
    if callable(set_expert_metadata):
        try:
            set_expert_metadata(None, allow_overwrite=True)
        except TypeError:
            # Older runtimes expose only the module global handled above.
            pass

    _clear_distributed_env()


def release_message_queue() -> None:
    """Release the message queue of SGLang's tensor-parallel group in this rank.

    SGLang gives a tensor-parallel group of several ranks a message queue in shared memory.
    The first rank of the group creates the memory and removes it when the queue is
    collected, which the exit of a process does not do: Python's resource tracker then
    removes the memory and warns that it leaked. ``GroupCoordinator.destroy()`` releases
    the queue in the same way, after it destroyed the process groups, which every rank of
    the group has to do together. A rank whose groups were never built releases nothing.

    The group is read where every SGLang keeps it, in ``parallel_state``: a build
    without ``sglang.srt.runtime_context`` has the queue too. SGLang 0.5.22 answers
    ``parallel_state.get_tp_group()`` from ``get_parallel().tp_group`` and deprecates
    it for callers outside ``sglang.srt.distributed``: one ``DeprecationWarning`` for a
    process, which Python does not show by default, and which fails the release where
    warnings are errors. An SGLang that drops the getter shows as the logged line. A
    release that fails is logged and raises nothing. It spares a warning, and the rank
    has executed its run points: the records of a launch are complete without it.

    What is logged is a failure to find the group or to drop its queue: an SGLang
    without these names, a group that cannot be read although the groups are built, a
    group that keeps its queue under another name. A rank whose groups are not built
    is passed over without a line. The line holds ``the message queue of SGLang's
    tensor-parallel group was not released``. It does not say that memory is left: a
    group of one rank has no queue. The queue removes its memory in its own finalizer
    when it is collected (``ShmRingBuffer.__del__`` of SGLang closes and unlinks it). An
    exception there is not one of the release: Python hands it to
    ``sys.unraisablehook``, and the collector writes no line for it.
    """
    try:
        from sglang.srt.distributed import parallel_state

        if parallel_state.model_parallel_is_initialized():
            group = parallel_state.get_tp_group()
            if not hasattr(group, "mq_broadcaster"):
                # Setting the name would give the group an attribute and drop nothing.
                raise AttributeError(
                    f"{type(group).__name__} has no attribute 'mq_broadcaster'"
                )
            group.mq_broadcaster = None
    except Exception:
        logger.warning(
            "the message queue of SGLang's tensor-parallel group was not released; "
            "when it holds shared memory, Python's resource tracker removes it and "
            "says so",
            exc_info=True,
        )


def init_model_runner_with_retry(
    factory: Any,
    *,
    gpu_id: int = 0,
    max_attempts: int | None = None,
) -> Any:
    """Call ``factory(nccl_port=...)`` with rendezvous-port retries."""
    attempts = 12 if max_attempts is None else max_attempts
    if type(attempts) is not int or attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    for attempt in range(attempts):
        nccl_port = pick_rendezvous_port(gpu_id=gpu_id, attempt=attempt)
        try:
            return factory(nccl_port=nccl_port)
        except BaseException as exc:
            if not is_rendezvous_port_error(exc) or attempt + 1 >= attempts:
                raise
            print(
                f"  Warning: distributed init failed on port {nccl_port} "
                f"({type(exc).__name__}); retry {attempt + 2}/{attempts}"
            )
            cleanup_distributed()
    raise RuntimeError("init_model_runner_with_retry: no attempts made")
