"""Native KV-index ownership for standalone attention collector forwards.

Legacy backends retain their original pool contract. Namespace-based SGLang
names the KV ids of a runner with its own ``RunnerIds`` (``model_runner.runner_ids``)
and binds every forward to an ``IterationIds`` plan
(``forward_batch.iteration_ids``). Original ModelRunner releases
also expose a separate two-phase rebind protocol. These helpers never implement
another translator or infer remapping semantics from missing attributes.
"""

from __future__ import annotations

import importlib
from types import MethodType
from typing import Any


def prefill_read_index_table(
    token_matrix: Any, *, kernel_source: str, page_size: int, native_kv: bool
) -> Any:
    """Keep native token IDs; convert only the legacy Aiter page-ID table."""
    if page_size < 1:
        raise ValueError("Attention page size must be positive")
    if kernel_source == "aiter" and not native_kv:
        return token_matrix // page_size
    return token_matrix


def native_kv_translator_class(
    *, allow_legacy_rebind: bool = False
) -> type[Any] | None:
    name = "sglang.srt.mem_cache.kv.alloc.runner_ids"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name and (error.name == name or name.startswith(error.name + ".")):
            return None
        raise
    cls = getattr(module, "RunnerIds", None)
    if cls is None or not callable(getattr(cls, "bind_and_verify_backends", None)):
        raise RuntimeError("Native SGLang KV-index protocol is incomplete")
    if callable(getattr(cls, "bind_own_plan", None)):
        return cls
    # Original 0.5.19 ModelRunner/ForwardBatch owns this earlier two-phase
    # interface. Standalone MHA still requires bind_own_plan; do not silently
    # extend its synthetic batch/pool setup to another translation protocol.
    if allow_legacy_rebind and all(
        callable(getattr(cls, field, None))
        for field in (
            "rebind_write_loc",
            "index_table_for_batch",
            "fill_capture_write_loc",
        )
    ):
        return cls
    raise RuntimeError("Native SGLang KV-index protocol is incomplete")


def configure_native_attention_runner(runner: Any, kernel_source: str) -> bool:
    if native_kv_translator_class() is None:
        return False
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
        resolve_attention_backend_strs,
    )
    from sglang.srt.runtime_context import get_exec, get_server_args, get_spec
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    runner.server_args = get_server_args()
    runner.spec_algorithm = SpeculativeAlgorithm.from_string(
        get_spec().speculative_algorithm
    )
    if (
        not runner.spec_algorithm.is_none()
        or get_exec().dllm.dllm_algorithm is not None
    ):
        raise RuntimeError(
            "Standalone MHA collection requires non-speculative, non-dLLM input"
        )
    runner.draft_attention_backend = None
    runner.decode_num_tokens_per_req = MethodType(
        ModelRunner.decode_num_tokens_per_req, runner
    )
    resolved = resolve_attention_backend_strs(model_runner=runner)
    if resolved.prefill != kernel_source or resolved.decode != kernel_source:
        raise RuntimeError(
            "Native SGLang attention dispatch differs from the requested library"
        )
    runner.prefill_attention_backend_str = resolved.prefill
    runner.decode_attention_backend_str = resolved.decode
    return True


def prepare_native_attention_kv(runner: Any) -> bool:
    cls = native_kv_translator_class()
    if cls is None:
        return False
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    # These sessions own a plain pool and assign physical slots directly. A
    # hybrid/moving pool needs its real allocator and cannot use this contract.
    if type(runner.token_to_kv_pool) is not MHATokenToKVPool:
        raise RuntimeError(
            "Standalone MHA KV binding requires the native plain MHA pool"
        )
    if runner.token_to_kv_pool_allocator is not None:
        raise RuntimeError("Standalone MHA must not replace an existing KV allocator")
    allocator = _allocate_native_mha_slots(runner)
    translator = cls(
        req_to_token=runner.req_to_token_pool.req_to_token,
        token_to_kv_pool_allocator=allocator,
        token_to_kv_pool=runner.token_to_kv_pool,
        page_size=runner.page_size,
        device=runner.device,
        is_draft_worker=False,
    )
    if translator.is_translating or translator.reads_are_translated:
        raise RuntimeError(
            "Native translator does not preserve the plain physical-slot contract"
        )
    runner.token_to_kv_pool_allocator = allocator
    runner.runner_ids = translator
    return True


def _allocate_native_mha_slots(runner: Any) -> Any:
    """Reserve the standalone physical layout through SGLang's real allocator."""
    import torch
    from sglang.srt.mem_cache.allocator import (
        PagedTokenToKVPoolAllocator,
        TokenToKVPoolAllocator,
    )

    pool = runner.token_to_kv_pool
    if (
        pool.page_size != runner.page_size
        or pool.page_size < 1
        or pool.size < 1
        or pool.size % pool.page_size
    ):
        raise RuntimeError("Standalone MHA pool capacity must contain complete pages")
    kwargs = dict(
        size=pool.size,
        dtype=pool.dtype,
        device=str(runner.device),
        kvcache=pool,
        need_sort=False,
    )
    if pool.page_size == 1:
        allocator = TokenToKVPoolAllocator(**kwargs)
    else:
        allocator = PagedTokenToKVPoolAllocator(page_size=pool.page_size, **kwargs)
    if allocator.get_kvcache() is not pool:
        raise RuntimeError("Native MHA allocator belongs to a different KV pool")
    # Both native allocators leave slot/page zero reserved and return ordered
    # physical IDs on the first allocation. Reserve padding as well as live
    # tokens, so the standalone request table cannot name still-free slots.
    reserved = allocator.alloc(pool.size)
    expected = torch.arange(
        pool.page_size,
        pool.page_size + pool.size,
        dtype=torch.int64,
        device=runner.device,
    )
    if (
        reserved is None
        or reserved.numel() != pool.size
        or not torch.equal(reserved, expected)
        or allocator.available_size() != 0
    ):
        raise RuntimeError(
            "Native MHA allocation differs from standalone physical slots"
        )
    return allocator


def bind_native_attention_backend(runner: Any, backend: Any) -> None:
    translator = getattr(runner, "runner_ids", None)
    if translator is not None:
        translator.bind_and_verify_backends([backend])


def bind_native_attention_forward(backend: Any, batch: Any) -> None:
    if native_kv_translator_class() is None:
        return
    translator = getattr(backend, "runner_ids", None)
    if translator is None:
        raise RuntimeError("Native attention forward has no bound KV-index owner")
    if getattr(batch, "iteration_ids", None) is not None:
        raise RuntimeError(
            "Standalone attention forward already belongs to another KV plan"
        )
    translator.bind_own_plan(batch)
    if getattr(batch, "iteration_ids", None) is None:
        raise RuntimeError(
            "Native SGLang did not bind the standalone forward's KV plan"
        )
