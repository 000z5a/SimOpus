# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by SimOpus to size paged KV storage and allocate collector batches in chunks.

"""Shared SGLang collector helpers for runtime token limits and KV allocation."""

import importlib
import inspect
from collections.abc import Callable
from contextlib import contextmanager

DSA_INDEXER_TOTAL_KV_TOKEN_LIMIT = 1 << 25


def kv_pool_capacity_tokens(model_runner) -> int | None:
    """Best-effort token capacity from the actual SGLang KV allocator."""
    allocator = getattr(model_runner, "token_to_kv_pool_allocator", None)
    if allocator is None:
        return None
    if hasattr(allocator, "available_size"):
        try:
            return int(allocator.available_size())
        except Exception:
            return None
    for attr in ("max_total_num_tokens", "size", "pool_size"):
        value = getattr(allocator, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def required_kv_tokens(
    batch_size: int, seq_len: int, prefix_len: int, *, is_prefill: bool
) -> int:
    """Return total KV tokens needed by a collector case."""
    return batch_size * (seq_len + prefix_len) if is_prefill else batch_size * seq_len


def required_kv_alloc_tokens(
    batch_size: int,
    seq_len: int,
    prefix_len: int,
    page_size: int,
    *,
    is_prefill: bool,
) -> int:
    """Count full pages per request in the empty collector pool.

    Each request owns its final partial page. The collector clears the pool
    between shapes, so it needs no extra space for eviction.
    """
    if batch_size <= 0:
        return 0
    length = required_kv_tokens(1, seq_len, prefix_len, is_prefill=is_prefill)
    return batch_size * (length + (-length % page_size))


def dsa_indexer_workspace_bytes(
    batch_size: int,
    seq_len: int,
    prefix_len: int,
    num_heads: int,
    target_tp_size: int,
    *,
    is_prefill: bool,
) -> int:
    """Estimate DSA indexer temporary logits workspace in bytes.

    SGLang's NSA indexer builds an MQA logits workspace over q tokens and KV
    tokens before top-k selection.  With synthetic reduced-TP module collection,
    the reduced-head paths can materialize a per-head logits workspace; this
    catches shapes that fit the KV pool but cannot fit the indexer workspace.
    """
    q_tokens = (
        required_prefill_extend_tokens(batch_size, seq_len)
        if is_prefill
        else batch_size
    )
    kv_tokens = required_kv_tokens(
        batch_size, seq_len, prefix_len, is_prefill=is_prefill
    )
    head_factor = max(1, int(num_heads)) if target_tp_size > 1 else 1
    return q_tokens * kv_tokens * head_factor * 4


def dsa_indexer_workspace_limit_bytes(free_mem: int, total_mem: int) -> int:
    """Return a conservative per-process DSA indexer workspace limit."""
    # The NSA indexer can hit illegal memory accesses before allocator OOM when
    # its temporary logits workspace gets close to the currently free memory.
    # Keep this intentionally conservative so unsupported long-prefix probes are
    # skipped before launching kernels.
    return int(min(free_mem * 0.30, total_mem * 0.15))


def sglang_dsa_mqa_logits_chunking_supported() -> bool:
    """Return whether the imported SGLang DSA/NSA indexer chunks MQA logits."""
    candidates = (
        "sglang.srt.layers.attention.dsa.dsa_indexer",
        "sglang.srt.layers.attention.nsa.nsa_indexer",
    )
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
            indexer_cls = getattr(module, "Indexer", None)
            should_chunk = getattr(indexer_cls, "_should_chunk_mqa_logits", None)
            get_topk = getattr(indexer_cls, "_get_topk_ragged", None)
            if should_chunk is None or get_topk is None:
                continue
            source = "\n".join(
                (
                    inspect.getsource(should_chunk),
                    inspect.getsource(get_topk),
                )
            )
        except Exception:
            continue

        has_chunk_decision = "_should_chunk_mqa_logits" in source
        has_chunk_loop = "while start < q_offset" in source
        has_chunk_kernel = "logits_chunk" in source
        if has_chunk_decision and has_chunk_loop and has_chunk_kernel:
            return True
    return False


def dsa_indexer_prefill_shape_is_supported(batch_size: int, seq_len: int) -> bool:
    """Return whether SGLang's DSA prefill indexer supports this query shape."""
    return batch_size > 0 and seq_len > 1


def dsa_indexer_total_kv_tokens_supported(
    batch_size: int,
    seq_len: int,
    prefix_len: int,
    *,
    is_prefill: bool,
) -> bool:
    """Return whether the DSA indexer offset path supports this KV span."""
    total_kv_tokens = required_kv_tokens(
        batch_size, seq_len, prefix_len, is_prefill=is_prefill
    )
    return total_kv_tokens <= DSA_INDEXER_TOTAL_KV_TOKEN_LIMIT


def ensure_page_size_one_alloc_extend(allocator) -> None:
    """Give SGLang's token allocator the ``alloc_extend`` entry the bench calls.

    Kimi serving uses ``page_size=1``. That allocator implements ``alloc`` and
    inherits a base ``alloc_extend`` that only raises. Paged allocators keep
    their own kernel.
    """
    page_size = getattr(allocator, "page_size", None)
    if page_size != 1:
        return
    current = getattr(allocator, "alloc_extend", None)
    if getattr(current, "_simopus_page_size_one", False):
        return
    qualname = getattr(current, "__qualname__", "")
    # A class of this name that is nested in a function has a qualname with that
    # function as its prefix. SGLang's own class has no prefix.
    if not qualname.endswith("BaseTokenToKVPoolAllocator.alloc_extend"):
        return

    def alloc_extend(
        prefix_lens,
        prefix_lens_cpu,
        seq_lens,
        seq_lens_cpu,
        last_loc,
        extend_num_tokens,
        num_new_pages=None,
    ):
        del (
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            num_new_pages,
        )
        return allocator.alloc(int(extend_num_tokens))

    alloc_extend._simopus_page_size_one = True
    allocator.alloc_extend = alloc_extend


def required_prefill_extend_tokens(batch_size: int, seq_len: int) -> int:
    """Return the number of fresh prefill tokens in a collector case."""
    return batch_size * seq_len


def runtime_chunk_size(model_runner) -> int:
    server_args = getattr(model_runner, "server_args", None)
    sglang_chunk = (
        getattr(server_args, "chunked_prefill_size", None) if server_args else None
    )
    if isinstance(sglang_chunk, int) and sglang_chunk > 0:
        return sglang_chunk
    raise RuntimeError("SGLang did not initialize server_args.chunked_prefill_size")


def chunked_alloc_extend(orig_alloc_extend: Callable, chunk_size: int) -> Callable:
    """Wrap ``alloc_extend`` using SGLang's runtime chunk size."""

    def wrapped(
        prefix_lens,
        prefix_lens_cpu,
        seq_lens,
        seq_lens_cpu,
        last_loc,
        extend_num_tokens,
    ):
        import torch

        bs = prefix_lens.shape[0]
        if extend_num_tokens <= chunk_size or bs == 0:
            return orig_alloc_extend(
                prefix_lens,
                prefix_lens_cpu,
                seq_lens,
                seq_lens_cpu,
                last_loc,
                extend_num_tokens,
            )

        # Advance requests together, clipping each endpoint at its own length.
        # The allocator emits chunk-major slots, but the caller expects them
        # in request order, including requests that span multiple chunks.
        step = max(1, chunk_size // bs)
        remaining = seq_lens_cpu - prefix_lens_cpu
        previous, previous_cpu = prefix_lens, prefix_lens_cpu
        tail = last_loc.clone()
        slots: list[list] = [[] for _ in range(bs)]
        for start in range(0, int(remaining.max()), step):
            end_cpu = torch.minimum(prefix_lens_cpu + start + step, seq_lens_cpu)
            end = end_cpu.to(seq_lens.device)
            sizes = (end_cpu - previous_cpu).tolist()
            allocated = orig_alloc_extend(
                previous, previous_cpu, end, end_cpu, tail, sum(sizes)
            )
            if allocated is None:
                return None
            for request, part in enumerate(allocated.split(sizes)):
                if part.numel():
                    slots[request].append(part)
                    tail[request] = part[-1]
            previous, previous_cpu = end, end_cpu

        parts = [part for request in slots for part in request]
        if not parts:
            return prefix_lens.new_empty(0, dtype=torch.int64)
        return torch.cat(parts)

    return wrapped


@contextmanager
def temporarily_chunked_alloc_extend(model_runner, extend_num_tokens: int):
    """Patch SGLang ``alloc_extend`` while a synthetic collector batch is built."""
    chunk_size = runtime_chunk_size(model_runner)
    allocator = model_runner.token_to_kv_pool_allocator
    ensure_page_size_one_alloc_extend(allocator)
    saved_alloc_extend = None
    if extend_num_tokens > chunk_size:
        saved_alloc_extend = allocator.alloc_extend
        allocator.alloc_extend = chunked_alloc_extend(
            saved_alloc_extend, chunk_size=chunk_size
        )

    try:
        yield
    finally:
        if saved_alloc_extend is not None:
            allocator.alloc_extend = saved_alloc_extend
