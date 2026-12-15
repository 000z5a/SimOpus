# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by SimOpus for standalone SGLang attention collection.

"""Lightweight SGLang mocks shared by attention collectors (no server launch)."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from simopus.sdk.collector.sglang.attention.inputs import attention_kv_layout
from simopus.sdk.collector.sglang.runtime.sglang_server_mock import (
    ensure_sglang_server_args_mock,
)
from simopus.sdk.collector.sglang.attention.attention_runtime_compat import (
    bind_native_attention_forward,
)
from simopus.sdk.collector.sglang.attention.attention_runtime_compat import (
    configure_native_attention_runner,
)
from simopus.sdk.collector.sglang.attention.attention_runtime_compat import (
    native_kv_translator_class,
)


def init_dp_attention_for_mock(
    *,
    page_size: int | None = None,
    kv_cache_dtype: str | None = None,
    kernel_source: str | None = None,
) -> None:
    """Pin DP-attention globals to single-GPU for backend compatibility."""
    ensure_sglang_server_args_mock(
        page_size=page_size,
        kv_cache_dtype=kv_cache_dtype,
        attention_backend=kernel_source,
    )
    _ensure_spec_config_for_mock()

    import sglang.srt.layers.dp_attention as dp_attention

    dp_attention.get_attention_tp_size = lambda: 1
    dp_attention.get_attention_tp_rank = lambda: 0
    dp_attention.get_attention_dp_size = lambda: 1
    dp_attention.get_attention_dp_rank = lambda: 0
    dp_attention.get_local_attention_dp_size = lambda: 1
    dp_attention.get_local_attention_dp_rank = lambda: 0
    dp_attention.is_dp_attention_enabled = lambda: False
    dp_attention._ENABLE_DP_ATTENTION_FLAG = False

    if hasattr(dp_attention, "_ATTN_TP_SIZE"):
        dp_attention._ATTN_TP_SIZE = 1
        dp_attention._ATTN_TP_RANK = 0
    dp_attention._ATTN_DP_SIZE = 1
    dp_attention._ATTN_DP_RANK = 0
    dp_attention._LOCAL_ATTN_DP_SIZE = 1
    dp_attention._LOCAL_ATTN_DP_RANK = 0

    # SGLang 0.5.14 attention backends read topology through runtime_context.
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        topology = {
            "tp_size": 1,
            "tp_rank": 0,
            "attn_tp_size": 1,
            "attn_tp_rank": 0,
            "attn_cp_size": 1,
            "attn_cp_rank": 0,
            "attn_dp_size": 1,
            "attn_dp_rank": 0,
        }
        if native_kv_translator_class() is not None:
            topology.update(attn_dcp_size=1, attn_dcp_rank=0)
        override = getattr(parallel, "override_permanently", None)
        if callable(override):
            override(**topology)
        else:
            overrides = getattr(parallel, "_overrides", None)
            if isinstance(overrides, dict):
                overrides.update(topology)
    except ImportError:
        pass


def _ensure_spec_config_for_mock() -> None:
    """Publish non-speculative defaults when a standalone backend has no spec bag."""
    try:
        from sglang.srt.runtime_context import get_context, get_spec
    except ImportError:
        return

    try:
        get_spec()
        return
    except ValueError as exc:
        if "config namespace 'spec' not published" not in str(exc):
            raise

    context = get_context()
    bags = getattr(context, "_config_bags", None)
    if bags is None:
        bags = {}
        context._config_bags = bags
    bags.setdefault(
        "spec",
        SimpleNamespace(
            speculative_eagle_topk=0,
            speculative_num_draft_tokens=0,
            speculative_num_steps=None,
        ),
    )


class MockModelConfig:
    def __init__(
        self,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        *,
        context_len: int = 32768,
    ) -> None:
        from sglang.srt.configs.model_config import AttentionArch

        self.is_encoder_decoder = False
        self.context_len = max(32768, context_len)
        self.attention_arch = AttentionArch.MHA
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        # SGLang 0.5.10+ TritonAttnBackend / AiterAttnBackend read these from ModelConfig
        # (see model_config._derive_model_shapes); dense GQA uses V dim == head_dim.
        self.v_head_dim = head_dim
        self.swa_head_dim = head_dim
        self.swa_v_head_dim = head_dim
        self.is_hybrid_swa = False
        self.swa_attention_layer_ids: list[int] = []
        self.full_attention_layer_ids: list[int] = []
        self.is_multimodal = False
        self.hidden_size = num_attention_heads * head_dim
        self.is_local_attention_model = False
        self.linear_attn_registry_result = None

        class _MockHFConfig:
            architectures = ["Qwen3ForCausalLM"]

            def get_text_config(self) -> Any:
                """Match the Transformers config API used by newer SGLang backends."""
                return self

        self.hf_config = _MockHFConfig()
        self.dtype = __import__("torch").bfloat16

    def get_max_num_attention_heads(self) -> int:
        return self.num_attention_heads

    def get_num_kv_heads(self, tp_size: int, dcp_size: int = 1) -> int:
        return self.num_key_value_heads // (tp_size // dcp_size)


@dataclass
class MockServerArgs:
    """Server fields read by the native attention backends during setup."""

    page_size: int
    kv_cache_dtype: str
    triton_attention_num_kv_splits: int = 8
    triton_attention_split_tile_size: int | None = None
    chunked_prefill_size: int = -1
    enable_lora: bool = False
    enable_deterministic_inference: bool = False
    enable_piecewise_cuda_graph: bool = False
    disable_piecewise_cuda_graph: bool = True
    disable_cuda_graph: bool = False
    speculative_eagle_topk: int = 0
    speculative_num_draft_tokens: int = 0
    speculative_num_steps: int | None = None
    multi_item_scoring_delimiter: int | None = None
    dllm_algorithm: str | None = None
    dllm_algorithm_config: str | None = None
    model_path: str | None = None
    revision: str | None = None

    def resolve_once(self) -> None:
        return None


def make_mock_model_runner(
    device: Any,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_cache_dtype: str = "auto",
    page_size: int = 64,
    context_len: int = 32768,
    kernel_source: str | None = None,
) -> Any:
    """Minimal ModelRunner stand-in for RadixAttention backend construction."""
    import torch

    model = MockModelConfig(num_heads, num_kv_heads, head_dim, context_len=context_len)
    runner = SimpleNamespace(
        model_config=model,
        server_args=MockServerArgs(page_size, kv_cache_dtype),
        device=device,
        gpu_id=device.index
        if device.index is not None
        else torch.cuda.current_device(),
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        page_size=page_size,
        req_to_token_pool=None,
        token_to_kv_pool=None,
        token_to_kv_pool_allocator=None,
        attn_backend=None,
        attn_cp_size=1,
        sliding_window_size=None,
        attention_chunk_size=None,
        is_draft_worker=False,
        model_is_mrope=False,
        is_hybrid=False,
        is_hybrid_swa=model.is_hybrid_swa,
        hybrid_gdn_config=None,
        kimi_linear_config=None,
        linear_attn_model_spec=None,
    )
    if kernel_source is None:
        from simopus.sdk.collector.sglang.attention.attn_kernels import (
            resolve_attention_kernel_source,
        )

        kernel_source = resolve_attention_kernel_source()
    configure_native_attention_runner(runner, kernel_source)
    return runner


def _make_forward_batch(forward_batch_cls: Any, attn_backend: Any, kwargs: dict) -> Any:
    parameters = inspect.signature(forward_batch_cls).parameters
    accepts_backend = "attn_backend" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )
    if accepts_backend:
        batch = forward_batch_cls(attn_backend=attn_backend, **kwargs)
    else:
        batch = forward_batch_cls(**kwargs)
        batch.attn_backend = attn_backend
    return batch


def create_req_to_token_pool(
    *,
    batch_size: int,
    total_len: int,
    page_size: int,
    torch_device: Any,
) -> tuple[Any, Any]:
    """Map request positions to page-aligned KV slots after the reserved page.

    Values are **physical KV slot indices** for ``out_cache_loc`` / writes. For
    **legacy Aiter** prefill, ``build_attn_prefill_session`` rewrites
    the pool to page ids (``slot // page_size``). Native KV-index runtimes retain
    token IDs and let their own translator construct the backend read table.
    """
    import torch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    pool = ReqToTokenPool(
        size=batch_size,
        max_context_len=total_len,
        device=str(torch_device),
        enable_memory_saver=False,
    )
    stride, _ = attention_kv_layout(batch_size, total_len, page_size)
    starts = torch.arange(batch_size, dtype=torch.int32, device=torch_device)
    starts.mul_(stride).add_(page_size)
    positions = torch.arange(total_len, dtype=torch.int32, device=torch_device)
    # Keep write locations independent of the table that legacy backends rewrite.
    slots = starts[:, None] + positions
    pool.req_to_token[:batch_size, :total_len] = slots
    return pool, slots


def make_radix_attention_layer(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    device: Any,
) -> Any:
    from sglang.srt.layers.radix_attention import RadixAttention

    return RadixAttention(
        num_heads=num_heads,
        head_dim=head_dim,
        scaling=head_dim**-0.5,
        num_kv_heads=num_kv_heads,
        layer_id=0,
    ).to(device)


def make_attention_batch(
    *,
    is_prefill: bool,
    attn_backend: Any,
    req_pool: Any,
    kv_pool: Any,
    token_matrix: Any,
) -> tuple[Any, Any]:
    """Build a uniform-length batch and return any KV slots to populate before decode."""
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    batch_size, length = token_matrix.shape
    device = token_matrix.device
    lengths = torch.full((batch_size,), length, dtype=torch.int32, device=device)
    # The host already knows every length. Avoid copying and reducing device
    # tensors to provide SGLang with the corresponding host metadata.
    fields = dict(
        forward_mode=ForwardMode.EXTEND if is_prefill else ForwardMode.DECODE,
        batch_size=batch_size,
        req_pool_indices=torch.arange(batch_size, dtype=torch.int32, device=device),
        seq_lens=lengths,
        seq_lens_cpu=torch.full((batch_size,), length, dtype=torch.int32, device="cpu"),
        seq_lens_sum=batch_size * length,
    )
    prefix = None
    if is_prefill:
        writes = token_matrix
        fields.update(
            extend_seq_lens=lengths,
            extend_prefix_lens=torch.zeros_like(lengths),
            extend_seq_lens_cpu=[length] * batch_size,
            extend_prefix_lens_cpu=[0] * batch_size,
            extend_num_tokens=batch_size * length,
        )
    else:
        writes = token_matrix[:, -1:]
        if length > 1:
            prefix = token_matrix[:, :-1].flatten().contiguous()

    # KV write offsets can exceed the int32 range in a large cache.
    fields["input_ids"] = torch.zeros_like(writes, dtype=torch.int64)
    fields["out_cache_loc"] = writes.flatten().to(torch.int64).contiguous()
    batch = _make_forward_batch(ForwardBatch, attn_backend, fields)
    batch.req_to_token_pool = req_pool
    batch.token_to_kv_pool = kv_pool
    bind_native_attention_forward(attn_backend, batch)
    return batch, prefix
