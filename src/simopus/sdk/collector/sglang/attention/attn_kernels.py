"""Dense (MHA/GQA) attention through SGLang's ``RadixAttention``, for the simple task.

Owns ROCm backend selection and the mock ModelRunner / ForwardBatch setup. Prefill runs
the EXTEND path; decode runs single-token decode against a prefix KV that the untimed
setup fills (``set_kv_buffer``).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from simopus.sdk.collector.tasks.simple import Prepared

from simopus.sdk.collector.sglang.shapes import AttnPrefillCase
from simopus.sdk.collector.sglang.shapes import AttnDecodeCase
from simopus.sdk.collector.sglang.attention.attention_runtime_compat import (
    bind_native_attention_backend,
)
from simopus.sdk.collector.sglang.attention.attention_runtime_compat import (
    prefill_read_index_table,
)
from simopus.sdk.collector.sglang.attention.attention_runtime_compat import (
    native_kv_translator_class,
)
from simopus.sdk.collector.sglang.attention.attention_runtime_compat import (
    prepare_native_attention_kv,
)


def _attn_forward_context(attn_backend: Any):
    """Version-adaptive active forward context for the attention forward.

    Newer sglang reads ``attn_backend`` from a module-global forward context
    (``get_forward_context().attn_backend``) instead of ``forward_batch.attn_backend``;
    the attention layer asserts a context is active. Enter it when available, else no-op
    (older builds that take ``attn_backend`` on ForwardBatch)."""
    try:
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
    except Exception:
        return contextlib.nullcontext()
    return forward_context(ForwardContext(attn_backend=attn_backend))


# Backend import paths tried in order when SGLANG_USE_AITER=1 (ROCm serving default).
_AITER_BACKEND_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("sglang.srt.layers.attention.aiter_backend", "AiterAttnBackend"),
    ("sglang.srt.layers.attention.aiter_attn_backend", "AiterAttnBackend"),
)


@dataclass(frozen=True, slots=True)
class AttentionSession:
    """Fixed-shape attention forward and its untimed setup/cleanup.

    Call ``setup_fn`` once before warmup, capture or timing, then reuse
    ``run_forward`` with the prepared metadata for every forward.
    """

    run_forward: Callable[[], None]
    kernel_source: str
    setup_fn: Callable[[], None] | None = None
    teardown_fn: Callable[[], None] | None = None


def apply_attention_kernel_source_env(kernel_source: str) -> None:
    """Align process env with the ``kernel_source`` row being collected."""
    if kernel_source == "aiter":
        os.environ["SGLANG_USE_AITER"] = "1"
        os.environ.setdefault("SGLANG_USE_AITER_FP8_PER_TOKEN", "1")
    elif kernel_source == "triton":
        os.environ["SGLANG_USE_AITER"] = "0"
    else:
        raise ValueError(f"Unsupported attention kernel_source {kernel_source!r}")


@contextlib.contextmanager
def attention_kernel_source_env(kernel_source):
    """Restore temporary attention dispatch flags on success and on failure."""
    names = ("SGLANG_USE_AITER", "SGLANG_USE_AITER_FP8_PER_TOKEN")
    previous = {name: os.environ.get(name) for name in names}
    try:
        apply_attention_kernel_source_env(kernel_source)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def resolve_attention_kernel_source() -> str:
    """Default kernel source for the active SGLang attention backend."""
    return "aiter" if os.environ.get("SGLANG_USE_AITER", "0") == "1" else "triton"


def _cuda_synchronize() -> Callable[[], None] | None:
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.synchronize if torch.cuda.is_available() else None


def build_attn_prefill_session(
    case: AttnPrefillCase,
    *,
    device: str | None = None,
    page_size: int = 64,
) -> AttentionSession:
    """Construct RadixAttention + EXTEND ForwardBatch mocks for one prefill case."""
    import torch

    from simopus.sdk.collector.sglang.attention._attn_mocks import attention_kv_layout
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        create_req_to_token_pool,
    )
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        init_dp_attention_for_mock,
    )
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        make_attention_batch,
    )
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        make_mock_model_runner,
    )
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        make_radix_attention_layer,
    )

    if native_kv_translator_class() is not None:
        init_dp_attention_for_mock(
            page_size=page_size,
            kv_cache_dtype="fp8_e4m3" if case.kv_cache_dtype == "fp8" else "auto",
            kernel_source=resolve_attention_kernel_source(),
        )
    else:
        init_dp_attention_for_mock()

    torch_device = torch.device(device or "cuda")

    use_fp8_kv = case.kv_cache_dtype == "fp8"
    kvtype = torch.float8_e4m3fn if use_fp8_kv else torch.bfloat16

    model_runner = make_mock_model_runner(
        torch_device,
        num_heads=case.num_heads,
        num_kv_heads=case.num_kv_heads,
        head_dim=case.head_dim,
        kv_cache_dtype="fp8_e4m3" if use_fp8_kv else "auto",
        page_size=page_size,
        context_len=case.seq_len,
        kernel_source=resolve_attention_kernel_source(),
    )
    model_runner.kv_cache_dtype = kvtype

    req_pool, token_matrix = create_req_to_token_pool(
        batch_size=case.batch_size,
        total_len=case.seq_len,
        page_size=page_size,
        torch_device=torch_device,
    )
    model_runner.req_to_token_pool = req_pool

    _, kv_cache_size = attention_kv_layout(case.batch_size, case.seq_len, page_size)
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    kv_pool = MHATokenToKVPool(
        size=kv_cache_size,
        page_size=page_size,
        dtype=kvtype,
        head_num=case.num_kv_heads,
        head_dim=case.head_dim,
        layer_num=1,
        device=str(torch_device),
        enable_memory_saver=False,
    )
    model_runner.token_to_kv_pool = kv_pool
    native_kv = prepare_native_attention_kv(model_runner)

    attn_backend, kernel_source = resolve_rocm_attn_backend(model_runner)
    model_runner.attn_backend = attn_backend
    bind_native_attention_backend(model_runner, attn_backend)

    # Legacy Aiter copies page IDs into its prefill table. The native translator
    # instead owns token-to-page conversion, so its request table keeps token IDs.
    req_pool.req_to_token[: case.batch_size, : case.seq_len] = prefill_read_index_table(
        token_matrix,
        kernel_source=kernel_source,
        page_size=page_size,
        native_kv=native_kv,
    ).to(torch.int32)

    layer = make_radix_attention_layer(
        num_heads=case.num_heads,
        num_kv_heads=case.num_kv_heads,
        head_dim=case.head_dim,
        device=torch_device,
    )

    q = torch.randn(
        case.batch_size * case.seq_len,
        case.num_heads,
        case.head_dim,
        device=torch_device,
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        case.batch_size * case.seq_len,
        case.num_kv_heads,
        case.head_dim,
        device=torch_device,
        dtype=torch.bfloat16,
    )
    v = torch.randn(
        case.batch_size * case.seq_len,
        case.num_kv_heads,
        case.head_dim,
        device=torch_device,
        dtype=torch.bfloat16,
    )

    forward_batch, _ = make_attention_batch(
        is_prefill=True,
        attn_backend=attn_backend,
        req_pool=req_pool,
        kv_pool=kv_pool,
        token_matrix=token_matrix,
    )

    # FP8 KV cache controls pool storage; fp8 prefill FMHA also casts live Q/K/V.
    if case.attn_dtype == "fp8":
        if case.kv_cache_dtype != "fp8":
            raise ValueError("fp8 prefill FMHA requires fp8 KV cache dtype")
        q = q.to(kvtype)
        k = k.to(kvtype)
        v = v.to(kvtype)

    sync_cb = _cuda_synchronize()

    def setup_fn() -> None:
        # The fixed-shape kernel probe excludes metadata preparation from timing
        # and capture; native prefill metadata may synchronize with the host.
        attn_backend.init_forward_metadata(forward_batch)

    def run_timed_forward() -> None:
        with _attn_forward_context(attn_backend):
            layer(q, k, v, forward_batch)

    def teardown() -> None:
        if sync_cb is not None:
            sync_cb()
        if hasattr(attn_backend, "forward_metadata"):
            attn_backend.forward_metadata = None

    return AttentionSession(
        run_forward=run_timed_forward,
        kernel_source=kernel_source,
        setup_fn=setup_fn,
        teardown_fn=teardown,
    )


def build_attn_decode_session(
    case: AttnDecodeCase,
    *,
    device: str | None = None,
    page_size: int = 64,
) -> AttentionSession:
    """Construct RadixAttention + DECODE ForwardBatch with pre-filled prefix KV."""
    import torch

    from simopus.sdk.collector.sglang.attention._attn_mocks import attention_kv_layout
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        create_req_to_token_pool,
    )
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        init_dp_attention_for_mock,
    )
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        make_attention_batch,
    )
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        make_mock_model_runner,
    )
    from simopus.sdk.collector.sglang.attention._attn_mocks import (
        make_radix_attention_layer,
    )

    if native_kv_translator_class() is not None:
        init_dp_attention_for_mock(
            page_size=page_size,
            kv_cache_dtype="fp8_e4m3" if case.kv_cache_dtype == "fp8" else "auto",
            kernel_source=resolve_attention_kernel_source(),
        )
    else:
        init_dp_attention_for_mock()

    torch_device = torch.device(device or "cuda")

    use_fp8_kv = case.kv_cache_dtype == "fp8"
    kvtype = torch.float8_e4m3fn if use_fp8_kv else torch.bfloat16

    model_runner = make_mock_model_runner(
        torch_device,
        num_heads=case.num_heads,
        num_kv_heads=case.num_kv_heads,
        head_dim=case.head_dim,
        kv_cache_dtype="fp8_e4m3" if use_fp8_kv else "auto",
        page_size=page_size,
        context_len=case.prefix_len + 1,
        kernel_source=resolve_attention_kernel_source(),
    )
    model_runner.kv_cache_dtype = kvtype

    total_len = case.prefix_len + 1
    req_pool, token_matrix = create_req_to_token_pool(
        batch_size=case.batch_size,
        total_len=total_len,
        page_size=page_size,
        torch_device=torch_device,
    )
    model_runner.req_to_token_pool = req_pool

    _, kv_cache_size = attention_kv_layout(case.batch_size, total_len, page_size)
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    kv_pool = MHATokenToKVPool(
        size=kv_cache_size,
        page_size=page_size,
        dtype=kvtype,
        head_num=case.num_kv_heads,
        head_dim=case.head_dim,
        layer_num=1,
        device=str(torch_device),
        enable_memory_saver=False,
    )
    model_runner.token_to_kv_pool = kv_pool
    prepare_native_attention_kv(model_runner)

    attn_backend, kernel_source = resolve_rocm_attn_backend(model_runner)
    model_runner.attn_backend = attn_backend
    bind_native_attention_backend(model_runner, attn_backend)

    layer = make_radix_attention_layer(
        num_heads=case.num_heads,
        num_kv_heads=case.num_kv_heads,
        head_dim=case.head_dim,
        device=torch_device,
    )

    q = torch.randn(
        case.batch_size,
        case.num_heads,
        case.head_dim,
        device=torch_device,
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        case.batch_size,
        case.num_kv_heads,
        case.head_dim,
        device=torch_device,
        dtype=torch.bfloat16,
    )
    v = torch.randn(
        case.batch_size,
        case.num_kv_heads,
        case.head_dim,
        device=torch_device,
        dtype=torch.bfloat16,
    )

    forward_batch, prefix_loc = make_attention_batch(
        is_prefill=False,
        attn_backend=attn_backend,
        req_pool=req_pool,
        kv_pool=kv_pool,
        token_matrix=token_matrix,
    )

    cache_k: Any | None = None
    cache_v: Any | None = None
    if prefix_loc is not None and prefix_loc.numel() > 0:
        cache_k = torch.randn(
            prefix_loc.numel(),
            case.num_kv_heads,
            case.head_dim,
            device=torch_device,
            dtype=torch.bfloat16,
        )
        cache_v = torch.randn(
            prefix_loc.numel(),
            case.num_kv_heads,
            case.head_dim,
            device=torch_device,
            dtype=torch.bfloat16,
        )

    def setup_fn() -> None:
        if prefix_loc is not None and cache_k is not None and cache_v is not None:
            kv_pool.set_kv_buffer(
                layer,
                prefix_loc.to(torch.int64),
                cache_k,
                cache_v,
                layer.k_scale,
                layer.v_scale,
            )
        attn_backend.init_forward_metadata(forward_batch)

    sync_cb = _cuda_synchronize()

    def run_forward() -> None:
        with _attn_forward_context(attn_backend):
            layer(q, k, v, forward_batch)

    def teardown() -> None:
        if sync_cb is not None:
            sync_cb()
        if hasattr(attn_backend, "forward_metadata"):
            attn_backend.forward_metadata = None

    return AttentionSession(
        run_forward=run_forward,
        kernel_source=kernel_source,
        setup_fn=setup_fn,
        teardown_fn=teardown,
    )


def resolve_rocm_attn_backend(model_runner: Any) -> tuple[Any, str]:
    """Pick SGLang attention backend on ROCm; return (backend, kernel_source)."""
    if resolve_attention_kernel_source() == "aiter":
        import importlib

        discovery_errors = []
        last_error = None
        for module_path, class_name in _AITER_BACKEND_CANDIDATES:
            try:
                module = importlib.import_module(module_path)
                backend_cls = getattr(module, class_name)
            except (ImportError, AttributeError) as error:
                discovery_errors.append(f"{module_path}.{class_name}: {error}")
                last_error = error
                continue
            # A runtime/setup error must not substitute another implementation
            # for the requested Aiter row or hide its original traceback.
            return backend_cls(model_runner), "aiter"
        raise RuntimeError(
            "Requested Aiter attention backend is unavailable; "
            + "; ".join(discovery_errors)
        ) from last_error

    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    return TritonAttnBackend(model_runner), "triton"


def _prepare_attention(
    inputs: Mapping[str, Any], build: Callable[[], AttentionSession]
) -> Prepared:
    """Build an attention session under its kernel source and hand it to the simple task."""
    stack = contextlib.ExitStack()
    try:
        stack.enter_context(attention_kernel_source_env(str(inputs["kernel_source"])))
        session = build()
        if session.teardown_fn is not None:
            stack.callback(session.teardown_fn)
    except BaseException:
        stack.close()
        raise
    return Prepared(
        calls={"kernel": session.run_forward},
        sync=_cuda_synchronize(),
        setup=session.setup_fn,
        close=stack.close,
        graph=str(inputs.get("exec_mode", "eager")) == "cuda_graph",
    )


def prepare_attn_prefill(inputs: Mapping[str, Any], fixture: Any = None) -> Prepared:
    """Prepare one prefill attention run point for the simple task.

    ``inputs`` uses the plan field names: ``batch_size``, ``extend_len``, ``num_heads``,
    ``num_kv_heads``, ``head_dim``, ``attn_dtype``, ``kv_cache_dtype``, ``exec_mode`` and
    ``kernel_source``. With ``exec_mode == "cuda_graph"`` the forward is captured into a
    graph after warmup and the replay is timed.
    """
    case = AttnPrefillCase(
        batch_size=int(inputs["batch_size"]),
        seq_len=int(inputs["extend_len"]),
        num_heads=int(inputs["num_heads"]),
        num_kv_heads=int(inputs["num_kv_heads"]),
        head_dim=int(inputs["head_dim"]),
        attn_dtype=str(inputs["attn_dtype"]),
        kv_cache_dtype=str(inputs["kv_cache_dtype"]),
    )
    return _prepare_attention(inputs, lambda: build_attn_prefill_session(case))


def prepare_attn_decode(inputs: Mapping[str, Any], fixture: Any = None) -> Prepared:
    """Prepare one decode attention run point for the simple task.

    ``inputs`` uses the plan field names; ``prefix_len`` is the length of the KV prefix
    filled before timing.
    """
    case = AttnDecodeCase(
        batch_size=int(inputs["batch_size"]),
        prefix_len=int(inputs["prefix_len"]),
        num_heads=int(inputs["num_heads"]),
        num_kv_heads=int(inputs["num_kv_heads"]),
        head_dim=int(inputs["head_dim"]),
        attn_dtype=str(inputs["attn_dtype"]),
        kv_cache_dtype=str(inputs["kv_cache_dtype"]),
    )
    return _prepare_attention(inputs, lambda: build_attn_decode_session(case))
