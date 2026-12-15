"""Masked GLM MLA concatenation through the installed SGLang kernel owner."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_INSTALLED = False

if TYPE_CHECKING:
    import triton.language as tl


def _build_concat_kernel() -> Any:
    """Build the masked Triton kernel lazily so CPU-only installs can import."""
    jit = importlib.import_module("triton").jit
    globals()["tl"] = importlib.import_module("triton.language")

    @jit
    def concat_and_cast_mha_k_kernel(
        k_ptr,
        k_nope_ptr,
        k_rope_ptr,
        head_cnt: tl.constexpr,
        k_stride0: tl.constexpr,
        k_stride1: tl.constexpr,
        nope_stride0: tl.constexpr,
        nope_stride1: tl.constexpr,
        rope_stride0: tl.constexpr,
        nope_dim: tl.constexpr,
        rope_dim: tl.constexpr,
    ):
        pid_loc = tl.program_id(0)
        head_range = tl.arange(0, head_cnt)
        k_head_ptr = k_ptr + pid_loc * k_stride0 + head_range[:, None] * k_stride1

        # GLM-5.2 uses a 192-wide non-RoPE section. Triton requires arange
        # bounds to be powers of two, so pad to the supported 256-wide head
        # and mask the extra lanes.
        nope_offs = tl.arange(0, 256)
        nope_mask = nope_offs < nope_dim
        src_nope_ptr = (
            k_nope_ptr
            + pid_loc * nope_stride0
            + head_range[:, None] * nope_stride1
            + nope_offs[None, :]
        )
        dst_nope_ptr = k_head_ptr + nope_offs[None, :]
        src_nope = tl.load(src_nope_ptr, mask=nope_mask[None, :], other=0)
        tl.store(dst_nope_ptr, src_nope, mask=nope_mask[None, :])

        rope_offs = tl.arange(0, 64)
        rope_mask = rope_offs < rope_dim
        src_rope_ptr = k_rope_ptr + pid_loc * rope_stride0 + rope_offs[None, :]
        dst_rope_ptr = k_head_ptr + nope_dim + rope_offs[None, :]
        src_rope = tl.load(src_rope_ptr, mask=rope_mask[None, :], other=0)
        tl.store(dst_rope_ptr, src_rope, mask=rope_mask[None, :])

    return concat_and_cast_mha_k_kernel


def install_glm_triton_cache_compat() -> bool:
    """Install the masked cache-concatenation kernel in SGLang's module."""
    global _INSTALLED
    if _INSTALLED:
        return True
    modern = "sglang.kernels.ops.attention.mla_qk_prep"
    try:
        cache_ops = importlib.import_module(modern)
    except ModuleNotFoundError as error:
        # Only absence of this owner permits the older layout. A missing
        # dependency inside a present owner remains the original runtime error.
        if not error.name or not (
            modern == error.name or modern.startswith(error.name + ".")
        ):
            raise
        cache_ops = importlib.import_module("sglang.kernels.ops.kvcache.cache_ops")
    if not hasattr(cache_ops, "concat_and_cast_mha_k_kernel"):
        raise RuntimeError("installed SGLang MLA concatenation kernel owner changed")
    cache_ops.concat_and_cast_mha_k_kernel = _build_concat_kernel()
    _INSTALLED = True
    return True
