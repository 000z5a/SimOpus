"""Compatibility shims for SGLang 0.5.12 + newer ROCm aiter MLA kernels.

ROCm/aiter#3391 added a required ``num_kv_splits`` int to ``mla_reduce_v1``.
SGLang 0.5.12 ``mla_fp8_prefill_attn`` still calls the pre-change 8-arg form.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable
from typing import Any

_INSTALLED = False
_NUM_KV_SPLITS: contextvars.ContextVar[int] = contextvars.ContextVar(
    "simopus_mla_num_kv_splits",
    default=1,
)


def _resolve_num_kv_splits(backend: Any) -> int:
    num_kv_splits = 1
    metadata = getattr(backend, "forward_metadata", None)
    if metadata is not None:
        num_kv_splits = getattr(metadata, "num_kv_splits", None)
    if num_kv_splits is None:
        num_kv_splits = getattr(backend, "max_split_per_batch", None)
    return int(num_kv_splits or 1)


def compat_mla_reduce_v1(
    original: Callable[..., Any],
    /,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Adapt ``mla_reduce_v1`` across aiter signatures that differ only by the
    optional ``num_kv_splits`` arg at index 6:

    * 8-arg: ``(po, pl, indptr, final_map, partial_map, max_seqlen_q, out, final_lse)``
      — SGLang 0.5.12, and current aiter (num_kv_splits removed).
    * 9-arg: inserts ``num_kv_splits`` at index 6 — aiter around #3391.

    Try the call as-is, then flip arity (add/drop ``num_kv_splits`` at index 6) on an
    argument-count/type mismatch. Works regardless of which side changed.
    """
    try:
        return original(*args, **kwargs)
    except (RuntimeError, TypeError):
        if len(args) == 9:
            # 9-arg call (num_kv_splits at index 6) -> 8-arg op: drop it.
            return original(*(args[:6] + args[7:]), **kwargs)
        if len(args) == 8:
            # 8-arg call -> 9-arg op: insert num_kv_splits at index 6.
            num_kv_splits = int(kwargs.pop("num_kv_splits", _NUM_KV_SPLITS.get()))
            return original(*(args[:6] + (num_kv_splits,) + args[6:]), **kwargs)
        raise


def _make_mla_fp8_prefill_attn_fixed(
    *,
    mla_prefill_ps_asm_fwd: Callable[..., Any],
    mla_reduce_v1: Callable[..., Any],
    fp8_dtype: Any,
):
    """Return a drop-in ``mla_fp8_prefill_attn`` with the fixed reduce call."""

    def mla_fp8_prefill_attn_fixed(self, q, k, v, layer):
        import torch

        total_q = q.shape[0]
        nhead = layer.tp_q_head_num
        v_head_dim = layer.v_head_dim

        if q.dtype != fp8_dtype:
            q = q.to(fp8_dtype)
        if k.dtype != fp8_dtype:
            k = k.to(fp8_dtype)
        if v.dtype != fp8_dtype:
            v = v.to(fp8_dtype)
        one_scale = torch.ones((), dtype=torch.float32, device=q.device)

        tile_q = 256
        reduce_indptr = self.forward_metadata.reduce_indptr
        reduce_final_map = self.forward_metadata.reduce_final_map
        reduce_partial_map = self.forward_metadata.reduce_partial_map
        num_kv_splits = _resolve_num_kv_splits(self)

        logits = torch.empty(
            (reduce_partial_map.size(0) * tile_q, nhead, v_head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        attn_lse = torch.empty(
            (reduce_partial_map.size(0) * tile_q, nhead),
            dtype=torch.float32,
            device=q.device,
        )
        final_lse = torch.empty(
            (total_q, nhead),
            dtype=torch.float32,
            device=q.device,
        )
        output = q.new_empty(
            (total_q, nhead, v_head_dim),
            dtype=self.input_dtype,
        )

        mla_prefill_ps_asm_fwd(
            q,
            k,
            v,
            self.forward_metadata.qo_indptr,
            self.forward_metadata.kv_indptr,
            self.forward_metadata.fp8_prefill_kv_indices,
            self.forward_metadata.work_indptr,
            self.forward_metadata.work_info_set,
            self.forward_metadata.max_q_len,
            layer.scaling,
            True,
            logits,
            attn_lse,
            output,
            one_scale,
            one_scale,
            one_scale,
        )
        # aiter's mla_reduce_v1 signature varies by version: newer builds take
        # (..., reduce_partial_map, max_seqlen_q, final_output, final_lse) = 8 args
        # (num_kv_splits dropped); older builds also took num_kv_splits (9 args).
        try:
            mla_reduce_v1(
                logits,
                attn_lse,
                reduce_indptr,
                reduce_final_map,
                reduce_partial_map,
                tile_q,
                output,
                final_lse,
            )
        except (TypeError, RuntimeError):
            mla_reduce_v1(
                logits,
                attn_lse,
                reduce_indptr,
                reduce_final_map,
                reduce_partial_map,
                tile_q,
                num_kv_splits,
                output,
                final_lse,
            )
        return output

    return mla_fp8_prefill_attn_fixed


def install_aiter_mla_reduce_compat() -> bool:
    """Patch SGLang aiter MLA FP8 prefill for post-#3391 ``mla_reduce_v1`` API."""
    global _INSTALLED
    if _INSTALLED:
        return True

    try:
        from sglang.srt.layers.attention import aiter_backend as aiter_mod
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
        from sglang.srt.layers.quantization.fp8_kernel import fp8_dtype
    except ImportError:
        return False

    if getattr(aiter_mod, "_simopus_mla_reduce_compat", False):
        _INSTALLED = True
        return True

    original_reduce = aiter_mod.mla_reduce_v1

    def patched_mla_reduce_v1(*args: Any, **kwargs: Any) -> Any:
        return compat_mla_reduce_v1(original_reduce, *args, **kwargs)

    fixed_prefill = _make_mla_fp8_prefill_attn_fixed(
        mla_prefill_ps_asm_fwd=aiter_mod.mla_prefill_ps_asm_fwd,
        mla_reduce_v1=original_reduce,
        fp8_dtype=fp8_dtype,
    )

    aiter_mod.mla_reduce_v1 = patched_mla_reduce_v1
    AiterAttnBackend.mla_fp8_prefill_attn = fixed_prefill
    try:
        import aiter as aiter_pkg

        aiter_pkg.mla_reduce_v1 = patched_mla_reduce_v1
    except ImportError:
        pass
    aiter_mod._simopus_mla_reduce_compat = True
    _INSTALLED = True
    return True
