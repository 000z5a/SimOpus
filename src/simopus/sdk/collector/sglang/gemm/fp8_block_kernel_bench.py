"""fp8_block GEMM via direct kernels (aiter blockscale / CUDA DeepGEMM).

PerfDB ``gemm`` times ``aiter_w8a8_block_fp8_linear`` on ROCm
(synthetic block weights + optional gfx95 bpreshuffle shuffle). This matches the kernel
SGLang serving invokes without the broken ``Fp8LinearMethod.apply`` synthetic-probe path.

- **ROCm / MI350X:** ``aiter_w8a8_block_fp8_linear`` (``ENABLE_JIT_DEEPGEMM=False``).
- **CUDA Hopper+** with ``deep_gemm``: activation quant + ``gemm_nt_f8f8bf16``.
"""

from __future__ import annotations

import functools
import importlib
import os
import re
import stat
from importlib import import_module
from pathlib import Path
from typing import Any

from simopus.sdk.collector.sglang.shapes import GemmCase
from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.sglang.gemm.inputs import (
    FP8_BLOCK_SIZE,
    fp8_block_shape_supported,
    synthetic_fp8_block_checkpoint_tensors,
)

_AITER_JIT_MODULE_NAME = re.compile(r"^module_[A-Za-z0-9_]+$")
_AITER_JIT_RETRY_MARKER = "__simopus_aiter_jit_import_retry__"


# Collector only needs the M under test; avoid DeepGEMM full-M precompile sweeps.
os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")


def _cdiv(a: int, b: int) -> int:
    return -(a // -b)


def _scale_shape(
    shape: tuple[int, ...], group_shape: tuple[int, int]
) -> tuple[int, ...]:
    return tuple(_cdiv(shape[i], group_shape[i]) for i in range(len(group_shape)))


def shape_uses_aiter_bpreshuffle_gemm(*, n: int, k: int) -> bool:
    """True when gfx95 routes (n,k) to ``gemm_a8w8_blockscale_bpreshuffle`` (not Triton-tuned)."""
    try:
        fp8_utils = import_module("sglang.srt.layers.quantization.fp8_utils")
    except ImportError:
        return False
    if not getattr(fp8_utils, "_use_aiter_bpreshuffle_gfx95", False):
        return False
    return not fp8_utils.use_aiter_triton_gemm_w8a8_tuned_gfx950(n, k)


def _jit_deepgemm_enabled() -> bool:
    """True when SGLang imported ``deep_gemm`` (CUDA SM90+ / MUSA only)."""
    try:
        from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM

        return bool(ENABLE_JIT_DEEPGEMM)
    except ImportError:
        return False


def _require_sglang_fp8_block_stack() -> None:
    try:
        import sglang  # noqa: F401
    except ImportError as exc:
        raise UnsupportedSiliconCase(
            "fp8_block GEMM requires SGLang on the collection host"
        ) from exc
    if not _jit_deepgemm_enabled():
        if os.environ.get("SGLANG_USE_AITER", "").lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            raise UnsupportedSiliconCase(
                "fp8_block GEMM requires SGLANG_USE_AITER=1 on ROCm"
            )
        _hydrate_sglang_aiter_fp8_globals()
        from sglang.srt.layers.quantization.fp8_utils import (  # noqa: F401
            aiter_w8a8_block_fp8_linear,
        )

        return
    from sglang.srt.layers.deep_gemm_wrapper import DEEPGEMM_SCALE_UE8M0  # noqa: F401
    from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: F401
        per_token_group_quant_fp8,
        sglang_per_token_group_quant_fp8,
    )

    if os.environ.get("SGLANG_USE_AITER", "").lower() not in ("1", "true", "yes", "on"):
        raise UnsupportedSiliconCase(
            "fp8_block GEMM requires SGLANG_USE_AITER=1 on ROCm"
        )


def _hydrate_sglang_aiter_fp8_globals() -> None:
    """Repair SGLang globals when a Triton row imported ``fp8_utils`` first.

    SGLang 0.5.14 conditionally defines its Aiter symbols at module import time.
    A collector process intentionally switches Triton/Aiter rows, so importing a
    Triton attention row first must not poison later Aiter GEMM/FFN rows.
    """
    import aiter
    from aiter import (
        gemm_a8w8_blockscale,
        gemm_a8w8_blockscale_bpreshuffle,
        gemm_a8w8_bpreshuffle,
        get_hip_quant,
    )
    from aiter.ops.triton.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale as triton_gemm_a8w8_blockscale,
    )
    from sglang.srt.layers.quantization import fp8_utils

    fp8_utils.aiter = aiter
    fp8_utils.ck_gemm_a8w8_blockscale = gemm_a8w8_blockscale
    fp8_utils.gemm_a8w8_blockscale_bpreshuffle = gemm_a8w8_blockscale_bpreshuffle
    fp8_utils.gemm_a8w8_bpreshuffle = gemm_a8w8_bpreshuffle
    fp8_utils.triton_gemm_a8w8_blockscale = triton_gemm_a8w8_blockscale
    fp8_utils.aiter_per1x128_quant = get_hip_quant(aiter.QuantType.per_1x128)
    fp8_utils._use_aiter = True
    fp8_utils._use_aiter_gfx95 = bool(getattr(fp8_utils, "_is_gfx95_supported", False))
    fp8_utils._use_aiter_bpreshuffle_gfx95 = fp8_utils._use_aiter_gfx95


def _quantize_fp8_block_activation(
    activations: Any,
    *,
    group_size: int,
    scale_ue8m0: bool,
) -> tuple[Any, Any]:
    """Activation block-quant for DeepGEMM; ROCm-safe Triton quant on HIP."""
    import torch

    kwargs = {
        "group_size": group_size,
        "column_major_scales": True,
        "scale_tma_aligned": True,
        "scale_ue8m0": scale_ue8m0,
    }
    if getattr(torch.version, "hip", None) is not None:
        from sglang.srt.layers.quantization.fp8_kernel import per_token_group_quant_fp8

        return per_token_group_quant_fp8(activations, **kwargs)

    from sglang.srt.layers.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    return sglang_per_token_group_quant_fp8(activations, **kwargs)


def _maybe_shuffle_aiter_block_weight(weight: Any, *, n: int, k: int) -> Any:
    """Match gfx95 aiter bpreshuffle layout when not on the Triton-tuned (n,k) list."""
    try:
        from aiter.ops.shuffle import shuffle_weight
    except ImportError:
        return weight
    if shape_uses_aiter_bpreshuffle_gemm(n=n, k=k):
        return shuffle_weight(weight.contiguous(), (16, 16))
    return weight


def _is_completed_aiter_jit_module(module_name: str) -> bool:
    """Return whether AITER built the named module in its active external JIT dir."""
    jit_dir = os.environ.get("AITER_JIT_DIR", "").strip()
    if (
        not jit_dir
        or not module_name
        or _AITER_JIT_MODULE_NAME.fullmatch(module_name) is None
    ):
        return False

    try:
        module_stat = (Path(jit_dir) / f"{module_name}.so").stat()
    except OSError:
        return False
    return stat.S_ISREG(module_stat.st_mode) and module_stat.st_size > 0


def _install_aiter_jit_import_retry() -> None:
    """Retry one exact post-build custom-op import after invalidating caches."""
    from aiter.jit import core as aiter_jit_core

    original_get_module_custom_op = aiter_jit_core.get_module_custom_op
    if getattr(original_get_module_custom_op, _AITER_JIT_RETRY_MARKER, False):
        return

    @functools.wraps(original_get_module_custom_op)
    def get_module_custom_op_with_retry(md_name: str) -> Any:
        try:
            return original_get_module_custom_op(md_name)
        except ModuleNotFoundError as exc:
            if exc.name != md_name or not _is_completed_aiter_jit_module(md_name):
                raise
            importlib.invalidate_caches()
            return original_get_module_custom_op(md_name)

    setattr(get_module_custom_op_with_retry, _AITER_JIT_RETRY_MARKER, True)
    aiter_jit_core.get_module_custom_op = get_module_custom_op_with_retry


def _build_fp8_block_deepgemm_kernel(case: GemmCase):
    """Benchmark block-scaled FP8 GEMM with DeepGEMM on CUDA."""
    import torch
    from sglang.srt.layers.deep_gemm_wrapper import (
        DEEPGEMM_SCALE_UE8M0,
        gemm_nt_f8f8bf16,
    )

    device = torch.device("cuda")
    m, n, k = case.m, case.n, case.k
    dtype = torch.bfloat16
    fp8_info = torch.finfo(torch.float8_e4m3fn)

    a_bf16 = torch.randn(m, k, dtype=dtype, device=device)
    b_fp32 = (torch.rand(n, k, device=device) - 0.5) * 2 * fp8_info.max
    b_fp8 = b_fp32.clamp(min=fp8_info.min, max=fp8_info.max).to(torch.float8_e4m3fn)
    del b_fp32
    scale_b = torch.randn(
        _scale_shape(b_fp8.shape, (FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)), device=device
    )
    out = torch.empty((m, n), device=device, dtype=dtype)

    def gemm_op() -> None:
        a_fp8, scale_a = _quantize_fp8_block_activation(
            a_bf16,
            group_size=FP8_BLOCK_SIZE,
            scale_ue8m0=DEEPGEMM_SCALE_UE8M0,
        )
        gemm_nt_f8f8bf16((a_fp8, scale_a), (b_fp8, scale_b), out)

    return gemm_op


def _build_fp8_block_aiter_kernel(case: GemmCase):
    """ROCm aiter blockscale path (``aiter_w8a8_block_fp8_linear``)."""
    import torch

    _install_aiter_jit_import_retry()
    from sglang.srt.layers.quantization.fp8_utils import aiter_w8a8_block_fp8_linear

    device = torch.device("cuda")
    m, n, k = case.m, case.n, case.k
    dtype = torch.bfloat16

    a_bf16 = torch.randn(m, k, dtype=dtype, device=device)
    q_weight, scale_b = synthetic_fp8_block_checkpoint_tensors(n, k, device)
    q_weight = _maybe_shuffle_aiter_block_weight(q_weight, n=n, k=k)

    def gemm_op() -> None:
        aiter_w8a8_block_fp8_linear(
            a_bf16,
            q_weight,
            [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE],
            scale_b,
            input_scale=None,
            bias=None,
        )

    return gemm_op


def build_fp8_block_direct_kernel(case: GemmCase):
    """Return a callable that runs one fp8_block GEMM (DeepGEMM or aiter direct)."""
    if not fp8_block_shape_supported(n=case.n, k=case.k):
        raise UnsupportedSiliconCase(
            f"fp8_block GEMM requires n,k >= {FP8_BLOCK_SIZE} and n,k divisible by "
            f"{FP8_BLOCK_SIZE}; got m={case.m} n={case.n} k={case.k}"
        )
    _require_sglang_fp8_block_stack()
    if _jit_deepgemm_enabled():
        return _build_fp8_block_deepgemm_kernel(case)
    return _build_fp8_block_aiter_kernel(case)
