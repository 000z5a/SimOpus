"""One GEMM through SGLang's quantization method, prepared for the simple task.

The measured call is the ``quant_method.apply()`` path SGLang linear layers use at serving
(``UnquantizedLinearMethod`` for bf16, ``Fp8LinearMethod`` for fp8 on ROCm). **fp8_block**
on ROCm uses :func:`simopus.sdk.collector.sglang.gemm.fp8_block_kernel_bench.build_fp8_block_direct_kernel`
(the ``aiter_w8a8_block_fp8_linear`` kernel); a synthetic ``Fp8LinearMethod.apply`` probe
faults on MI350X silicon.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from typing import Any

from simopus.sdk.collector.execution.device import require_rocm
from simopus.sdk.collector.execution.device import torch_sync
from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.execution.native_environment import native_source_environment
from simopus.sdk.collector.sglang.shapes import GemmCase
from simopus.sdk.collector.tasks.simple import Prepared

# DeepSeek / V3 block-FP8 checkpoints use 128×128 weight blocks (HF ``weight_block_size``).
_FP8_BLOCK_SIZE = 128


def resolve_kernel_source(quant: str) -> str:
    """Map quant mode to ``kernel_source`` for perf rows and estimator lookup."""
    if quant in ("fp8", "fp8_block"):
        return "aiter"
    if os.environ.get("SGLANG_USE_AITER", "").lower() in ("1", "true", "yes", "on"):
        return "aiter"
    return "hipblaslt"


@contextmanager
def dispatch_env_for_kernel_source(kernel_source: str) -> Iterator[None]:
    """Select ``kernel_source`` for the SGLang quantization methods.

    A worker process bound to one kernel source keeps its binding; any other caller gets
    the dispatch environment of the source for the duration of the block.
    """
    with native_source_environment(kernel_source):
        yield


def require_sglang_stack(*, quant: str | None = None) -> None:
    """Raise if the host cannot run GEMM collection through SGLang quant methods."""
    require_rocm()
    try:
        import sglang  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "GEMM collection requires SGLang on the collection host. "
            "Install SGLang-ROCm (pip install -e python[all_hip])."
        ) from exc
    if quant in ("fp8", "fp8_block"):
        try:
            import aiter  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "fp8 / fp8_block GEMM requires aiter on ROCm (SGLANG_USE_AITER=1)."
            ) from exc


def build_sglang_gemm_kernel(case: GemmCase) -> Callable[[], None]:
    """Return a callable that runs one GEMM case through SGLang quant methods."""
    require_sglang_stack(quant=case.quant)

    if case.quant == "bfloat16":
        return _build_bf16_kernel(case)
    if case.quant == "fp8":
        return _build_fp8_kernel(case)
    if case.quant == "fp8_block":
        from simopus.sdk.collector.sglang.gemm.fp8_block_kernel_bench import (
            FP8_BLOCK_SIZE,
        )
        from simopus.sdk.collector.sglang.gemm.fp8_block_kernel_bench import (
            build_fp8_block_direct_kernel,
        )

        if case.n < FP8_BLOCK_SIZE or case.k < FP8_BLOCK_SIZE:
            raise UnsupportedSiliconCase(
                f"fp8_block GEMM collection requires n,k >= {FP8_BLOCK_SIZE}; "
                f"got m={case.m} n={case.n} k={case.k}"
            )
        return build_fp8_block_direct_kernel(case)
    raise UnsupportedSiliconCase(
        f"GEMM collection quant {case.quant!r} is not implemented for SGLang on ROCm yet"
    )


def _build_bf16_kernel(case: GemmCase) -> Callable[[], None]:
    """bf16 via ``UnquantizedLinearMethod.apply`` (``tgemm.mm`` or ``F.linear``)."""
    quant_method, _layer, activations = _create_bf16_linear_probe(case)

    def run_bf16_linear() -> None:
        quant_method.apply(_layer, activations, bias=None)

    return run_bf16_linear


def _build_fp8_kernel(case: GemmCase) -> Callable[[], None]:
    """fp8 via ``Fp8LinearMethod.apply`` → ``apply_fp8_linear`` (+ aiter when enabled)."""
    quant_method, _layer, activations = _create_fp8_linear_probe(case)

    def run_fp8_linear() -> None:
        quant_method.apply(_layer, activations, bias=None)

    return run_fp8_linear


def _require_bf16_backend_binding(quant_method_type: Any) -> None:
    """Reject a known stale native binding without modifying framework globals."""
    requested = os.environ.get("SGLANG_USE_AITER")
    bound = getattr(quant_method_type.apply, "__globals__", {}).get("_use_aiter")
    if requested in {"0", "1"} and type(bound) is bool and bound != (requested == "1"):
        raise RuntimeError(
            "SGLang BF16 linear backend was already bound at import: "
            f"SGLANG_USE_AITER={requested}, native _use_aiter={bound}. "
            "Collect this backend in a fresh process with its environment bound "
            "before importing the native adapter."
        )


def _create_bf16_linear_probe(case: GemmCase) -> tuple[Any, Any, Any]:
    import torch
    import torch.nn as nn

    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    _require_bf16_backend_binding(UnquantizedLinearMethod)

    device = torch.device("cuda")
    layer = nn.Module()
    quant_method = UnquantizedLinearMethod()
    quant_method.create_weights(
        layer,
        input_size_per_partition=case.k,
        output_partition_sizes=[case.n],
        input_size=case.k,
        output_size=case.n,
        params_dtype=torch.bfloat16,
    )
    layer.weight.data = torch.randn(case.n, case.k, device=device, dtype=torch.bfloat16)
    activations = torch.randn(case.m, case.k, device=device, dtype=torch.bfloat16)
    return quant_method, layer, activations


def _create_fp8_linear_probe(case: GemmCase) -> tuple[Any, Any, Any]:
    import torch
    import torch.nn as nn

    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

    device = torch.device("cuda")
    config = Fp8Config(is_checkpoint_fp8_serialized=False, activation_scheme="dynamic")
    layer = nn.Module()
    quant_method = Fp8LinearMethod(config)
    quant_method.create_weights(
        layer,
        input_size_per_partition=case.k,
        output_partition_sizes=[case.n],
        input_size=case.k,
        output_size=case.n,
        params_dtype=torch.bfloat16,
    )
    layer.weight.data = torch.randn(case.n, case.k, device=device, dtype=torch.bfloat16)
    try:
        quant_method.process_weights_after_loading(layer)
    except Exception as exc:
        raise UnsupportedSiliconCase(
            f"fp8 GEMM collection m={case.m} n={case.n} k={case.k}: "
            f"SGLang weight prep failed ({exc}). "
            "Ensure SGLANG_USE_AITER=1 and aiter are installed."
        ) from exc
    activations = torch.randn(case.m, case.k, device=device, dtype=torch.bfloat16)
    return quant_method, layer, activations


def prepare_gemm(inputs: Mapping[str, Any], fixture: Any = None) -> Prepared:
    """Prepare one GEMM run point for the simple task.

    ``inputs`` holds ``m``, ``n``, ``k``, ``quant`` and ``kernel_source``, and may hold
    ``exec_mode``: with ``"cuda_graph"`` the GEMM is captured into a CUDA graph after
    the warmups and the replay is timed; with ``"eager"`` or without it the GEMM is
    called directly. The dispatch environment of the kernel source stays set until the
    prepared target is closed.

    Example:
        ``prepare_gemm({"m": 1, "n": 4096, "k": 4096, "quant": "bfloat16",
        "kernel_source": "hipblaslt"}).calls["kernel"]()`` runs the GEMM once.
    """
    exec_mode = inputs.get("exec_mode")
    case = GemmCase(
        int(inputs["m"]),
        int(inputs["n"]),
        int(inputs["k"]),
        str(inputs["quant"]),
        None if exec_mode is None else str(exec_mode),
    )
    stack = ExitStack()
    try:
        stack.enter_context(
            dispatch_env_for_kernel_source(str(inputs["kernel_source"]))
        )
        kernel = build_sglang_gemm_kernel(case)
    except BaseException:
        stack.close()
        raise
    return Prepared(
        calls={"kernel": kernel},
        sync=torch_sync,
        close=stack.close,
        graph=case.exec_mode == "cuda_graph",
    )
