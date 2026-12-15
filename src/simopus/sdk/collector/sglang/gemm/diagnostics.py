"""Explicit FP8 GEMM diagnostics; optional GPU imports occur only on invocation."""

from __future__ import annotations

import traceback


def _header(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def _run_step(name: str, fn) -> bool:
    print(f"\n--- {name} ---")
    try:
        fn()
        print(f"OK: {name}")
        return True
    except Exception as exc:
        print(f"FAIL: {name}: {exc}")
        traceback.print_exc()
        return False


def diagnose_fp8_block_gemm(*, m: int = 1, n: int = 512, k: int = 512) -> int:
    _header("0. Environment")
    import os
    import torch

    print(f"torch={torch.__version__} hip={getattr(torch.version, 'hip', None)}")
    print(
        f"cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}"
    )
    for key in (
        "CUDA_VISIBLE_DEVICES",
        "SGLANG_USE_AITER",
        "RANK",
        "LOCAL_RANK",
    ):
        print(f"{key}={os.environ.get(key)!r}")

    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        print(f"current_device=cuda:{idx} name={torch.cuda.get_device_name(idx)}")

    from simopus.sdk.collector.sglang.shapes import GemmCase
    from simopus.sdk.collector.sglang.gemm.fp8_block_kernel_bench import (
        shape_uses_aiter_bpreshuffle_gemm,
    )

    case = GemmCase(m=m, n=n, k=k, quant="fp8_block")

    _header("1. Routing (no kernel)")
    print(
        f"shape_uses_aiter_bpreshuffle_gemm={shape_uses_aiter_bpreshuffle_gemm(n=n, k=k)}"
    )

    _header("2. Direct aiter")
    from simopus.sdk.collector.execution.device import torch_sync
    from simopus.sdk.collector.sglang.gemm.fp8_block_kernel_bench import (
        build_fp8_block_direct_kernel,
    )

    def direct_once() -> None:
        build_fp8_block_direct_kernel(case)()
        torch_sync()

    direct_ok = _run_step("direct aiter single launch", direct_once)

    _header("3. Collector build_sglang_gemm_kernel")
    from simopus.sdk.collector.sglang.gemm.gemm_kernels import build_sglang_gemm_kernel

    def collector_once() -> None:
        build_sglang_gemm_kernel(case)()
        torch_sync()

    collector_ok = _run_step("collector gemm kernel", collector_once)

    _header("4. Alternate shape (DeepSeek-like)")
    if (n, k) != (7168, 1536):
        alt = GemmCase(m=1, n=7168, k=1536, quant="fp8_block")

        def alt_direct() -> None:
            build_fp8_block_direct_kernel(alt)()
            torch_sync()

        def alt_collector() -> None:
            build_sglang_gemm_kernel(alt)()
            torch_sync()

        _run_step("direct aiter n=7168 k=1536", alt_direct)
        _run_step("collector n=7168 k=1536", alt_collector)

    _header("Summary")
    print(f"direct ({m},{n},{k}): {'PASS' if direct_ok else 'FAIL'}")
    print(f"collector ({m},{n},{k}): {'PASS' if collector_ok else 'FAIL'}")
    return 0 if direct_ok and collector_ok else 1
