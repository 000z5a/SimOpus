"""ROCm device detection and synchronization helpers."""

from __future__ import annotations

from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase


def require_rocm() -> None:
    """Raise ``RuntimeError`` when ROCm execution is not possible."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Silicon collection requires PyTorch with ROCm. "
            "Install torch for your ROCm version."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA/HIP device visible to PyTorch.")
    if getattr(torch.version, "hip", None) is None:
        raise RuntimeError(
            "PyTorch is not a ROCm build (torch.version.hip is unset). "
            "Use an AMD ROCm PyTorch wheel on the collection host."
        )


def require_gpu_count(tp_size: int) -> None:
    """Ensure the host exposes enough GPUs for a rank group."""
    require_rocm()
    import torch

    visible = torch.cuda.device_count()
    if visible < tp_size:
        raise UnsupportedSiliconCase(
            f"the rank group needs {tp_size} GPUs but host reports {visible}"
        )


def torch_sync() -> None:
    """Flush pending GPU work before/after timed regions."""
    import torch

    torch.cuda.synchronize()
