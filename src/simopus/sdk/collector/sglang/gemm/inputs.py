"""Synthetic block-FP8 inputs with bounded, unmeasured preparation storage."""

FP8_BLOCK_SIZE = 128
FP8_WEIGHT_TEMP_BYTES = 16 * 1024**2


def fp8_block_shape_supported(
    *, n: int, k: int, block_size: int = FP8_BLOCK_SIZE
) -> bool:
    """The native block kernel requires complete 128 by 128 weight blocks."""
    return (
        n >= block_size
        and k >= block_size
        and n % block_size == 0
        and k % block_size == 0
    )


def fp8_weight_chunk_rows(n: int, k: int) -> int:
    """Rows fitting the FP32 temporary budget, or one row when it exceeds it."""
    return min(n, max(1, FP8_WEIGHT_TEMP_BYTES // (4 * k)))


def synthetic_fp8_block_checkpoint_tensors(n, k, device):
    """Prepare the same shapes/dtypes and uniform distribution without full FP32 copies.

    Only input preparation is chunked. The measured GEMM remains one unchanged
    full-shape call on a contiguous FP8 weight and its original scale layout.
    RNG draw order can differ from the old whole-matrix initializer.
    """
    import torch

    info = torch.finfo(torch.float8_e4m3fn)
    weight = torch.empty((n, k), device=device, dtype=torch.float8_e4m3fn)
    rows = fp8_weight_chunk_rows(n, k)
    for start in range(0, n, rows):
        temporary = torch.rand(
            (min(rows, n - start), k), device=device, dtype=torch.float32
        )
        temporary.sub_(0.5).mul_(2).mul_(info.max).clamp_(min=info.min, max=info.max)
        weight[start : start + rows].copy_(temporary)
        del temporary
    scales = (
        torch.rand(
            (
                (n + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE,
                (k + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE,
            ),
            device=device,
            dtype=torch.float32,
        )
        .abs_()
        .add_(1e-3)
    )
    return weight, scales
