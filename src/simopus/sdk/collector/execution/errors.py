"""Silicon collection errors."""


class UnsupportedSiliconCase(Exception):
    """Benchmark case is not runnable on the current ROCm / PyTorch stack."""
