"""Operator-library and framework versions of a software stack."""

from __future__ import annotations

from typing import Any

from packaging.version import InvalidVersion, Version


REQUIRED_OPERATOR_LIB_FIELDS = (
    "rocm",
    "hipblaslt",
    "rccl",
    "aiter",
    "composable_kernel",
)


OPERATOR_LIBRARIES = (*REQUIRED_OPERATOR_LIB_FIELDS, "amd_driver", "pytorch")


def framework_release_version(version: str) -> str:
    """Return the release of an exact framework build version.

    Example:
        ``framework_release_version("0.5.17.dev20260821+gdad6fd0f04")`` -> ``"0.5.17"``

    Raises:
        ValueError: ``version`` is not a PEP 440 version.
    """
    try:
        release = Version(version.split("+", 1)[0].strip()).release
    except InvalidVersion as exc:
        raise ValueError(f"Invalid framework version {version!r}") from exc
    if len(release) < 3:
        release = (*release, *(0 for _ in range(3 - len(release))))
    return ".".join(str(part) for part in release[:3])


def missing_operator_lib_fields(operator_libs: dict[str, Any]) -> tuple[str, ...]:
    """
    Return the reproducibility-relevant operator versions absent from ``operator_libs``.

    Args:
        operator_libs: The ``operator_libs`` of a stack description.

    Returns:
        Missing field names in :data:`REQUIRED_OPERATOR_LIB_FIELDS` order; ``()`` when complete.

    Example:
        Input: ``{"gpu_sku": "mi350x"}``
        Output: ``("rocm", "hipblaslt", "rccl", "aiter", "composable_kernel")``
    """
    return tuple(
        field
        for field in REQUIRED_OPERATOR_LIB_FIELDS
        if not str(operator_libs.get(field, "") or "").strip()
    )
