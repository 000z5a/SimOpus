"""Narrow, silicon-proven MLA kernel compatibility overrides."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from packaging.version import InvalidVersion, Version


def _release_line(value: str) -> tuple[int, int, int] | None:
    try:
        release = Version(value).release
    except InvalidVersion:
        return None
    if len(release) < 3:
        return None
    return release[:3]


def apply_mla_kernel_source_override(
    shape: Mapping[str, Any],
    *,
    op: str,
    gpu: str,
    sglang_version: str,
) -> dict[str, Any]:
    """Return a shape with an exact model/runtime kernel override when required.

    SGLang 0.5.16's AITER MLA prefill reduction rejects GLM's value head
    dimension of 256.  The Triton MLA path with TileLang DSA is supported on
    MI355X.  Keep the exception exact so later SGLang releases and other DSA
    models continue to follow platform dispatch.
    """
    result = dict(shape)
    if result.get("kernel_source"):
        return result
    if (
        op == "mla_prefill_module"
        and gpu == "mi355x"
        and _release_line(sglang_version) == (0, 5, 16)
        and result.get("architecture") == "GlmMoeDsaForCausalLM"
    ):
        result["kernel_source"] = "triton"
    return result
