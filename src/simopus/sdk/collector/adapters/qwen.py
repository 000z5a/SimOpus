"""Qwen models: every operation they need is supplied by the generic CollectionAdapter."""

from __future__ import annotations

from simopus.sdk.collector.adapters.base import CollectionAdapter


class Qwen3_32B_FP8(CollectionAdapter):
    """Qwen3-32B-FP8: dense attention, GEMM and MLP blocks only."""

    name = "qwen3-32b-fp8"
    model = "Qwen/Qwen3-32B-FP8"


class Qwen35_397B_A17B(CollectionAdapter):
    """Qwen3.5-397B-A17B: dense attention, GEMM and fused MoE only."""

    name = "qwen3.5-397b-a17b"
    model = "Qwen/Qwen3.5-397B-A17B"


class Qwen38_2_4T_A95B_Mxfp4(CollectionAdapter):
    """Qwen3.8-2.4T-A95B, routed experts in MXFP4 by AMD Quark.

    Dense attention, GEMM and fused MoE only.
    """

    name = "qwen3.8-2.4t-a95b-quark-mxfp4"
    model = "amd/Qwen3.8-2.4T-A95B-Quark-MXFP4"


ADAPTERS = (Qwen3_32B_FP8, Qwen35_397B_A17B, Qwen38_2_4T_A95B_Mxfp4)
