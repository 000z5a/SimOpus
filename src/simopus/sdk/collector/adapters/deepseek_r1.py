"""DeepSeek-R1 and its MXFP4 build: dense MLA, measured as one attention module.

Both are collected on the prefill and decode paths. DeepSeek-R1 is also collected
extending a cached prefix; for the MXFP4 build the planner and the estimator refuse a
cached prefix. The shared decisions are in :mod:`simopus.sdk.collector.adapters.mla_family`.
"""

from __future__ import annotations

from simopus.sdk.collector.adapters.mla_family import MlaExtendModules, MlaModules


class DeepSeekR1(MlaExtendModules):
    """DeepSeek-R1 (FP8 weights)."""

    name = "deepseek-r1"
    model = "deepseek-ai/DeepSeek-R1"


class DeepSeekR1Mxfp4(MlaModules):
    """DeepSeek-R1-0528 quantized to MXFP4 by AMD Quark."""

    name = "deepseek-r1-0528-mxfp4"
    model = "amd/DeepSeek-R1-0528-MXFP4"


ADAPTERS = (DeepSeekR1, DeepSeekR1Mxfp4)
