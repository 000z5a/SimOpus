"""DeepSeek-V3.2, GLM-5.2 and GLM-5.3: DSA sparse attention, measured as one module.

The shared decisions are in :mod:`simopus.sdk.collector.adapters.mla_family`
(:class:`~simopus.sdk.collector.adapters.mla_family.DsaModules`). GLM additionally needs a
cache kernel for its 256-wide value heads and, on SM 10.0 devices, the sparse path forced
for short prefills.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from simopus.sdk.collector.adapters.base import Collection
from simopus.sdk.collector.adapters.mla_family import DsaModules, compute_capability

# SGLang sends a prefill whose KV length is at most this threshold to dense attention.
DENSE_PREFILL_THRESHOLD = "SGLANG_NSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD"


class DeepSeekV32(DsaModules):
    """DeepSeek-V3.2."""

    name = "deepseek-v3.2"
    model = "deepseek-ai/DeepSeek-V3.2"


class _GlmModules(DsaModules):
    """What the GLM-5.2 and GLM-5.3 builds share."""

    def before_load(self, collection: Collection, inputs: Mapping[str, Any]) -> None:
        """Install the cache kernel GLM's head width needs; keep short prefills sparse.

        SGLang applies the threshold itself for the GLM architecture, but the runner
        loads the model under the ``deepseek_v3`` name, so it is applied here. Without it
        an SM 10.0 device sends short prefills to a dense kernel that rejects GLM's
        256-wide value heads.
        """
        from simopus.sdk.collector.sglang.attention.triton_mla_compat import (
            install_glm_triton_cache_compat,
        )

        install_glm_triton_cache_compat()
        if compute_capability() >= 100:
            os.environ.setdefault(DENSE_PREFILL_THRESHOLD, "0")
        super().before_load(collection, inputs)


class Glm52(_GlmModules):
    """GLM-5.2."""

    name = "glm-5.2"
    model = "zai-org/GLM-5.2"


class Glm52Mxfp4(_GlmModules):
    """GLM-5.2 quantized to MXFP4 by AMD Quark."""

    name = "glm-5.2-mxfp4"
    model = "amd/GLM-5.2-MXFP4"


class Glm53(_GlmModules):
    """GLM-5.3 (block FP8 weights)."""

    name = "glm-5.3"
    model = "zai-org/GLM-5.3"


ADAPTERS = (DeepSeekV32, Glm52, Glm52Mxfp4, Glm53)
