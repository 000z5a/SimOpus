"""Canonical serving runtime defaults shared by collection and prediction."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

DEFAULT_EXEC_MODE = "cuda_graph"
DEFAULT_PREFILL_EXEC_MODE = "eager"
DEFAULT_DECODE_EXEC_MODE = "cuda_graph"
DEFAULT_ATTN_DTYPE = "bfloat16"
DEFAULT_KV_CACHE_DTYPE = "fp8"
DEFAULT_DEEPSEEK_KV_CACHE_DTYPE = "bfloat16"
DEFAULT_DECODE_MOE_DISTRIBUTION = "auto"

SERVING_RUNTIME_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        "exec_mode": DEFAULT_EXEC_MODE,
        "attn_dtype": DEFAULT_ATTN_DTYPE,
        "kv_cache_dtype": DEFAULT_KV_CACHE_DTYPE,
    }
)

DEEPSEEK_RUNTIME_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        **SERVING_RUNTIME_DEFAULTS,
        "kv_cache_dtype": DEFAULT_DEEPSEEK_KV_CACHE_DTYPE,
        "moe_distribution": DEFAULT_DECODE_MOE_DISTRIBUTION,
        "use_ragged_mla": False,
        "use_prefix_extend_calibration": False,
        "ragged_forward_mode": "EXTEND",
        "ragged_request_shape_json": "{}",
        "prefix_total_tokens": 0,
        "max_extend_len": 0,
        "max_prefix_len": 0,
        "execution_profile_json": "",
        # Legacy decode and families that share the DeepSeek MLA node factory
        # keep permissive component lookup.  Realization-aware whole-forward
        # prediction opts into exact kernel matching at its call boundary.
        "strict_exec_mode": False,
    }
)

# The Qwen3.5 gate data (mi355x sglang 0.5.12) was measured with eager + bf16 KV;
# switch to SERVING_RUNTIME_DEFAULTS once cuda_graph + fp8 rows land in the PerfDB.
QWEN35_RUNTIME_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        **SERVING_RUNTIME_DEFAULTS,
        "exec_mode": "eager",
        "kv_cache_dtype": DEFAULT_DEEPSEEK_KV_CACHE_DTYPE,
    }
)
