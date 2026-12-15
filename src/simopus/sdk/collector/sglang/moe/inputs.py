"""CPU-only definitions of local fused-MoE preparation.

The buffer size is shared with the allocation description; the cache identity is shared
by the FP8 and MXFP4 layer caches. Nothing here imports Torch.
"""

from __future__ import annotations

from typing import Any

FP8_WEIGHT_FILL_ELEMENTS = 8 * 1024 * 1024


def moe_layer_cache_key(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts_per_tok: int,
    block_shape: list[int],
    moe_tp_size: int,
    moe_ep_size: int,
) -> tuple[Any, ...]:
    """Stable cache identity for Kimi-scale fp8_block MoE layer reuse."""
    return (
        num_experts,
        hidden_size,
        intermediate_size,
        num_experts_per_tok,
        tuple(block_shape),
        moe_tp_size,
        moe_ep_size,
    )
