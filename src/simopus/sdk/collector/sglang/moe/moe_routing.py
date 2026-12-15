# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by SimOpus to prepare a single rank-local input for the fused MoE bench.

"""Route benchmark tokens before timing the native fused MoE layer."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from sglang.srt.layers.moe.topk import StandardTopKOutput


def _scores(slots: torch.Tensor, experts: int) -> torch.Tensor:
    """Count votes directly in the token-by-expert table, including repeated slots."""
    votes = torch.zeros((len(slots), experts), device=slots.device, dtype=torch.int32)
    votes.scatter_add_(1, slots, torch.ones_like(slots, dtype=votes.dtype))
    return votes.bfloat16().softmax(dim=1)


def balanced_logits(
    num_tokens: int, num_experts: int, num_experts_per_tok: int
) -> torch.Tensor:
    """Stagger each token's first expert across one stride of the expert ring."""
    stride = math.ceil(num_experts / num_experts_per_tok)
    starts = torch.arange(num_tokens)
    if num_tokens < stride:
        starts = starts * stride // num_tokens
    offsets = torch.arange(num_experts_per_tok) * stride
    return _scores((starts[:, None] + offsets) % num_experts, num_experts)


def _rebalance(counts: np.ndarray, target: int, tokens: int) -> None:
    """Share the correction across ranks, breaking ties by local expert index."""
    delta = target - int(counts.sum())
    while delta:
        # In each round, change at most one expert per rank. Full or empty
        # ranks drop out, so the last round can be shorter than the EP size.
        if delta > 0:
            ranks = np.flatnonzero(counts.min(axis=1) < tokens)[:delta]
            counts[ranks, counts[ranks].argmin(axis=1)] += 1
            delta -= len(ranks)
        else:
            ranks = np.flatnonzero(counts.max(axis=1) > 0)[:-delta]
            counts[ranks, counts[ranks].argmax(axis=1)] -= 1
            delta += len(ranks)


def _power_law_slots(
    tokens: int, experts: int, top_k: int, ranks: int, alpha: float
) -> torch.Tensor:
    """Assign distinct experts to each token and put the busiest partition first."""
    if tokens < 1 or not 1 <= top_k <= experts:
        raise ValueError("Invalid token count or top-k for MoE routing")

    budget = tokens * top_k
    low, high = (1.0, tokens * 0.8) if budget > experts else (0.01, 2.0)
    # The inverse CDF at exponent one is uniform in log space.
    samples = torch.rand(experts)
    power = 1.0 - alpha
    if power:
        start = low**power
        mass = (samples * (high**power - start) + start).pow(1.0 / power)
    else:
        mass = (samples * math.log(high / low)).exp() * low
    total = mass.sum()
    if not torch.isfinite(total) or total <= 0:
        raise ValueError("Invalid power-law weights for MoE routing")

    quotas = (mass / total * budget).round().long().cpu().numpy().reshape(ranks, -1)
    # Redistribute capped demand before correcting for rounding. Restart at
    # rank zero for each pass to keep the rank loads reproducible.
    rounded = min(int(quotas.sum()), tokens * experts)
    np.minimum(quotas, tokens, out=quotas)
    _rebalance(quotas, rounded, tokens)
    _rebalance(quotas, budget, tokens)
    busiest = quotas.sum(axis=1).argmax()
    if busiest:
        quotas[[0, busiest]] = quotas[[busiest, 0]]

    # Consecutive slots cycle through all tokens. Each expert owns at most
    # one cycle, so no token can receive the same expert twice.
    demand = quotas.ravel()
    order = np.argsort(-demand)
    schedule = np.repeat(order, demand[order])
    return torch.from_numpy(schedule).long().view(top_k, tokens).t()


def power_law_logits(
    num_tokens: int, num_experts: int, num_experts_per_tok: int, alpha: float
) -> torch.Tensor:
    """Supply the unsharded router with scores for the sampled experts."""
    slots = _power_law_slots(num_tokens, num_experts, num_experts_per_tok, 1, alpha)
    return _scores(slots, num_experts)


def rank0_topk(
    num_tokens: int,
    num_experts: int,
    num_experts_per_tok: int,
    moe_ep_size: int,
    power_law_alpha: float | None,
    device: torch.device,
) -> StandardTopKOutput:
    """Keep rank-zero tokens and global weights. A missing exponent selects balanced routing."""
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    if moe_ep_size < 1 or num_experts % moe_ep_size:
        raise ValueError("The expert count must divide evenly across EP ranks")
    width = num_experts // moe_ep_size
    if power_law_alpha is None:
        # Resolve ties on the device where the native router would run.
        scores = balanced_logits(num_tokens, num_experts, num_experts_per_tok)
        weights, ids = scores.to(device, torch.float32).topk(num_experts_per_tok)
    else:
        ids = _power_law_slots(
            num_tokens, num_experts, num_experts_per_tok, moe_ep_size, power_law_alpha
        )
        # Every row has exactly top_k unit votes. One row determines the
        # selected weight without materializing the global scores for EP.
        weight = _scores(ids[:1], num_experts).amax()
        weights = weight.expand_as(ids)

    local = ids < width
    keep = local.any(dim=1)
    # Remote slots have zero weight and a safe index for native AITER kernels.
    local_ids = ids.masked_fill(~local, 0)[keep].to(device, torch.int32)
    local_weights = weights.masked_fill(~local, 0)[keep].to(device, torch.float32)
    return StandardTopKOutput(
        topk_weights=local_weights.contiguous(),
        topk_ids=local_ids.contiguous(),
        router_logits=local_weights.new_empty((len(local_ids), 0)),
    )
