"""Integer resource accounting under an explicit target-device budget."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction

from simopus.sdk.estimator.resources.contracts import (
    MemoryBudgetEstimate,
    MemoryBudgetPolicy,
    ModelResources,
    RankMemoryBudget,
    ResourceError,
    RuntimeMemoryBreakdown,
    TensorMemoryBreakdown,
)


def tensor_memory_by_rank(resources: ModelResources):
    """Count resident tensor storage once per alias on each declared rank."""
    ledgers = [[] for _ in range(resources.topology.num_ranks)]
    aliases = {}
    for tensor in resources.tensors:
        for placement in tensor.placements:
            key = (placement.rank_id, tensor.alias_group)
            alias_of = aliases.get(key) if tensor.alias_group is not None else None
            if alias_of is None:
                data_bytes, metadata_bytes = tensor.storage.byte_counts(
                    placement.local_shape
                )
                if tensor.alias_group is not None:
                    aliases[key] = tensor.name
            else:
                data_bytes, metadata_bytes = 0, 0
            ledgers[placement.rank_id].append(
                TensorMemoryBreakdown(
                    name=tensor.name,
                    role=tensor.role,
                    local_shape=placement.local_shape,
                    data_bytes=data_bytes,
                    metadata_bytes=metadata_bytes,
                    alias_of=alias_of,
                )
            )

    return tuple(tuple(ledger) for ledger in ledgers)


def estimate_memory_budget(
    resources: ModelResources,
    *,
    device_capacity_bytes: int | Sequence[int],
    policy: MemoryBudgetPolicy,
) -> MemoryBudgetEstimate:
    """Estimate page-aligned capacity, not physical runtime OOM feasibility."""
    if not isinstance(resources, ModelResources) or not isinstance(
        policy, MemoryBudgetPolicy
    ):
        raise ResourceError(
            "invalid_resource_contract",
            "resources and policy must be resource contracts",
        )
    if type(device_capacity_bytes) is int:
        capacities = (device_capacity_bytes,) * resources.topology.num_ranks
    elif isinstance(device_capacity_bytes, Sequence) and not isinstance(
        device_capacity_bytes, (str, bytes)
    ):
        capacities = tuple(device_capacity_bytes)
    else:
        raise ResourceError(
            "invalid_resource_contract",
            "device_capacity_bytes must be an integer or complete sequence",
        )
    if len(capacities) != resources.topology.num_ranks or any(
        type(capacity) is not int or capacity <= 0 for capacity in capacities
    ):
        raise ResourceError(
            "invalid_resource_contract",
            "capacities must contain one positive integer per rank",
        )

    if policy.runtime is not None and not resources.runtime_allocations:
        raise ResourceError(
            "unsupported_runtime_memory",
            "automatic budgets require declared runtime allocations",
        )

    ledgers = tensor_memory_by_rank(resources)

    # Decimal intent avoids float multiplication rounding at byte boundaries.
    fraction = Fraction(str(policy.mem_fraction_static))
    ranks = []
    for rank_id, capacity in enumerate(capacities):
        tensors = tuple(ledgers[rank_id])
        data_bytes = sum(tensor.data_bytes for tensor in tensors)
        metadata_bytes = sum(tensor.metadata_bytes for tensor in tensors)
        caches = tuple(
            cache for cache in resources.cache_allocations if cache.rank_id == rank_id
        )
        fixed_bytes = sum(cache.fixed_bytes for cache in caches)
        runtime_memory = None
        reserve = policy.runtime_reserve_bytes
        auxiliary_per_token = 0
        if policy.runtime is not None:
            settings = policy.runtime
            auxiliary_per_token = settings.cache_auxiliary_bytes_per_token
            allocation = resources.runtime_allocations[rank_id]
            element_bytes = 4 if settings.activation_dtype == "float32" else 2
            forward_bytes = settings.max_num_tokens * (
                allocation.activation_elements_per_token * element_bytes
                + allocation.workspace_bytes_per_token
            )
            # Logits follow the decoder, so use their peak rather than charging
            # simultaneous FFN scratch. Gathered logits are conservatively FP32.
            logits_bytes = (
                (settings.max_logit_tokens or settings.max_num_tokens)
                * allocation.logits_elements_per_token
                * 4
            )
            runtime_memory = RuntimeMemoryBreakdown(
                activation_workspace_bytes=max(forward_bytes, logits_bytes)
                + settings.max_num_tokens
                * allocation.persistent_elements_per_token
                * element_bytes,
                communication_bytes=settings.communication_overhead_bytes
                if resources.topology.num_ranks > 1
                else 0,
                framework_bytes=settings.framework_overhead_bytes,
                extra_bytes=settings.extra_overhead_bytes,
                formula_id="decoder_runtime_v2"
                if auxiliary_per_token
                else "decoder_runtime_v1",
            )
            reserve = runtime_memory.total_bytes
        assert reserve is not None  # MemoryBudgetPolicy validates the mode.
        static_bytes = capacity * fraction.numerator // fraction.denominator
        available = max(
            0,
            static_bytes - data_bytes - metadata_bytes - reserve - fixed_bytes,
        )
        # Every pool has complete blocks at this common logical-token boundary.
        alignment = math.lcm(*(cache.tokens_per_block for cache in caches))
        block_bytes = sum(
            cache.bytes_per_block * (alignment // cache.tokens_per_block)
            for cache in caches
        )
        # Capacity-dependent auxiliary allocations share the complete-pool
        # token boundary; solve their charge together with the KV payload.
        block_bytes += alignment * auxiliary_per_token
        if block_bytes:
            tokens = available // block_bytes * alignment
        else:
            # A hybrid PP stage can own recurrent state but no token KV pool.
            # It constrains feasibility through fixed charges, not KV tokens.
            tokens = (
                0
                if static_bytes < data_bytes + metadata_bytes + reserve + fixed_bytes
                else None
            )
        if auxiliary_per_token:
            assert tokens is not None and runtime_memory is not None
            runtime_memory = replace(
                runtime_memory, cache_auxiliary_bytes=tokens * auxiliary_per_token
            )
            reserve = runtime_memory.total_bytes
            available = max(
                0,
                static_bytes - data_bytes - metadata_bytes - reserve - fixed_bytes,
            )
        ranks.append(
            RankMemoryBudget(
                rank_id=rank_id,
                tp_rank=rank_id % resources.topology.tp_size,
                pp_rank=rank_id // resources.topology.tp_size,
                device_capacity_bytes=capacity,
                static_budget_bytes=static_bytes,
                resident_data_bytes=data_bytes,
                resident_metadata_bytes=metadata_bytes,
                runtime_reserve_bytes=reserve,
                fixed_cache_bytes=fixed_bytes,
                available_cache_bytes=available,
                max_cache_tokens=tokens,
                tensors=tensors,
                runtime_memory=runtime_memory,
            )
        )
    bounded = [
        rank.max_cache_tokens for rank in ranks if rank.max_cache_tokens is not None
    ]
    if not bounded:
        raise ResourceError(
            "unsupported_model_resources",
            "at least one token-growing cache pool is required",
        )
    max_tokens = min(bounded)
    return MemoryBudgetEstimate(
        policy=policy,
        ranks=tuple(ranks),
        max_cache_tokens=max_tokens,
        limiting_ranks=tuple(
            rank.rank_id for rank in ranks if rank.max_cache_tokens == max_tokens
        ),
        status="over_budget"
        if any(rank.budget_shortfall_bytes for rank in ranks)
        else "fits_declared_budget",
    )
