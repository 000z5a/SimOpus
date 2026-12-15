"""Apply fixed PD serving parameters without changing forward costs or capacity."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from typing import Any

from simopus.sdk.estimator.disagg.kv_transfer import estimate_disagg_kv_transfer
from simopus.sdk.estimator.disagg.runtime_config import DisaggRuntimeConfig
from simopus.sdk.estimator.models.umd.umd_static import UMDStaticModel
from simopus.sdk.estimator.operations.execution import execution_mode_scope
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.perfdb.pd_ttft import PDTTFTFit


def mean_completion_times(
    runtime: DisaggRuntimeConfig,
    batch_cost: Callable[[int], tuple[float, float]],
) -> tuple[float, float, list[dict[str, int]]]:
    """Mean serial prefill/KV completion times for an evenly distributed burst.

    Each worker fills batches within the token budget, then processes a tail.
    A request completing in a later batch includes the preceding batch times.
    This is an approximation of serving behavior, not a scheduler trace.
    """
    concurrency = runtime.decode_batch_size * runtime.decode_num_workers
    workers = runtime.prefill_num_workers
    capacity = max(1, runtime.chunked_prefill_size // runtime.isl)
    base, extra = divmod(concurrency, workers)
    populations = ((base + 1, extra), (base, workers - extra))
    total_prefill = total_kv = 0.0
    allocation = []
    for requests, count in populations:
        if requests == 0 or count == 0:
            continue
        full, tail = divmod(requests, capacity)
        prefill = kv = 0.0
        if full:
            prefill, kv = batch_cost(capacity)
        # Sum the completion time of every request, without per-request loops.
        weight = capacity * full * (full + 1) / 2
        p_sum, k_sum = weight * prefill, weight * kv
        if tail:
            tail_p, tail_k = batch_cost(tail)
            p_sum += tail * (full * prefill + tail_p)
            k_sum += tail * (full * kv + tail_k)
        total_prefill += count * p_sum
        total_kv += count * k_sum
        allocation.append(
            {
                "requests_per_worker": requests,
                "workers": count,
                "full_batches": full,
                "tail_batch_size": tail,
            }
        )
    return total_prefill / concurrency, total_kv / concurrency, allocation


def estimate_fitted_pd_ttft(
    model: UMDStaticModel,
    database: PerfDB,
    runtime: DisaggRuntimeConfig,
    fit: PDTTFTFit,
) -> tuple[float, dict[str, Any]]:
    """Evaluate stored constants; coefficient estimation is outside this API."""
    costs: dict[int, dict[str, Any]] = {}

    def batch_cost(batch: int) -> tuple[float, float]:
        if batch not in costs:
            with execution_mode_scope(
                phase="prefill",
                strict=not runtime._legacy_execution and runtime.exec_mode is None,
            ):
                result = model.estimate_prefill_result(
                    batch_size=batch,
                    isl=runtime.isl,
                    tp_size=runtime.prefill_tp_size,
                    pp_size=runtime.prefill_pp_size,
                    moe_tp_size=runtime.resolved_prefill_moe_tp_size(),
                    moe_ep_size=runtime.prefill_moe_ep_size,
                    attention_dp_size=runtime.prefill_attention_dp_size,
                    exec_mode=runtime.resolved_prefill_exec_mode,
                    attn_dtype=runtime.attn_dtype,
                    kv_cache_dtype=runtime.kv_cache_dtype,
                    moe_distribution=runtime.moe_distribution,
                )
            kv, _ = estimate_disagg_kv_transfer(
                model,
                runtime=replace(runtime, prefill_batch_size=batch),
                database=database,
            )
            queries = [query for node in result.nodes for query in node.queries]
            approximations = {}
            for query in queries:
                if query.resolution == "exact" and not query.substitutions:
                    continue
                detail = {
                    "component": query.component,
                    "requested_key": dict(query.requested_key),
                    "resolved_key": dict(query.resolved_key),
                    "resolution": query.resolution,
                    "axes": [axis.to_dict() for axis in query.axes],
                    "substitutions": [item.to_dict() for item in query.substitutions],
                }
                approximations[json.dumps(detail, sort_keys=True)] = detail
            costs[batch] = {
                "batch_size": batch,
                "prefill_ms": result.latency_ms * runtime.prefill_latency_factor,
                "kv_ms": kv,
                "source": result.source,
                "resolutions": sorted({query.resolution for query in queries}),
                "approximations": [
                    approximations[key] for key in sorted(approximations)
                ],
            }
        cost = costs[batch]
        return cost["prefill_ms"], cost["kv_ms"]

    mean_prefill, mean_kv, allocation = mean_completion_times(runtime, batch_cost)
    ttft = (
        mean_kv + fit.offset_ms + fit.scale_ms * (mean_prefill / 100.0) ** fit.exponent
    )
    return ttft, {
        "source": "empirical",
        "formula": "mean_kv_ms + offset_ms + scale_ms * (mean_prefill_ms / 100) ** exponent",
        "parameters": asdict(fit),
        "mean_prefill_ms": mean_prefill,
        "mean_kv_ms": mean_kv,
        "concurrency": runtime.decode_batch_size * runtime.decode_num_workers,
        "token_budget": runtime.chunked_prefill_size,
        "batch_capacity": max(1, runtime.chunked_prefill_size // runtime.isl),
        "worker_allocation": allocation,
        "batch_costs": [costs[key] for key in sorted(costs)],
        "assumption": "Evenly distributed burst; serial prefill and KV batches. Full-prompt costs are used when ISL exceeds the token budget.",
    }
