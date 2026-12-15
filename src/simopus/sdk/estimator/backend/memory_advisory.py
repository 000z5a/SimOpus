"""Join declared backend workloads to the independent resource-budget API.

Only a storage lower bound is checked: nominal HBM, no runtime reserve and
one-token pages. Missing pool/layout inputs are not inferred. Cost execution
and resource arithmetic retain their existing owners.
"""

from __future__ import annotations

import logging

from simopus.sdk.contracts.runtime.parallelism import resolve_sglang_moe_tp_size
from simopus.sdk.estimator.models.umd.description import bind_runtime_point
from simopus.sdk.estimator.models.umd.umd_static import UMDStaticModel
from simopus.sdk.estimator.resources.contracts import (
    MemoryBudgetPolicy,
    ResourceError,
    ResourceTopology,
)
from simopus.sdk.estimator.resources.estimate import estimate_memory_budget
from simopus.sdk.estimator.resources.models import build_model_resources

logger = logging.getLogger(__name__)


class MemoryAdvisory:
    """Reuse inventory budgets and emit bounded, non-blocking workload diagnostics."""

    def __init__(self):
        self._budgets = {}
        self._warnings = {}

    def _warn(self, key, message, *args):
        if key not in self._warnings:
            if len(self._warnings) >= 256:
                self._warnings.pop(next(iter(self._warnings)))
            self._warnings[key] = None
            logger.warning(message, *args)

    def check(self, model, runtime, *, tokens_per_request, pool="", batch_size=None):
        if not isinstance(model, UMDStaticModel):
            return
        label = pool or "static"
        name = model.desc.model
        config_path = model.model_config_path
        identity = (name, config_path, label)

        def unchecked(reason):
            self._warn(
                (*identity, reason),
                "Memory budget not checked for %s (%s): %s; continuing the cost "
                "estimate. Use the resource API with explicit layout/pool inputs "
                "for a deployment budget.",
                name,
                label,
                reason,
            )

        if config_path is None:
            unchecked("no bound model configuration")
            return
        capacity = model.database.system_spec.get("gpu", "hbm_capacity_bytes")
        if type(capacity) is not int or capacity <= 0:
            unchecked("hardware spec has no positive hbm_capacity_bytes")
            return
        prefix = pool + "_" if pool else ""
        tp = getattr(runtime, prefix + "tp_size")
        ep = getattr(runtime, prefix + "moe_ep_size")
        pp = getattr(runtime, prefix + "pp_size")
        dp = getattr(runtime, prefix + "attention_dp_size")
        moe_tp_size = getattr(runtime, prefix + "moe_tp_size")
        if (
            dp != 1
            or tp % ep
            or resolve_sglang_moe_tp_size(
                attention_tp=tp, ep_size=ep, moe_tp_override=moe_tp_size
            )
            != tp // ep
        ):
            unchecked("parallel layout has no exact resource-topology mapping")
            return
        batch = (
            getattr(runtime, prefix + "batch_size")
            if batch_size is None
            else batch_size
        )
        kv_dtype = runtime.kv_cache_dtype
        if kv_dtype is None:
            try:
                kv_dtype = bind_runtime_point(
                    model.desc,
                    {"tp": tp, "ep": ep, "moe_tp_size": moe_tp_size, "B": batch},
                )["kv_cache_dtype"]
            except ValueError as error:
                # Family binding can reject an unsupported realization before a
                # cache dtype is known. Leave cost validation with its owner.
                unchecked(f"runtime binding unavailable: {error}")
                return
        key = (name, config_path, capacity, tp, ep, pp, kv_dtype)
        if key not in self._budgets:
            try:
                resources = build_model_resources(
                    name,
                    path=config_path,
                    topology=ResourceTopology(tp_size=tp, ep_size=ep, pp_size=pp),
                    kv_cache_dtype=kv_dtype,
                )
                budget = estimate_memory_budget(
                    resources,
                    device_capacity_bytes=capacity,
                    policy=MemoryBudgetPolicy(
                        mem_fraction_static=1.0, runtime_reserve_bytes=0
                    ),
                )
            except ResourceError as error:
                budget = str(error)
            if len(self._budgets) >= 32:
                self._budgets.pop(next(iter(self._budgets)))
            self._budgets[key] = budget
        budget = self._budgets[key]
        if isinstance(budget, str):
            unchecked(budget)
            return
        # A declared shared prefix is stored once, rather than once per request.
        shared_prefix = getattr(runtime, "prefix_len", 0)
        required_tokens = shared_prefix + batch * (tokens_per_request - shared_prefix)
        if budget.status == "over_budget":
            rank = max(budget.ranks, key=lambda item: item.budget_shortfall_bytes)
            self._warn(
                (*key, label, "resident"),
                "Memory budget exceeded for %s (%s): rank %d needs at least %d "
                "bytes of resident/fixed storage; hardware HBM is %d bytes per "
                "device (TP=%d, EP=%d, PP=%d). Continuing the theoretical cost "
                "estimate; this configuration is not established as deployable. "
                "Runtime workspace, draft/MTP and repacking are excluded.",
                name,
                label,
                rank.rank_id,
                rank.resident_bytes + rank.fixed_cache_bytes,
                capacity,
                tp,
                ep,
                pp,
            )
        elif required_tokens > budget.max_cache_tokens:
            self._warn(
                (*key, label, required_tokens),
                "Memory budget exceeded for %s (%s): declared batch/seq_len "
                "requires %d logical KV tokens, but at most %d fit after "
                "resident/fixed storage (limiting ranks=%s, HBM=%d bytes/device). "
                "Continuing the theoretical cost estimate. This lower-bound "
                "check excludes runtime workspace, draft/MTP and repacking.",
                name,
                label,
                required_tokens,
                budget.max_cache_tokens,
                budget.limiting_ranks,
                capacity,
            )
