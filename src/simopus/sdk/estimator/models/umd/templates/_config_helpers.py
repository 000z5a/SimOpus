"""Shared expert and layer geometry helpers for UMD family templates."""

from __future__ import annotations


from collections.abc import Mapping
from typing import Any


def routed_expert_count(cfg: Mapping[str, Any]) -> int:
    for key in ("n_routed_experts", "num_experts", "num_local_experts"):
        if key in cfg and cfg[key] is not None:
            return int(cfg[key])
    raise KeyError(
        "config missing routed expert count (n_routed_experts/num_experts/num_local_experts)"
    )


def experts_per_token(cfg: Mapping[str, Any]) -> int:
    for key in ("num_experts_per_tok", "num_experts_per_token"):
        if key in cfg and cfg[key] is not None:
            return int(cfg[key])
    raise KeyError(
        "config missing experts-per-token (num_experts_per_tok/num_experts_per_token)"
    )


def dense_layer_prefix(cfg: Mapping[str, Any], *, num_layers: int) -> int:
    if "first_k_dense_replace" in cfg:
        return int(cfg["first_k_dense_replace"])
    if "num_hash_layers" in cfg:
        return int(cfg["num_hash_layers"])
    freq = cfg.get("moe_layer_freq")
    if isinstance(freq, list):
        return sum(1 for flag in freq[:num_layers] if not flag)
    return 0
