"""Structural family inventory, independent of performance execution."""

from __future__ import annotations
from collections.abc import Mapping
from typing import Any
from simopus.sdk.estimator.resources.contracts import ResourceTopology
from simopus.sdk.estimator.resources.layouts.common import (
    _Inventory,
    _integer,
    _boolean,
    _divide,
    _unsupported,
    _cache_allocations,
    _runtime_allocations,
    _scale_workspace,
)


def _dense(
    config: Mapping[str, Any],
    architecture: str,
    topology: ResourceTopology,
    dtype: str,
    page_size: int,
    shared_tp: int | None,
    options=None,
):
    if architecture not in {"LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM"}:
        raise _unsupported(
            "dense architecture-specific tensor rules are not implemented",
            architecture=architecture,
        )
    if shared_tp is not None:
        raise _unsupported(
            "shared expert placement is not applicable to a dense backbone"
        )
    inv = _Inventory(config, topology)
    heads = _integer(config, "num_attention_heads")
    kv_heads = _integer(config, "num_key_value_heads", default=heads)
    if heads < kv_heads or heads % kv_heads:
        raise _unsupported("GQA query heads must be a multiple of KV heads")
    default_head_dim = config.get("attention_head_dim")
    if "head_dim" not in config and default_head_dim is None:
        default_head_dim = _divide(inv.hidden, heads, "hidden_size without head_dim")
    head_dim = _integer(
        config,
        "head_dim",
        default=default_head_dim,
    )
    v_dim = _integer(config, "v_head_dim", default=head_dim)
    local_q = _divide(heads, topology.tp_size, "num_attention_heads")
    if kv_heads >= topology.tp_size:
        local_kv = _divide(kv_heads, topology.tp_size, "num_key_value_heads")
    else:
        _divide(topology.tp_size, kv_heads, "KV head replication")
        local_kv = 1
    intermediate = _integer(config, "intermediate_size")
    qkv_bias = (
        True
        if architecture == "Qwen2ForCausalLM"
        else _boolean(config, "attention_bias")
    )
    o_bias = False if architecture == "Qwen2ForCausalLM" else qkv_bias
    mlp_bias = _boolean(config, "mlp_bias")
    inv.ends()
    for layer in range(inv.layers):
        stage = inv.stage(layer)
        prefix = f"model.layers.{layer}"
        inv.norms(prefix, stage)
        for name, global_width, local_width in (
            ("q_proj", heads * head_dim, local_q * head_dim),
            ("k_proj", kv_heads * head_dim, local_kv * head_dim),
            ("v_proj", kv_heads * v_dim, local_kv * v_dim),
        ):
            inv.add(
                f"{prefix}.self_attn.{name}.weight",
                "linear_weight",
                (global_width, inv.hidden),
                stage,
                local_shape=(local_width, inv.hidden),
                storage=inv.storage_for(f"{prefix}.self_attn.{name}"),
            )
            if qkv_bias:
                inv.add(
                    f"{prefix}.self_attn.{name}.bias",
                    "bias",
                    (global_width,),
                    stage,
                    local_shape=(local_width,),
                )
        inv.linear(
            f"{prefix}.self_attn.o_proj", (inv.hidden, heads * v_dim), stage, axis=1
        )
        if o_bias:
            inv.add(f"{prefix}.self_attn.o_proj.bias", "bias", (inv.hidden,), stage)
        if architecture == "Qwen3ForCausalLM":
            for name in ("q_norm", "k_norm"):
                inv.add(
                    f"{prefix}.self_attn.{name}.weight",
                    "normalization",
                    (head_dim,),
                    stage,
                )
        inv.ffn(f"{prefix}.mlp", intermediate, stage)
        if mlp_bias:
            for name in ("gate_proj", "up_proj"):
                inv.add(
                    f"{prefix}.mlp.{name}.bias",
                    "bias",
                    (intermediate,),
                    stage,
                    local_shape=(_divide(intermediate, topology.tp_size, name),),
                )
            inv.add(f"{prefix}.mlp.down_proj.bias", "bias", (inv.hidden,), stage)
    # Three hidden-state buffers plus the largest attention/FFN phase. This is
    # an analytical live-buffer heuristic, not a backend allocation trace.
    local_inter = _divide(intermediate, topology.tp_size, "intermediate_size")
    attention_cells = (
        3 * inv.hidden
        + local_q * head_dim
        + local_kv * (head_dim + v_dim)
        + local_q * v_dim
    )
    peak_cells = max(attention_cells, 3 * inv.hidden + 3 * local_inter)
    scale_bytes = max(
        _scale_workspace(
            inv.linear_storage,
            (inv.hidden, inv.hidden, inv.hidden, local_q * v_dim),
        ),
        _scale_workspace(inv.linear_storage, (inv.hidden, inv.hidden, local_inter)),
    )
    return (
        tuple(inv.tensors),
        _cache_allocations(
            inv,
            layout="dense_gqa_paged",
            cells_per_layer=local_kv * (head_dim + v_dim),
            dtype=dtype,
            page_size=page_size,
        ),
        _runtime_allocations(
            inv, [peak_cells] * topology.pp_size, [scale_bytes] * topology.pp_size
        ),
    )
