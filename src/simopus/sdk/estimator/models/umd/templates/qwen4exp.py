"""Qwen4-Exp family (Qwen3.8-Flash-Next): the two halves of every decoder layer.

SGLang's ``Qwen4ExpForConditionalGeneration`` widens the residual into ``hc_count``
streams and reads and writes them with gated hyper-connections around both blocks of
a layer. A layer runs in two stages. The attention stage reads the streams (on the
layer that holds it, after adding the n-gram embedding) and runs the attention, whose
output leaves the stage as a partial tensor-parallel sum. The FFN stage completes that
sum and writes it into the streams, reads them for the MoE, runs the MoE, sums its
output over the MoE group and writes it. SGLang fuses the reductions, norms and stream
updates across these boundaries, so each stage is one measured operation, timed inside
the server (:mod:`simopus.sdk.collector.adapters.qwen38_flash_next`):

===========  ========================================================================
``gdn``      the attention stage of a Gated DeltaNet (``linear_attention``) layer
``gdn_ple``  that stage of a GDN layer that also adds the n-gram embedding (``ple``)
``qsa``      the attention stage of a full-attention layer with Qwen Sparse Attention
``moe``      the FFN stage of every layer: router, routed experts, gated shared expert
===========  ========================================================================

The embedding, the preparation of the n-gram ids, the final mix of the streams and the
logits lie outside the layers and are not described. Without expert parallelism SGLang
normalizes the streams an attention stage reads in the FFN stage before it; the attention
rows do not name the expert parallelism of the server they were measured in, so the stages
of one prediction are read from runs of its layout.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simopus.sdk.contracts.runtime.extend import bind_extend_runtime
from simopus.sdk.contracts.runtime.parallelism import resolve_sglang_parallel_layout
from simopus.sdk.estimator.models.model_config import (
    language_backbone_config,
    load_model_config,
)
from simopus.sdk.estimator.models.umd.description import (
    FamilySpec,
    OpGraph,
    OpNode,
    register_family,
)
from simopus.sdk.estimator.models.umd.templates._config_helpers import (
    experts_per_token,
    routed_expert_count,
)

_RUNTIME_VARS = (
    "B",
    "S",
    "G",
    "tp",
    "ep",
    "moe_tp_size",
    "exec_mode",
    "attn_dtype",
    "kv_cache_dtype",
    "moe_distribution",
)
# The server runs eagerly with the BF16 KV cache of the BF16 checkpoint.
RUNTIME_DEFAULTS: Mapping[str, Any] = {
    "exec_mode": "eager",
    "attn_dtype": "bfloat16",
    "kv_cache_dtype": "bfloat16",
}
# The routing the FFN stages are measured with: the server deals the routed slots of the
# tokens evenly over the experts (:mod:`simopus.sdk.collector.adapters.qwen38_flash_next`).
MOE_DISTRIBUTION = "balanced"
# The attention layer group of each layer type of the configuration.
_GROUP_OF_TYPE = {"linear_attention": "gdn", "full_attention": "qsa"}
LAYER_GROUPS = ("gdn", "gdn_ple", "qsa")


def layer_groups(text_config: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Return the decoder layers of every attention layer group, by group.

    A layer's group is its ``layer_types`` entry; a GDN layer that holds the n-gram
    embedding is in ``gdn_ple``. ``ple_layer_ids`` counts layers from 1, as SGLang reads it.

    Example:
        Qwen3.8-Flash-Next -> ``{"gdn": (0, 2, 4, 5, 6, 8, ...), "gdn_ple": (1,),
        "qsa": (3, 7, ..., 47)}``

    Raises:
        ValueError: a layer type the family does not describe, or the n-gram embedding
            on a full-attention layer.
    """
    num_layers = int(text_config["num_hidden_layers"])
    types = list(text_config["layer_types"])
    if len(types) != num_layers:
        raise ValueError(
            f"layer_types has {len(types)} entries for {num_layers} layers"
        )
    ple = {int(layer) - 1 for layer in text_config.get("ple_layer_ids") or ()}
    groups: dict[str, list[int]] = {name: [] for name in LAYER_GROUPS}
    for index, kind in enumerate(types):
        group = _GROUP_OF_TYPE.get(str(kind))
        if group is None:
            raise ValueError(f"layer {index} has the unknown layer type {kind!r}")
        if index in ple:
            if group != "gdn":
                raise ValueError(
                    f"layer {index}: the n-gram embedding is only described on a GDN layer"
                )
            group = "gdn_ple"
        groups[group].append(index)
    return {name: tuple(layers) for name, layers in groups.items()}


def build_qwen4exp_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extract the geometry of a BF16 Qwen4-Exp checkpoint.

    Raises:
        ValueError: the checkpoint is quantized; only its BF16 weights are described.
    """
    config = load_model_config(hf_id, path=path, config_dir=config_dir)
    if config.get("quantization_config") is not None:
        raise ValueError(
            f"{hf_id}: the QWEN4EXP family describes BF16 checkpoints; this one is "
            "quantized"
        )
    text = language_backbone_config(config)
    groups = layer_groups(text)
    return {
        "name": hf_id.split("/")[-1].lower(),
        "num_layers": int(text["num_hidden_layers"]),
        "hidden_size": int(text["hidden_size"]),
        "num_attention_heads": int(text["num_attention_heads"]),
        "num_key_value_heads": int(text["num_key_value_heads"]),
        "linear_num_key_heads": int(text["linear_num_key_heads"]),
        "linear_num_value_heads": int(text["linear_num_value_heads"]),
        "hc_count": int(text["hc_count"]),
        "num_experts": routed_expert_count(text),
        "num_experts_per_tok": experts_per_token(text),
        "moe_intermediate_size": int(text["moe_intermediate_size"]),
        "shared_expert_intermediate_size": int(text["shared_expert_intermediate_size"]),
        "quant": str(text["dtype"]),
        "layer_groups": {name: list(layers) for name, layers in groups.items()},
        **{f"num_{name}_layers": len(layers) for name, layers in groups.items()},
    }


def _attention_node(group: str, *, prefill: bool) -> OpNode:
    phase = "prefill" if prefill else "decode"
    shape: dict[str, Any] = {
        "model_path": "model_path",
        "batch_size": "B",
        "tp_size": "tp",
        "attn_dtype": "attn_dtype",
        "kv_cache_dtype": "kv_cache_dtype",
        "exec_mode": "exec_mode",
    }
    shape["extend_len" if prefill else "prefix_len"] = "S" if prefill else "G"
    return OpNode(group, f"qwen4exp_{group}_{phase}_module", shape, layer_group=group)


def _moe_node(*, prefill: bool) -> OpNode:
    phase = "prefill" if prefill else "decode"
    return OpNode(
        "moe",
        f"qwen4exp_moe_{phase}_module",
        {
            "model_path": "model_path",
            "num_tokens": ["mul", "B", "S"] if prefill else "B",
            "quant": "quant",
            "moe_tp_size": "moe_tp_size",
            "moe_ep_size": "ep",
            "exec_mode": "exec_mode",
        },
        layer_group="all",
    )


def _composition() -> list[Any]:
    return [
        "sum",
        *(["repeat", group, ["node", group]] for group in LAYER_GROUPS),
        ["repeat", "all", ["node", "moe"]],
    ]


def build_qwen4exp_op_graph(geometry: Mapping[str, Any]) -> OpGraph:
    """Both phases: the attention stage of each layer group and the FFN stage of every layer."""
    return OpGraph(
        prefill=(
            *(_attention_node(group, prefill=True) for group in LAYER_GROUPS),
            _moe_node(prefill=True),
        ),
        decode=(
            *(_attention_node(group, prefill=False) for group in LAYER_GROUPS),
            _moe_node(prefill=False),
        ),
        layer_repeat={
            "all": int(geometry["num_layers"]),
            **{group: int(geometry[f"num_{group}_layers"]) for group in LAYER_GROUPS},
        },
        prefill_composition=_composition(),
        decode_composition=_composition(),
    )


def bind_qwen4exp_runtime(
    geometry: Mapping[str, Any], point: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind a runtime point: the MoE layout follows from ``tp`` and ``ep``, the routing
    is the one the FFN stages are measured with.

    Raises:
        ValueError: a cached prefix before a prefill, whose stages are measured from an
            empty cache, or a ``moe_distribution`` other than ``auto`` and the measured
            one.
    """
    env = bind_extend_runtime({**RUNTIME_DEFAULTS, **geometry, **point})
    if int(env.get("P", 0)) != 0:
        raise ValueError("Qwen4-Exp prefill stages are described from an empty cache")
    distribution = point.get("moe_distribution", "auto")
    if distribution not in ("auto", MOE_DISTRIBUTION):
        raise ValueError(
            f"the FFN stages of Qwen4-Exp are measured with {MOE_DISTRIBUTION} "
            f"routing, not moe_distribution {distribution!r}"
        )
    env["moe_distribution"] = MOE_DISTRIBUTION
    env["tp"], env["ep"] = int(env.get("tp", 1)), int(env.get("ep", 1))
    env["moe_tp_size"] = resolve_sglang_parallel_layout(
        attention_tp=env["tp"],
        attention_dp_size=int(env.get("attention_dp_size", 1)),
        ep_size=env["ep"],
        moe_tp_override=point.get("moe_tp_size"),
    ).moe_tp_size
    return env


register_family(
    "QWEN4EXP",
    FamilySpec(
        runtime_vars=_RUNTIME_VARS,
        build_geometry=build_qwen4exp_geometry,
        build_op_graph=build_qwen4exp_op_graph,
        bind_runtime=bind_qwen4exp_runtime,
        runtime_defaults=RUNTIME_DEFAULTS,
    ),
)
