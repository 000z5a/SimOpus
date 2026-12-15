"""GLM-5-Next family template (``GLM5NEXT``): KDA and DSA layers, MoE, hyper-connections.

``layer_types`` names the attention of every decoder layer: ``linear_attention`` is Kimi
Delta Attention (KDA), ``deepseek_sparse_attention`` the MLA module with its DSA indexer.
``mlp_layer_types`` names the FFN of every layer: ``dense``, or ``sparse`` (routed experts and
the shared expert). Both lists are 0-indexed, as SGLang's ``Glm5NextTextConfig`` reads them.
The vision tower is not part of the language-model forward.

The work of a layer is its attention module, measured whole on one rank at the per-rank head
count (``kda_*_module``; ``mla_*_module`` with ``attention_type`` ``dsa``), its FFN priced from
GEMM, fused-MoE and FFN-block rows as in the DeepSeek family, and the two all-reduces of a
tensor-parallel layer: of the attention output and of the FFN output. A DSA layer adds its
QKV-A projection, which every rank runs whole before the measured module. SGLang shards the
shared expert over the tensor-parallel group whatever the expert parallelism, and on ROCm runs
it on the stream of the router and the routed experts, so the work of a MoE layer adds up in
both phases. The hyper-connection mixing around every module (mHC), the norms, the embedding
and the LM head are not part of the graph.

At TP4 and TP8 without expert parallelism on gfx950, SGLang fuses the shared expert into the
routed-expert kernel (289 experts, 9 per token, the shared one always selected). The graph
does not describe that realization: it prices the shared expert as its own FFN beside the
fused MoE of the 288 routed experts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from simopus.sdk.contracts.database import GEMMQuantMode
from simopus.sdk.contracts.runtime.defaults import (
    DEFAULT_DECODE_MOE_DISTRIBUTION,
    DEFAULT_DEEPSEEK_KV_CACHE_DTYPE,
    SERVING_RUNTIME_DEFAULTS,
)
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
from simopus.sdk.estimator.models.umd.templates.deepseek import (
    _SHARED_INTERMEDIATE,
    _dense_ffn_block_node,
    _dense_ffn_nodes,
    _mla_module_node,
    _moe_ffn_nodes,
    _shared_ffn_block_node,
    _tp_ar_size_bytes,
    decode_moe_distribution,
)
from simopus.sdk.estimator.models.umd.templates.kimik3 import _kda_node

KDA = "linear_attention"
DSA = "deepseek_sparse_attention"
DENSE = "dense"
SPARSE = "sparse"

_RUNTIME_VARS = (
    "B",
    "S",
    "E",
    "P",
    "T",
    "G",
    "tp",
    "ep",
    "moe_tp_size",
    "exec_mode",
    "attn_dtype",
    "kv_cache_dtype",
    "moe_distribution",
    "strict_exec_mode",
)

GLM5_NEXT_RUNTIME_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        **SERVING_RUNTIME_DEFAULTS,
        # SGLang keeps this model's KV cache in BF16 on MI350-series devices.
        "kv_cache_dtype": DEFAULT_DEEPSEEK_KV_CACHE_DTYPE,
        "moe_distribution": DEFAULT_DECODE_MOE_DISTRIBUTION,
        "strict_exec_mode": False,
    }
)


def _layer_kinds(
    config: Mapping[str, Any], field: str, kinds: tuple[str, str]
) -> dict[str, tuple[int, ...]]:
    """Return the 0-indexed decoder layers of each kind that ``config[field]`` names.

    Example:
        ``_layer_kinds({"num_hidden_layers": 3, "mlp_layer_types": ["dense", "sparse",
        "sparse"]}, "mlp_layer_types", ("dense", "sparse"))`` ->
        ``{"dense": (0,), "sparse": (1, 2)}``

    Raises:
        ValueError: the list does not name one of ``kinds`` for every decoder layer.
    """
    num_layers = int(config["num_hidden_layers"])
    named = config.get(field)
    if (
        not isinstance(named, list)
        or len(named) != num_layers
        or any(kind not in kinds for kind in named)
    ):
        raise ValueError(
            f"{field} must name one of {list(kinds)} for each of the {num_layers} "
            f"decoder layers, got {named!r}"
        )
    return {
        kind: tuple(layer for layer, value in enumerate(named) if value == kind)
        for kind in kinds
    }


def _gemm_quant(quantization: Any) -> str:
    """Return the GEMM quantization of a checkpoint; block-scaled FP8 is described."""
    if (
        isinstance(quantization, Mapping)
        and quantization.get("quant_method") == "fp8"
        and quantization.get("weight_block_size") == [128, 128]
    ):
        return GEMMQuantMode.fp8_block.value
    raise ValueError(
        "the GLM5NEXT family describes block-scaled FP8 checkpoints (quant_method fp8, "
        f"weight_block_size [128, 128]), not {quantization!r}"
    )


def build_glm5_next_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extract the language-model geometry of a GLM-5-Next checkpoint."""
    checkpoint = load_model_config(hf_id, path=path, config_dir=config_dir)
    config = language_backbone_config(checkpoint)
    attention = _layer_kinds(config, "layer_types", (KDA, DSA))
    ffn = _layer_kinds(config, "mlp_layer_types", (DENSE, SPARSE))
    linear = config["linear_attn_config"]
    # The checkpoint states its quantization beside the language and vision sections.
    quant = _gemm_quant(checkpoint.get("quantization_config"))
    return {
        "name": hf_id.split("/")[-1].lower(),
        "num_layers": int(config["num_hidden_layers"]),
        "num_kda_layers": len(attention[KDA]),
        "num_dsa_layers": len(attention[DSA]),
        "num_dense_layers": len(ffn[DENSE]),
        "num_moe_layers": len(ffn[SPARSE]),
        "hidden_size": int(config["hidden_size"]),
        "kda_num_heads": int(linear["num_heads"]),
        "kda_head_dim": int(linear["head_dim"]),
        # SGLang keeps the convolution state in the model dtype, the recurrent state in FP32.
        "kda_conv_state_dtype": "bfloat16",
        "kda_temporal_state_dtype": "float32",
        "num_mla_heads": int(config["num_attention_heads"]),
        "attention_type": "dsa",
        "q_lora_rank": int(config["q_lora_rank"]),
        "kv_lora_rank": int(config["kv_lora_rank"]),
        "qk_rope_head_dim": int(config["qk_rope_head_dim"]),
        "dense_intermediate_size": int(config["intermediate_size"]),
        "moe_intermediate_size": int(config["moe_intermediate_size"]),
        "num_experts": int(config["n_routed_experts"]),
        "num_experts_per_tok": int(config["num_experts_per_tok"]),
        "num_shared_experts": int(config["n_shared_experts"]),
        "gemm_quant": quant,
        "moe_quant": quant,
    }


# SGLang shards the unfused shared expert over the tensor-parallel group, not the MoE group
# (DeepseekV2MoE builds it with parallel_group "tp" unless an all-to-all backend runs).
_SHARED_INTER_PER_RANK = ["div", _SHARED_INTERMEDIATE, "tp"]


def _qkv_a_node(*, tokens: Any) -> OpNode:
    """The QKV-A projection of a DSA layer, a ``ReplicatedLinear`` every rank runs whole.

    The measured attention module starts at the QKV latent this projection writes.
    """
    return OpNode(
        id="qkv_a",
        op="gemm",
        layer_group="dsa",
        shape={
            "m": tokens,
            "n": ["add", "q_lora_rank", "kv_lora_rank", "qk_rope_head_dim"],
            "k": "hidden_size",
            "quant": "gemm_quant",
        },
    )


def _tp_ar_node(*, tokens: Any) -> OpNode:
    """The two all-reduces of a tensor-parallel layer: attention output, FFN output."""
    return OpNode(
        id="tp_ar",
        op="allreduce",
        layer_group="all",
        count=2,
        cond=["gt", "tp", 1],
        shape={
            "size_bytes": _tp_ar_size_bytes(tokens),
            "tp_size": "tp",
            "tensor_dtype": ["lit", "bfloat16"],
        },
    )


_PREFILL_COMPOSITION = [
    "sum",
    ["repeat", "kda", ["node", "kda_prefill"]],
    ["repeat", "dsa", ["sum", ["node", "qkv_a"], ["node", "dsa_prefill"]]],
    ["repeat", "dense", ["sum", ["node", "gate"], ["node", "up"], ["node", "down"]]],
    [
        "repeat",
        "moe",
        [
            "sum",
            ["node", "shared_gate_up"],
            ["node", "shared_down"],
            ["node", "router"],
            ["node", "routed_moe"],
        ],
    ],
    ["repeat", "all", ["node", "tp_ar"]],
]

# Glm5NextModel has a second stream only on CUDA or with SGLANG_ROCM_USE_MULTI_STREAM, so
# on ROCm the shared expert of a decode step runs before the router and the routed experts.
_DECODE_COMPOSITION = [
    "sum",
    ["repeat", "kda", ["node", "kda_decode"]],
    ["repeat", "dsa", ["sum", ["node", "qkv_a"], ["node", "dsa_decode"]]],
    ["repeat", "dense", ["node", "dense_ffn"]],
    [
        "repeat",
        "moe",
        ["sum", ["node", "shared_ffn"], ["node", "router"], ["node", "routed_moe"]],
    ],
    ["repeat", "all", ["node", "tp_ar"]],
]


def build_glm5_next_op_graph(geometry: Mapping[str, Any]) -> OpGraph:
    """Declare the prefill and decode work of every layer group."""
    extend = ["sub", "S", "P"]
    tokens = ["mul", "B", extend]
    prefill = (
        replace(
            _kda_node(
                "kda_prefill", "kda_prefill_module", is_prefill=True, sequence=extend
            ),
            layer_group="kda",
        ),
        _qkv_a_node(tokens=tokens),
        replace(
            _mla_module_node(
                "dsa_prefill",
                "mla_prefill_module",
                seq_key="extend_len",
                seq_var=extend,
                num_tokens=tokens,
            ),
            layer_group="dsa",
        ),
        *_dense_ffn_nodes(tokens=tokens),
        *_moe_ffn_nodes(
            tokens=tokens,
            distribution=["lit", "balanced"],
            shared_inter_per_rank=_SHARED_INTER_PER_RANK,
        ),
        _tp_ar_node(tokens=tokens),
    )
    routed = [
        node
        for node in _moe_ffn_nodes(tokens="B", distribution="moe_distribution")
        if node.id in ("router", "routed_moe")
    ]
    decode = (
        # A decode step reads the recurrent state of a request, not its prefix.
        replace(
            _kda_node("kda_decode", "kda_decode_module", is_prefill=False, sequence=1),
            layer_group="kda",
        ),
        _qkv_a_node(tokens="B"),
        replace(
            _mla_module_node(
                "dsa_decode",
                "mla_decode_module",
                seq_key="prefix_len",
                seq_var="G",
                num_tokens="B",
            ),
            layer_group="dsa",
        ),
        _dense_ffn_block_node(tokens="B"),
        _shared_ffn_block_node(tokens="B", tp_size="tp"),
        *routed,
        _tp_ar_node(tokens="B"),
    )
    return OpGraph(
        prefill=prefill,
        decode=decode,
        layer_repeat={
            "kda": int(geometry["num_kda_layers"]),
            "dsa": int(geometry["num_dsa_layers"]),
            "dense": int(geometry["num_dense_layers"]),
            "moe": int(geometry["num_moe_layers"]),
            "all": int(geometry["num_layers"]),
        },
        prefill_composition=_PREFILL_COMPOSITION,
        decode_composition=_DECODE_COMPOSITION,
    )


def bind_glm5_next_runtime(
    geometry: Mapping[str, Any], point: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind the extend lengths, the MoE tensor-parallel width and the decode routing.

    Raises:
        ValueError: the point asks for pipeline parallelism, which the family does not
            describe.
    """
    if int(point.get("pp", 1)) != 1:
        raise ValueError("the GLM5NEXT family describes one pipeline stage (pp=1)")
    env = bind_extend_runtime({**GLM5_NEXT_RUNTIME_DEFAULTS, **geometry, **point})
    ep = int(env.get("ep", 1))
    env["moe_tp_size"] = resolve_sglang_parallel_layout(
        attention_tp=int(env.get("tp", 1)),
        attention_dp_size=int(env.get("attention_dp_size", 1)),
        ep_size=ep,
        moe_tp_override=env.get("moe_tp_size"),
    ).moe_tp_size
    env["moe_distribution"] = decode_moe_distribution(env, ep=ep)
    return env


register_family(
    "GLM5NEXT",
    FamilySpec(
        runtime_vars=_RUNTIME_VARS,
        build_geometry=build_glm5_next_geometry,
        build_op_graph=build_glm5_next_op_graph,
        bind_runtime=bind_glm5_next_runtime,
        runtime_defaults=GLM5_NEXT_RUNTIME_DEFAULTS,
    ),
)
