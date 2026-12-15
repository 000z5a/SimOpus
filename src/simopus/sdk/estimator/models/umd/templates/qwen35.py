"""Qwen3.5 family template: hybrid linear/full attention + sparse MoE."""

from __future__ import annotations

from simopus.sdk.estimator.models.model_config import load_language_backbone_config

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simopus.sdk.contracts.runtime.parallelism import resolve_sglang_parallel_layout
from simopus.sdk.contracts.runtime.extend import bind_extend_runtime
from simopus.sdk.estimator.models.umd.description import (
    FamilySpec,
    OpGraph,
    OpNode,
    register_family,
)
from simopus.sdk.estimator.models.umd.templates._config_helpers import (
    dense_layer_prefix,
    experts_per_token,
    routed_expert_count,
)
from simopus.sdk.estimator.models.umd.templates.deepseek import (
    _RUNTIME_VARS as _MOE_RUNTIME_VARS,
    _moe_ffn_nodes,
)
from simopus.sdk.estimator.models.umd.templates.llama import (
    _RUNTIME_VARS as _ATTN_RUNTIME_VARS,
)
from simopus.sdk.contracts.database import GEMMQuantMode, MoEQuantMode
from simopus.sdk.contracts.runtime.defaults import QWEN35_RUNTIME_DEFAULTS

_RUNTIME_VARS = tuple(dict.fromkeys(_ATTN_RUNTIME_VARS + _MOE_RUNTIME_VARS + ("ep",)))


def _full_attention_layer_count(geometry: Mapping[str, Any]) -> int:
    layer_types = geometry.get("layer_types") or []
    if layer_types:
        return sum(1 for layer in layer_types if str(layer) == "full_attention")
    interval = max(1, int(geometry.get("full_attention_interval", 4)))
    num_layers = int(geometry["num_layers"])
    return sum(1 for idx in range(num_layers) if (idx + 1) % interval == 0)


def _linear_attention_layer_count(geometry: Mapping[str, Any]) -> int:
    return int(geometry["num_layers"]) - _full_attention_layer_count(geometry)


def build_qwen35_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_language_backbone_config(hf_id, path=path, config_dir=config_dir)
    ext = cfg.get("simopus")
    ext = ext if isinstance(ext, dict) else {}
    hidden = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    num_layers = int(cfg["num_hidden_layers"])
    geometry = {
        "name": str(ext.get("preset_name") or hf_id.split("/")[-1].lower()),
        "num_layers": num_layers,
        "num_dense_layers": dense_layer_prefix(cfg, num_layers=num_layers),
        "hidden_size": hidden,
        "hidden": hidden,
        "n_heads": n_heads,
        "n_kv": int(cfg.get("num_key_value_heads") or n_heads),
        "head_dim": int(cfg.get("head_dim") or hidden // max(n_heads, 1)),
        "dense_intermediate_size": int(cfg.get("intermediate_size") or hidden * 4),
        "moe_intermediate_size": int(
            cfg.get("moe_intermediate_size")
            or cfg.get("shared_expert_intermediate_size", hidden * 2)
        ),
        "num_experts_per_tok": experts_per_token(cfg),
        "num_experts": routed_expert_count(cfg),
        "num_shared_experts": int(cfg.get("num_shared_experts", 1)),
        "shared_expert_intermediate_size": int(
            cfg.get("shared_expert_intermediate_size")
            or cfg.get("moe_intermediate_size")
            or hidden * 2
        ),
        "ffn_quant": str(ext.get("ffn_quant", GEMMQuantMode.bfloat16.value)),
        "gemm_quant": str(ext.get("gemm_quant", GEMMQuantMode.bfloat16.value)),
        "moe_quant": str(ext.get("moe_quant", MoEQuantMode.fp8_block.value)),
        "attention_type": "hybrid",
        "layer_types": list(cfg.get("layer_types") or []),
        "full_attention_interval": int(cfg.get("full_attention_interval", 4)),
        "full_attention_layers": 0,
        "linear_attention_layers": 0,
        # Gated DeltaNet / linear-attention blocks: interim const-latency until a
        # dedicated silicon op lands; calibrate via predictor_calibration.json.
        "linear_attention_ms_per_token": float(
            ext.get("linear_attention_ms_per_token", 0.0008)
        ),
        "linear_attention_ms_per_step": float(
            ext.get("linear_attention_ms_per_step", 0.012)
        ),
        "micro_overhead_ms_per_layer": float(
            ext.get("micro_overhead_ms_per_layer", 0.0)
        ),
        "micro_calib_batch": int(ext.get("micro_calib_batch", 1)),
        "micro_calib_seq": int(ext.get("micro_calib_seq", 1024)),
        "pp_bubble_per_extra_rank": float(ext.get("pp_bubble_per_extra_rank", 0.0)),
        "kv_cache_layout": "hybrid_gqa",
        "exec_mode": str(ext.get("exec_mode", QWEN35_RUNTIME_DEFAULTS["exec_mode"])),
        "attn_dtype": str(ext.get("attn_dtype", QWEN35_RUNTIME_DEFAULTS["attn_dtype"])),
        "kv_cache_dtype": str(
            ext.get("kv_cache_dtype", QWEN35_RUNTIME_DEFAULTS["kv_cache_dtype"])
        ),
    }
    geometry["full_attention_layers"] = _full_attention_layer_count(geometry)
    geometry["linear_attention_layers"] = _linear_attention_layer_count(geometry)
    return geometry


def _linear_prefill_node(*, tokens: Any) -> OpNode:
    return OpNode(
        id="linear_prefill",
        op="const_latency",
        layer_group="linear_attn",
        shape={"ms": ["mul", "linear_attention_ms_per_token", ["max", 1, tokens]]},
    )


def _linear_decode_node() -> OpNode:
    return OpNode(
        id="linear_decode",
        op="const_latency",
        layer_group="linear_attn",
        shape={"ms": "linear_attention_ms_per_step"},
    )


def _full_prefill_node(*, tokens: Any) -> OpNode:
    del tokens
    return OpNode(
        id="attn_prefill",
        op="attn_prefill",
        layer_group="full_attn",
        shape={
            "batch_size": "B",
            "extend_len": "S",
            "num_heads": ["div", "n_heads", "tp"],
            "num_kv_heads": ["ceil_div", "n_kv", "tp"],
            "head_dim": "head_dim",
            "residual_hidden_size": "hidden",
            "exec_mode": "exec_mode",
            "attn_dtype": "attn_dtype",
            "kv_cache_dtype": "kv_cache_dtype",
        },
    )


def _full_decode_node() -> OpNode:
    return OpNode(
        id="attn_decode",
        op="attn_decode",
        layer_group="full_attn",
        shape={
            "batch_size": "B",
            "prefix_len": "G",
            "num_heads": ["div", "n_heads", "tp"],
            "num_kv_heads": ["ceil_div", "n_kv", "tp"],
            "head_dim": "head_dim",
            "residual_hidden_size": "hidden",
            "exec_mode": "exec_mode",
            "attn_dtype": "attn_dtype",
            "kv_cache_dtype": "kv_cache_dtype",
        },
    )


def _micro_node(*, tokens: Any) -> OpNode:
    calib_tokens = ["max", 1, ["mul", "micro_calib_batch", "micro_calib_seq"]]
    scaled_ms = [
        "mul",
        "micro_overhead_ms_per_layer",
        ["div", ["mul", 1.0, ["max", 1, tokens]], calib_tokens],
    ]
    return OpNode(
        id="micro", op="const_latency", layer_group="moe", shape={"ms": scaled_ms}
    )


def _tp_ar_node(*, tokens: Any) -> OpNode:
    return OpNode(
        id="tp_ar",
        op="allreduce",
        layer_group="moe",
        count=2,
        cond=["gt", "tp", 1],
        shape={
            "size_bytes": [
                "max",
                1,
                ["mul", ["max", 1, ["floor_div", ["mul", tokens, "hidden"], "tp"]], 2],
            ],
            "tp_size": "tp",
            "tensor_dtype": ["lit", "bfloat16"],
        },
    )


_PREFILL_COMPOSITION = [
    "scale",
    "pp_wall_multiplier",
    [
        "sum",
        ["repeat", "linear_attn", ["sum", ["node", "linear_prefill"]]],
        ["repeat", "full_attn", ["sum", ["node", "attn_prefill"]]],
        [
            "repeat",
            "moe",
            [
                "sum",
                ["node", "shared_gate_up"],
                ["node", "shared_down"],
                ["node", "router"],
                ["node", "routed_moe"],
                ["node", "micro"],
                ["node", "tp_ar"],
            ],
        ],
    ],
]

_DECODE_COMPOSITION = [
    "scale",
    "pp_wall_multiplier",
    [
        "sum",
        ["repeat", "linear_attn", ["sum", ["node", "linear_decode"]]],
        ["repeat", "full_attn", ["sum", ["node", "attn_decode"]]],
        [
            "repeat",
            "moe",
            [
                "sum",
                ["node", "shared_gate_up"],
                ["node", "shared_down"],
                ["node", "router"],
                ["node", "routed_moe"],
                ["node", "micro"],
                ["node", "tp_ar"],
            ],
        ],
    ],
]


def build_qwen35_op_graph(geometry: Mapping[str, Any]) -> OpGraph:
    prefill_tokens = ["mul", "B", "S"]
    # Unfused Qwen2MoeMLP uses the TP group, independently of routed-expert EP.
    shared_inter = ["div", "shared_expert_intermediate_size", "tp"]
    num_layers = int(geometry["num_layers"])
    linear_layers = _linear_attention_layer_count(geometry)
    full_layers = _full_attention_layer_count(geometry)
    moe_nodes = [
        *_moe_ffn_nodes(
            tokens=prefill_tokens,
            distribution=["lit", "balanced"],
            shared_inter_per_rank=shared_inter,
        ),
        _micro_node(tokens=prefill_tokens),
        _tp_ar_node(tokens=prefill_tokens),
    ]
    prefill: list[OpNode] = [
        _linear_prefill_node(tokens=prefill_tokens),
        _full_prefill_node(tokens=prefill_tokens),
        *moe_nodes,
    ]
    decode_moe_nodes = [
        *_moe_ffn_nodes(
            tokens="B",
            distribution=["lit", "power_law_1.5"],
            shared_inter_per_rank=shared_inter,
        ),
        _micro_node(tokens="B"),
        _tp_ar_node(tokens="B"),
    ]
    decode: list[OpNode] = [
        _linear_decode_node(),
        _full_decode_node(),
        *decode_moe_nodes,
    ]
    return OpGraph(
        prefill=tuple(prefill),
        decode=tuple(decode),
        layer_repeat={
            "linear_attn": linear_layers,
            "full_attn": full_layers,
            "moe": num_layers,
        },
        prefill_composition=_PREFILL_COMPOSITION,
        decode_composition=_DECODE_COMPOSITION,
    )


def bind_qwen35_runtime(
    geometry: Mapping[str, Any], point: Mapping[str, Any]
) -> dict[str, Any]:
    env = bind_extend_runtime({**QWEN35_RUNTIME_DEFAULTS, **geometry, **point})
    tp = int(env.get("tp", point.get("tp", 1)))
    ep = int(env.get("ep", point.get("ep", 1)))
    pp = int(env.get("pp", point.get("pp", 1)))
    pp_bubble = float(geometry.get("pp_bubble_per_extra_rank", 0.0))
    env["moe_tp_size"] = resolve_sglang_parallel_layout(
        attention_tp=tp,
        attention_dp_size=int(point.get("attention_dp_size", 1)),
        ep_size=ep,
        moe_tp_override=point.get("moe_tp_size"),
    ).moe_tp_size
    env["pp"] = pp
    env["pp_wall_multiplier"] = (
        1.0 if pp <= 1 or pp_bubble <= 0.0 else 1.0 + (pp - 1) * pp_bubble
    )
    return env


register_family(
    "QWEN35",
    FamilySpec(
        runtime_vars=_RUNTIME_VARS,
        build_geometry=build_qwen35_geometry,
        build_op_graph=build_qwen35_op_graph,
        bind_runtime=bind_qwen35_runtime,
        runtime_defaults=QWEN35_RUNTIME_DEFAULTS,
    ),
)
